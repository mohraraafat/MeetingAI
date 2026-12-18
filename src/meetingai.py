import os, re
from collections import Counter
import numpy as np
import librosa
import torch
from sklearn.cluster import KMeans
from transformers import WhisperProcessor, WhisperForConditionalGeneration, logging
try:
    from speechbrain.inference.speakers import EncoderClassifier
except ImportError:
    from speechbrain.pretrained import EncoderClassifier

logging.set_verbosity_error()
SR = 16000
WIN, HOP, MIN_WIN = 1.5, 0.75, 1.0
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32
MODELS = {"baseline": "openai/whisper-small.en",
          "fine-tuned": os.environ.get("FT_MODEL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "checkpoints", "whisper-small-ami-best")),
          "auto": "openai/whisper-small"}
_cache = {}


def get_whisper(name):
    if name not in _cache:
        path = MODELS[name]
        proc = WhisperProcessor.from_pretrained(path)
        model = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=DTYPE).to(DEVICE).eval()
        _cache[name] = (proc, model)
    return _cache[name]


def get_speaker_model():
    if "spk" not in _cache:
        _cache["spk"] = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="pretrained_models/ecapa", run_opts={"device": DEVICE})
    return _cache["spk"]


def load_audio(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    if len(y) < SR:
        raise ValueError("The recording is shorter than 1 second.")
    peak = np.max(np.abs(y))
    return (y / peak * 0.95 if peak > 0 else y)


def energy_vad(y, margin_db=18, merge_gap=0.5, min_speech=0.3, max_chunk=30.0):
    frame, hop = int(0.025 * SR), int(0.010 * SR)
    rms = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop, center=False)[0]
    db = 20 * np.log10(rms + 1e-10)
    speech = (db > np.percentile(db, 10) + margin_db).astype(int)
    d = np.diff(np.concatenate([[0], speech, [0]]))
    merged = []
    for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        s, e = s * hop / SR, (e - 1) * hop / SR + frame / SR
        if merged and s - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    chunks = []
    for s, e in merged:
        if e - s < min_speech:
            continue
        n = int(np.ceil((e - s) / max_chunk))
        step = (e - s) / n
        chunks += [(s + i * step, s + (i + 1) * step) for i in range(n)]
    return chunks


def make_windows(chunks):
    wins = []
    for ci, (s, e) in enumerate(chunks):
        if e - s < MIN_WIN:
            continue
        if e - s <= WIN:
            wins.append((ci, s, e))
            continue
        w = [(ci, t, t + WIN) for t in np.arange(s, e - WIN + 1e-6, HOP)]
        if w[-1][2] < e - 0.25:
            w.append((ci, e - WIN, e))
        wins += w
    return wins


def diarize(y, chunks, n_speakers):
    wins = make_windows(chunks)
    if len(wins) < n_speakers:
        raise ValueError("Not enough speech to separate this number of speakers.")
    model, max_len, embs = get_speaker_model(), int(WIN * SR), []
    for i in range(0, len(wins), 64):
        batch = wins[i:i + 64]
        wav, lens = torch.zeros(len(batch), max_len), torch.zeros(len(batch))
        for j, (_, s, e) in enumerate(batch):
            seg = torch.from_numpy(y[int(s * SR):int(e * SR)])[:max_len]
            wav[j, :len(seg)] = seg
            lens[j] = len(seg) / max_len
        with torch.no_grad():
            embs.append(model.encode_batch(wav.to(DEVICE), lens.to(DEVICE)).squeeze(1).cpu().numpy())
    emb = np.concatenate(embs)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    labels = KMeans(n_clusters=n_speakers, n_init=10, random_state=0).fit_predict(emb)

    pieces = []
    for ci in sorted({w[0] for w in wins}):
        idx = [i for i, w in enumerate(wins) if w[0] == ci]
        mids = [(wins[i][1] + wins[i][2]) / 2 for i in idx]
        for k, i in enumerate(idx):
            a = chunks[ci][0] if k == 0 else (mids[k - 1] + mids[k]) / 2
            b = chunks[ci][1] if k == len(idx) - 1 else (mids[k] + mids[k + 1]) / 2
            pieces.append((a, b, int(labels[i])))
    return smooth_turns(merge_turns(sorted(pieces)))


def merge_turns(turns, gap=0.5):
    out = []
    for a, b, s in turns:
        if out and out[-1][2] == s and a - out[-1][1] <= gap:
            out[-1][1] = b
        else:
            out.append([a, b, s])
    return out


def smooth_turns(turns, min_turn=1.0):
    i = 0
    while i < len(turns) and len(turns) > 1:
        a, b, _ = turns[i]
        if b - a >= min_turn:
            i += 1
            continue
        prev = turns[i - 1] if i > 0 else None
        nxt = turns[i + 1] if i + 1 < len(turns) else None
        if prev and (not nxt or prev[1] - prev[0] >= nxt[1] - nxt[0]):
            prev[1] = b
        else:
            nxt[0] = a
        del turns[i]
        turns = merge_turns(turns)
        i = 0
    return turns


LANGS = {"en": "english", "ar": "arabic"}


def detect_langs(proc, model, feats):
    """Pick English or Arabic for each chunk by comparing the two language-token logits."""
    tok = proc.tokenizer
    sot = tok.convert_tokens_to_ids("<|startoftranscript|>")
    codes = list(LANGS)
    ids = [tok.convert_tokens_to_ids(f"<|{c}|>") for c in codes]
    dec = torch.full((feats.shape[0], 1), sot, dtype=torch.long, device=feats.device)
    with torch.no_grad():
        logits = model(input_features=feats, decoder_input_ids=dec).logits[:, -1, :]
    return [codes[b] for b in logits[:, ids].argmax(dim=-1).tolist()]


def transcribe(y, chunks, model_name, batch_size=16):
    proc, model = get_whisper(model_name)
    auto = model_name == "auto"
    words, prev, prev_lang = [], [], None
    norm = lambda ws: [re.sub(r"[^\w']", "", w.lower()) for w in ws]
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        audios = [y[int(s * SR):int(e * SR)] for s, e in batch]
        feats = proc(audios, sampling_rate=SR, return_tensors="pt").input_features.to(DEVICE, dtype=model.dtype)
        if auto:
            langs = detect_langs(proc, model, feats)
            texts = [""] * len(batch)
            for code in set(langs):
                idx = [j for j, l in enumerate(langs) if l == code]
                with torch.no_grad():
                    ids = model.generate(feats[idx], language=LANGS[code], task="transcribe",
                                         max_new_tokens=224, num_beams=1)
                for j, t in zip(idx, proc.batch_decode(ids, skip_special_tokens=True)):
                    texts[j] = t
        else:
            langs = ["en"] * len(batch)
            with torch.no_grad():
                ids = model.generate(feats, max_new_tokens=224, num_beams=1)
            texts = proc.batch_decode(ids, skip_special_tokens=True)
        for (s, e), text, lang in zip(batch, texts, langs):
            cur = text.split()
            if lang == prev_lang:                      # drop repeats at chunk edges (same language only)
                for k in range(min(6, len(prev), len(cur)), 0, -1):
                    if norm(prev[-k:]) == norm(cur[:k]) and any(norm(cur[:k])):
                        cur = cur[k:]
                        break
            if not cur:
                continue
            prev, prev_lang = cur, lang
            lengths = np.array([len(w) + 1 for w in cur], dtype=float)
            edges = s + (e - s) * np.concatenate([[0], np.cumsum(lengths) / lengths.sum()])
            words += [(w, float(edges[j]), float(edges[j + 1]), lang) for j, w in enumerate(cur)]
    return words


def align(words, turns, k=2, max_gap=2.0, max_len=15.0):
    raw = []
    for _, s, e, _ in words:
        overlap = lambda t: min(e, t[1]) - max(s, t[0])   # negative value = distance to the turn
        raw.append(max(turns, key=overlap)[2])
    order, utts = {}, []
    for i, (w, s, e, lang) in enumerate(words):
        lab = Counter(raw[max(0, i - k):i + k + 1]).most_common(1)[0][0]
        spk = f"Speaker {order.setdefault(lab, len(order) + 1)}"
        last = utts[-1] if utts else None
        if (last and last["speaker"] == spk and last["lang"] == lang
                and s - last["end"] < max_gap and e - last["start"] < max_len):
            last["text"] += " " + w
            last["end"] = e
        else:
            utts.append({"speaker": spk, "start": s, "end": e, "text": w, "lang": lang})
    return utts


def process(path, n_speakers, model_name):
    y = load_audio(path)
    chunks = energy_vad(y)
    if not chunks:
        raise ValueError("No speech was detected in this file.")
    turns = diarize(y, chunks, int(n_speakers))
    words = transcribe(y, chunks, model_name)
    if not words:
        raise ValueError("The model produced no text for this file.")
    return y, align(words, turns)
