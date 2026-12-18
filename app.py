import json, os, sys, tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import gradio as gr
import librosa, librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from meetingai import SR, process

COLS = ["Start", "End", "Speaker", "Language", "Text"]


def fmt(t):
    t = round(t, 2)
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


def table(utts, query=""):
    q = (query or "").lower()
    rows = [[fmt(u["start"]), fmt(u["end"]), u["speaker"], u.get("lang", "en").upper(), u["text"]] for u in utts if q in u["text"].lower()]
    return gr.update(value=rows or [["", "", "", "", "No results"]])


def plots(y):
    fig, ax = plt.subplots(2, 1, figsize=(12, 6))
    step = max(1, len(y) // 20000)
    ax[0].plot(np.arange(0, len(y), step) / SR, y[::step], lw=0.4)
    ax[0].set(title="Waveform", xlabel="Time (s)")
    hop = max(512, len(y) // 2000)
    db = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, hop_length=hop), ref=np.max)
    librosa.display.specshow(db, sr=SR, hop_length=hop, x_axis="time", y_axis="mel", ax=ax[1])
    ax[1].set(title="Mel spectrogram")
    fig.tight_layout()
    plt.close(fig)
    return fig


def run(path, n_speakers, model_name):
    if not path:
        raise gr.Error("Please upload a WAV or MP3 file.")
    if not path.lower().endswith((".wav", ".mp3")):
        raise gr.Error("Only WAV and MP3 files are supported.")
    try:
        y, utts = process(path, n_speakers, model_name)
    except ValueError as e:
        raise gr.Error(str(e))
    except Exception as e:
        raise gr.Error(f"Could not process this file: {type(e).__name__}")
    out = tempfile.mkdtemp()
    txt, js = os.path.join(out, "transcript.txt"), os.path.join(out, "transcript.json")
    with open(txt, "w", encoding="utf-8") as f:
        f.writelines(f"[{fmt(u['start'])} - {fmt(u['end'])}] {u['speaker']} ({u.get('lang', 'en')}): {u['text']}\n" for u in utts)
    with open(js, "w", encoding="utf-8") as f:
        json.dump(utts, f, indent=2)
    return plots(y), table(utts), utts, [txt, js]


with gr.Blocks(title="MeetingAI") as demo:
    gr.Markdown("# MeetingAI")
    state = gr.State([])
    audio = gr.Audio(type="filepath", sources=["upload"], label="Meeting recording (WAV or MP3)")
    with gr.Row():
        speakers = gr.Slider(2, 4, value=4, step=1, label="Number of speakers")
        model = gr.Radio(["baseline", "fine-tuned", "auto"], value="fine-tuned", label="Whisper model (auto = English + Arabic)")
    button = gr.Button("Transcribe", variant="primary")
    plot = gr.Plot(label="Audio analysis")
    search = gr.Textbox(label="Search the transcript")
    grid = gr.Dataframe(headers=COLS, wrap=True, interactive=False)
    files = gr.File(label="Export (TXT / JSON)", file_count="multiple")
    button.click(run, [audio, speakers, model], [plot, grid, state, files])
    search.change(table, [state, search], grid)

demo.launch(share=True)
