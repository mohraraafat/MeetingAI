# MeetingAI: Intelligent Meeting Assistant

Speech Recognition final project, Alexandria National University (due 20/12/2026).

MeetingAI takes a meeting recording (WAV/MP3), finds the speech, separates the speakers, transcribes it with Whisper (baseline or fine-tuned) and shows a searchable transcript with speaker labels and timestamps. It can be exported as TXT or JSON.

## Team and modules

| Name | ID | Module |
|---|---|---|
| Tasnim Reda | 2305243 | Dataset preparation and Whisper baseline |
| Nour Mohamed Fouad | 2305306 | Audio processing and VAD |
| Abdullah Mohammed Mosa | 2305228 | Whisper fine-tuning and WER evaluation |
| Omar Abdelhady Mohamed | 2305480 | Speaker diarization and transcript alignment |
| Mahrael Raafat | 2305305 | GUI and integration (lead), bonus mode |

## Large files (Google Drive)

The fine-tuned checkpoint (`whisper-small-ami-best.zip`, about 875 MB) and the demo recording (`demo_audio.wav`, about 51 MB) are too large for this repository and are on Google Drive:

https://drive.google.com/drive/folders/12GYOrvnFTtExy3JztmakaGRJqd4vZCrM?usp=sharing

## Folder structure

```
app.py                      Gradio GUI (run this)
src/meetingai.py            audio loading, VAD, diarization, Whisper, alignment
training/                   notebook with data preparation, training and evaluation
checkpoints/                CHECKPOINT_LINK.txt (Google Drive link to the fine-tuned checkpoint zip)
dataset_splits/             split_ids.json and manifest.csv
evaluation/                 WER, processing time, VAD and speaker results
examples/                   example transcripts (TXT, JSON) for the fine-tuned and baseline models
bonus/                      Arabic auto-language example
training_config.json        fine-tuning settings and log history
team_members.pdf            names, IDs and modules
requirements.txt
```

## How to run

1. `pip install -r requirements.txt`
2. Download `whisper-small-ami-best.zip` from the Google Drive folder (link in the section above) and extract it so that the folder `checkpoints/whisper-small-ami-best/` contains `model.safetensors` and the config files. The checkpoint (about 875 MB) is not stored in this repository because of GitHub's file size limit.
3. `python app.py` and open the printed link.

A GPU is recommended. Internet is needed on the first run to download `openai/whisper-small.en`, `openai/whisper-small` (bonus) and `speechbrain/spkrec-ecapa-voxceleb`. To use a checkpoint stored somewhere else, set the environment variable `FT_MODEL` to its folder.

In the GUI: upload a WAV or MP3, choose the number of speakers (2 to 4) and the model (`baseline`, `fine-tuned` or `auto`), then press Transcribe. The waveform and mel spectrogram are shown, the transcript can be searched, and TXT and JSON files are available for download. Empty speech, files shorter than 1 second and invalid files show an error message.

## Pipeline

1. Load audio as mono 16 kHz and peak-normalize it (no trimming, so the original timeline is kept).
2. Energy-based VAD: 25 ms frames, 10 ms hop, adaptive threshold (10th percentile of frame energy plus a margin of 18 dB), merging of intervals closer than 0.5 s, removal of bursts shorter than 0.3 s, and splitting into chunks of at most 30 s.
3. Whisper transcribes each chunk (greedy decoding). Local times become meeting times by adding the chunk start, and words repeated at chunk boundaries are removed. Word times inside a chunk are estimated in proportion to word length.
4. Frozen ECAPA-TDNN embeddings (1.5 s windows, 0.75 s hop), L2 normalization, K-means with the number of speakers chosen by the user, short turns absorbed and adjacent turns merged, anonymous labels (Speaker 1, 2, ...).
5. Each word gets the speaker turn with the largest time overlap. The label is smoothed over neighbouring words and words are grouped into utterances in chronological order.

## Data and split

AMI Meeting Corpus only: the 60 Edinburgh scenario meetings (ES2002a to ES2016d, Mix-Headset) and the manual annotations v1.6.2 (words, segments, corpusResources). Annotations are parsed with `xml.etree.ElementTree`.

| Split | Sessions | Meetings | Clips | Hours |
|---|---|---|---|---|
| Train | ES2002, ES2005-ES2010, ES2012-ES2013, ES2015-ES2016 | 44 | 4639 | 8.90 |
| Validation | ES2003, ES2011 | 8 | 857 | 1.72 |
| Test | ES2004, ES2014 | 8 | 1019 | 1.88 |

Sessions are kept together. Test annotations are used only for evaluation. The exact meeting IDs are in `dataset_splits/split_ids.json`. Clips are 0.5 to 30 seconds long and each one is stored with meeting ID, speaker, start, end, overlap fraction and text in `dataset_splits/manifest.csv`.

## Whisper fine-tuning

Full fine-tuning of `openai/whisper-small.en`, 2 epochs, learning rate 1e-5, 50 warmup steps, per-device batch size 4 with gradient accumulation 2 (effective batch size 16), fp16, seed 42. Label padding is masked with -100. The best checkpoint was chosen by validation WER (checkpoint 580, validation WER 8.81% during training). Full settings and the loss history are in `training_config.json`.

## Results

Same clips, same greedy decoding (1 beam, 224 new tokens, batch size 16, fp16) and the same Whisper English text normalization for both models.

| | Validation WER | Test WER | Test decoding time |
|---|---|---|---|
| Baseline whisper-small.en | 17.42% | 16.46% | 106.0 s |
| Fine-tuned | 8.83% | 9.22% | 108.5 s |

Fine-tuning reduces the test WER from 16.46% to 9.22% and the processing time is practically the same (1019 test clips).

Voice activity detection on the 8 test meetings (threshold tuned on the validation meeting ES2003a only): precision 0.918, recall 0.912, F1 0.915.

Speaker turns on the 8 test meetings (4 speakers, label matching with the Hungarian algorithm because speaker IDs are arbitrary):

| Metric | Value |
|---|---|
| Agreement on single-speaker frames | 0.948 |
| Coverage of single-speaker frames | 0.889 |
| Agreement when missed speech counts as error | 0.843 |
| Share of speech with overlapping speakers | 0.149 |
| Agreement on overlapped frames | 0.918 |

Per-meeting numbers are in `evaluation/speaker_results.json` and the turns in `evaluation/turns_test.zip`.

## Handling of overlapping speech

Simultaneous speech separation is not implemented. Each moment gets exactly one speaker label. For fine-tuning, a reference segment is excluded if more than 20% of it is covered by another speaker. For speaker evaluation, single-speaker frames are scored separately, and an overlapped frame counts as correct if the system label maps to any of the speakers that are active there.

## Limitations

- **Test WER protocol.** The WER above is computed on clips cut with the reference segment times of the test meetings (and without segments with more than 20% overlap), so both models are compared on the same short, mostly clean segments. It is not the WER of the full pipeline (VAD chunks on the complete meeting), which would be higher because of overlapped speech and VAD errors. The reference text is never given to the models as input.
- Segments with up to 20% overlap were kept in the training and evaluation clips.
- Word timestamps are estimated from chunk times, so speaker labels can change in the middle of a sentence at a speaker change.
- The number of speakers is given by the user (2 to 4) and the diarization uses oracle speaker counts in the evaluation.
- The energy VAD can mark loud background noise as speech.
- The fine-tuned model is English only.

## Demo

`demo_audio.wav` (on the Google Drive folder above) is an English two-person conversation recording that we downloaded; it is not a recording made by the team, and it is not synthetic speech. 

`examples/transcript.txt` and `examples/transcript.json` were exported from the same run of the GUI on this file, with the fine-tuned model and [2] speakers. `examples/baseline_transcript.txt` and `examples/baseline_transcript.json` are the output of the baseline model on the same file with the same settings. The demo is clear conversation practice audio, so its result is not representative of the test WER on real meeting speech.

## Bonus: multilingual (auto) mode

The model option `auto` uses `openai/whisper-small` (no extra fine-tuning). For each speech chunk the language is detected by comparing the Whisper language-token logits for English and Arabic, then the chunk is transcribed in the detected language. There is no manual language selection. The GUI table shows start, end, speaker, language and text. `bonus/` contains an Arabic example (audio and transcript). Arabic accuracy is limited because the model is not fine-tuned and some words are wrong; speaker labels can also change mid-sentence there.
