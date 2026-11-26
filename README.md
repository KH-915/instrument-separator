# Instrumental Separator

Instrumental-first vocal removal using pretrained Demucs (no training). Instrumental is the primary output; vocals are a diagnostic stem.

## Starting the app

Requirements: Python 3.10+ (developed on 3.12). No GPU needed (CPU works, ~real-time for `htdemucs`); no ffmpeg needed.

1. Install dependencies (once):
   ```
   pip install -r requirements.txt
   ```
2. Start the server from the project folder:
   ```
   python -m uvicorn separator.server:app --port 8000
   ```
3. Open <http://localhost:8000>, choose a song (wav, flac, ogg, mp3, aiff), press **Remove Vocals**, preview the tracks, and download `Instrumental.wav`.

4. Optional: use **Transpose** above the tracks to shift every track by -12 to +12 semitones (tempo and length unchanged). Preview plays the shifted audio and each download button exports the shifted WAV, e.g. `Instrumental (+3 st).wav`.

Notes:
- The first run downloads the pretrained Demucs checkpoint (`htdemucs` ~80 MB; `htdemucs_ft` ~320 MB) to the local cache, so the first job is slower and needs internet.
- Pick the model under **Settings** and the reconstruction method under **Options**. `htdemucs_ft` + `residual` scored best in the benchmark but is ~4x slower.
- Uploads and results are stored in `work/<job-id>/` and listed under **History**. Delete that folder to clear them.
- Port in use? Change `--port`. To reach it from other devices on your network add `--host 0.0.0.0` (the app has no authentication).
- Stop the server with Ctrl+C.

## Recreate (notes -> MIDI -> clean re-played parts)

The **Recreate** tab learns each part of a song as notes and plays it back on clean instruments, instead of shipping separated audio. Demucs still splits the song, but only to decide which notes belong to which part; the output is synthesised from scratch, so separation bleed never reaches it.

- Pitched parts (bass, `other`, lead melody from the vocal stem) are transcribed with Spotify's pretrained **basic-pitch** (ONNX model, ~230 KB, bundled in the pip package, runs offline on CPU). Bass and lead are kept to one note at a time.
- Drums are transcribed by band-limited onset detection into kick / snare / closed hi-hat hits (no model).
- Outputs per job (in `work/recreate/<id>/`): `recreated.mid` (one track per part, General MIDI, tempo estimated for the DAW grid), a WAV per part from a small built-in numpy synth, `mix.wav`, `notes.json`, and the Demucs guide stems in `guide/`.

Extra install (once). basic-pitch's own dependency list pulls TensorFlow on Python 3.11+, so install it without dependencies and use the ONNX runtime instead:
```
pip install -r requirements.txt            # now includes onnxruntime, librosa, pretty_midi, resampy
pip install --no-deps basic-pitch==0.4.0
```
If these are missing, the tab says what to install and the rest of the app works as before.

Honest limits: the built-in synth is deliberately simple (load the MIDI into a DAW for real instruments). `other` is Demucs' catch-all stem and is rendered as neutral keys, not labelled guitar/piano. Drum transcription only knows kick/snare/hi-hat. On one MUSDB18-HQ test excerpt (30 s, reference stems) the re-synthesised parts matched their source's pitch content with chroma similarity 0.93 (bass), 0.93 (other) and 0.78 (lead) vs ~0.5 for unrelated audio; that is a sanity check, not a benchmark.

## Development mode

```
python scripts/dev.py            # add --open to launch the browser, --port to change the port
```

The frontend has no build step: edit `static/index.html`, `app.css` or `app.js` and the open page reloads itself within about a second (files are served with `no-store`, and the page polls `/api/dev/stamp`, which only exists in dev mode). The backend auto-restarts when `separator/*.py` changes, so the model reloads on the next job after such an edit. Static edits don't restart the backend.

## Tests and benchmark

```
python -m pytest -m "not slow"     # fast tests
python -m pytest -m slow           # also runs the real model (downloads htdemucs)
```

Benchmark on a local copy of MUSDB18-HQ (not included; ~22 GB, non-commercial licence, https://zenodo.org/records/3338373). Replace the path with where you extracted it (the folder containing `train` and `test`):

```
python -m separator.experiment --root D:\datasets\musdb18hq --split test --max-tracks 10 --seconds 30 --models htdemucs htdemucs_ft --methods direct residual --out results/musdb
```

## Layout
- `separator/pipeline.py` – model inference + reconstruction (`direct` = sum of non-vocal stems, `residual` = mix − vocals).
- `separator/metrics.py` – SI-SDR, SDR/SIR/SAR, vocal leakage (least-squares projection onto reference stems), per-band residual, clipping/stereo/spectral/transient metrics, combined `Q = 0.5·P_inst + 0.35·P_vocal + 0.15·P_artifact` with documented normalisation anchors (`SCALES`). Every component is also reported separately.
- `separator/experiment.py` – runs configs, compares to baseline, rejects configs that damage the instrumental, writes `per_track.json`, `summary.json`, `report.md`.
- `separator/datasets.py` – MUSDB18-HQ loader (instrumental ref = drums+bass+other), manifest with source/license/split/stems/mixture-reconstruction error, synthetic fixture.
- `separator/analysis.py` – estimated key and BPM of the uploaded song (librosa, fully offline), shown in the Upload card and next to the Transpose slider as the target key. Estimates only: relative major/minor and half/double tempo are common confusions, so the alternatives are shown too. Cached as `work/<job>/analysis.json`.
- `separator/transpose.py` – offline pitch shift for Transpose: phase-vocoder time stretch with identity phase locking + polyphase resample back to the original length (numpy/scipy only). Shifted tracks are cached as `work/<job>/<kind>.t+N.wav`. Like any phase vocoder it softens sharp transients slightly and big shifts (beyond about ±7 st) get audibly phasey.
- `separator/server.py`, `static/{index.html,app.css,app.js}` – web app implementing the Figma design (light/dark). Lightweight by design: no Node/build step, no framework, no web fonts, inline SVG icons; waveforms are drawn from a 200-bucket server-side peaks JSON (no audio decoding in the browser); three synced `<audio>` elements for playback; history persisted as `work/<job>/meta.json`.

## Status / honest limitations
- Verified: unit tests, real-model end-to-end run, API upload→WAV (length and sample rate preserved).
- **Benchmark (real data):** MUSDB18-HQ test, first 5 tracks, first 30 s each, CPU only — see `results/musdb_test5/report.md`. Best: `htdemucs_ft` + `residual` (inst SI-SDR 19.6 dB, +12.9 dB over mixture, ~26 dB vocal-leakage reduction, RTF 3.6). `htdemucs` + `residual` is close (19.0 dB, RTF 0.89). Small sample; not the full test set. The synthetic fixture results in `results/smoke` are plumbing checks only.
- MDX-Net and BS/Mel-RoFormer comparisons are pending (need e.g. `audio-separator`; CPU-only machine).
- Instrument separation (Priority 2/3) is not implemented; Demucs 4-stem `other` must not be labelled guitar/piano.
- Subjective listening tests are still required; no claim of complete vocal removal is made.
