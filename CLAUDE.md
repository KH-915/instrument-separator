# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Windows / Python 3.12, CPU-only machine (no GPU, no ffmpeg needed).

```
pip install -r requirements.txt
python -m uvicorn separator.server:app --port 8000        # app at http://localhost:8000 (.claude/launch.json has a "separator" preview config)
python scripts/dev.py [--open] [--port N]                 # dev server: backend reload on separator/*.py, page auto-reloads on static/ edits (SEPARATOR_DEV=1; .claude/launch.json "separator-dev" = port 8011)
python -m pytest -m "not slow"                            # fast tests (~10 s)
python -m pytest -m slow                                  # also runs real htdemucs (downloads checkpoint on first use)
python -m pytest tests/test_core.py::test_reconstruct_methods   # single test
python -m separator.experiment --root <musdb18hq dir> --split test --max-tracks 5 --seconds 30 \
    --models htdemucs htdemucs_ft --methods direct residual --out results/<name> --save-audio
```

No `--root` on the experiment runner = synthetic fixture (plumbing smoke test only; Demucs does not treat the synthetic sine "vocals" as voice, so its metrics are meaningless). There is no linter or build step. In PowerShell, don't write `<placeholder>` paths in commands (`<` is reserved).

## Product priorities (drive every design decision)

Instrumental output with minimal vocal leakage is the primary product; the vocal stem is diagnostic. Never pick a config on vocal suppression alone, and never treat low output energy as good removal. Only claim what the benchmark shows (current results: ~6% of reference-vocal amplitude remains; not "complete removal"). Pretrained models only, no training. Don't label Demucs 4-stem `other` as guitar/piano. Instrument separation (priorities 2/3) and MDX-Net / RoFormer comparisons are not implemented.

## Architecture

- `separator/pipeline.py` — Demucs inference. `separate_stems` runs the model once (input standardised, model cached in `_MODEL_CACHE`); `reconstruct` turns stems into the instrumental by method: `direct` (sum of non-vocal stems) or `residual` (mixture − vocals). `Config.stem_key()` excludes `method` on purpose, so the experiment runner reuses one inference across methods. `remove_vocals` returns audio at the caller's sample rate and exact input length.
- `separator/metrics.py` — all evaluation. Leakage/SIR/SAR come from a least-squares projection of the estimate onto the reference instrumental and vocal (not mir_eval). `combined_score` implements Q = 0.50·instrument + 0.35·vocal + 0.15·artifact; the normalisation anchors live in `SCALES` and every component is also reported separately.
- `separator/experiment.py` — runs configs × tracks, aggregates, and `select()` compares each config to the first (baseline): rejects on no SI-SDR gain, <3 dB leakage reduction, >1 dB instrumental SI-SDR loss vs baseline, or clipping; winner = best Q among accepted. Writes `per_track.json`, `summary.json`, `report.md`.
- `separator/datasets.py` — MUSDB18-HQ loader (instrumental reference = drums+bass+other), manifest builder, synthetic fixture. Datasets are never auto-downloaded or redistributed.
- `separator/analysis.py` — offline key + BPM estimate (librosa): mean CQT chroma vs the 24 rotated Krumhansl-Kessler profiles, tempo from `librosa.beat.beat_track`. Returns the runner-up key and half/double BPM because relative major/minor and tempo octave are the usual misses. Server: `GET /api/jobs/{id}/analysis` (must stay above the `/{kind}` route) computes once from the original and caches `analysis.json`; first call ~10 s incl. librosa import. UI: `showAnalysis()` in app.js; `renderKey(n)` labels the transpose target key.
- `separator/transpose.py` — `pitch_shift(x, sr, semitones)` (±12, tempo/length preserved): phase vocoder with identity phase locking (stereo shares one peak set) + `resample_poly`. Server: `POST /api/jobs/{id}/transpose?semitones=N` prepares all three tracks in parallel; `GET /api/jobs/{id}/{kind}?semitones=N[&download=true]` serves (or lazily builds) `<kind>.t+N.wav`. `_original()` matches the stem exactly so it never returns `original.t+N.wav`. Peaks/waveforms are not recomputed for shifted tracks.
- `separator/server.py` + `static/{index.html,app.css,app.js}` — FastAPI job API (`/api/jobs`, `/peaks/{kind}`, `/api/history`) and a vanilla-JS UI built from the Figma design (file key `WwUNswV8cOMzqgq37c084j`, light + dark). Deliberately lightweight: no build step or framework, waveforms drawn from server-computed peaks, three synced `<audio>` elements. One job runs at a time (`_LOCK`); job state is in-memory `JOBS` with `work/<id>/meta.json` as the restart-safe fallback (`_get_job`).
- `separator/youtube.py` — `fetch_mp3(url, dest, on_progress)`: yt-dlp (single video, `noplaylist`; uses node/deno for YouTube JS) -> PyAV decode -> lameenc 320 kbps MP3, so still no ffmpeg binary. Server: `POST /api/link?url=&separate=` saves `original.mp3`, reports `progress` (download %) while `status == "downloading"`; `separate=false` ends at `status "downloaded"` with no meta.json (kept out of history), MP3 served via `/{kind}` = `original`.
- `static/tuner.js` — Tuner view: browser-only mic pitch detection (YIN on a 4096-sample AnalyserNode buffer, 7-frame median + smoothing), note/octave/cents with an A4 reference (400–480 Hz, saved in localStorage) and an A4 sine reference tone. No server code. `app.js` `show()` dispatches a `viewchange` event; the tuner stops the mic when you leave the view. Pure helpers are on `window.Tuner` (`yin`, `noteOf`).

## Data and artifacts

- `data/musdb18hq/` (≈22 GB extracted) and `data/musdb18hq_zip/` are local copies of MUSDB18-HQ (non-commercial licence); keep them out of any commit/distribution. `data/manifest.json` is generated.
- `results/musdb_test5/` holds the real benchmark (5 tracks × 30 s, CPU): `htdemucs_ft` + `residual` won (19.6 dB instrumental SI-SDR, RTF 3.6); `htdemucs` + `residual` is close at RTF 0.89. `results/smoke/` is synthetic only.
- `work/` holds uploads/outputs per job; `design/` holds Figma reference screenshots.

## Gotchas

- Demucs models run at 44.1 kHz; the experiment runner raises if reference audio isn't 44.1 kHz.
- The UI `Fine-tuned` wording in the Figma mock was replaced with the actual model name — `htdemucs_ft` is Meta's pre-fine-tuned checkpoint, nothing is fine-tuned in this repo.
- `.track` rows in `app.css` need `grid-template-rows` pinned, otherwise the canvas height feeds back and the rows grow.
- Requests via Bash `curl` to localhost:8000 failed in this environment; PowerShell `curl.exe` / `Invoke-RestMethod` worked.

## Benchmark subsystem (`separator/benchmark/`, docs in `docs/BENCHMARK.md`)

```
python -m separator.benchmark run --config benchmark/configs/example.json     # or --musdb-track / --audio + --model adapter:k=v
python -m separator.benchmark report benchmark/sessions/<id>                    # regenerate charts/report from saved data
python -m pytest tests/test_benchmark.py -m "not slow"                          # slow test asserts adapter == product pipeline
```
Models are reached only through `adapters.ModelAdapter` (add one per `docs/BENCHMARK.md` section 6). Rules: unavailable metric = `null` + reason (never 0); warm-up and failed runs never enter statistics; no composite "winner"; never change inference to improve benchmark numbers. `executions.json` is the canonical record; reports are regenerated from it. GPU telemetry code (nvidia-smi) is untested on this CPU-only machine.

## Recreate (`separator/recreate.py`, `separator/recreate_api.py`, `static/recreate.{js,css}`)

Transcribe-and-resynthesise instead of separating: htdemucs stems are only a routing guide; bass/other/vocals -> basic-pitch (ONNX, loaded once via `_basic_pitch_model`), drums -> `transcribe_drums` (causal band filters + dB-rise peak picking; zero-phase filtering smeared onsets ~40 ms early). Output = `recreated.mid` + numpy-synth WAVs. Jobs in `work/recreate/<id>/` (kept out of `/api/history`); shares `server._LOCK`. The view hides/shows itself on the app's `viewchange` event, so `show()` in app.js doesn't need to know about it. basic-pitch must be installed with `--no-deps` (its metadata requires TensorFlow on py>=3.11). Tests: `tests/test_recreate.py` (skip if extras missing).
