# Benchmark & reporting subsystem

`separator/benchmark/` measures **speed, resource use and separation quality** of any separation model under identical
conditions and exports a reloadable session (JSON/CSV/HTML/Markdown/PNG/SVG/WAV). It is independent of model
architecture: models are reached only through `ModelAdapter`.

```
python -m separator.benchmark run --musdb-track "data/musdb18hq/test/<track dir>" --offset 30 --seconds 20 \
    --model demucs:model=htdemucs,method=residual --model center_cancel --reps 3 --warmup 1
python -m separator.benchmark run --audio song.wav --model demucs:model=htdemucs      # no ground truth -> reference-free only
python -m separator.benchmark run --config benchmark/configs/example.json              # versioned, reproducible config
python -m separator.benchmark report benchmark/sessions/<id>                           # rebuild charts + report from saved data
python -m separator.benchmark compare benchmark/sessions/<id1> benchmark/sessions/<id2>
```
(In PowerShell never write `<placeholder>` literally; `<` is reserved.)

## 1. Repository inspection (what existed, what was missing)

| Existing | Where | Used how |
|---|---|---|
| Model access: `pipeline.get_model/separate_stems/reconstruct/remove_vocals` (Demucs only, no interface) | `separator/pipeline.py` | `DemucsAdapter` reuses `get_model` + `reconstruct`; a slow test asserts bit-identical output to `remove_vocals` |
| Quality metrics (SI-SDR, SDR, LS-projection SIR/SAR, leakage, LSD) | `separator/metrics.py` | reused by `benchmark/quality.py` |
| Experiment runner (mean quality + RTF, no resources, no stages) | `separator/experiment.py` | left untouched; the benchmark is a separate, richer path |
| Dataset loader / manifest | `separator/datasets.py` | reused for synthetic fixtures; MUSDB layout folders are the reference format |
| **Missing** | | per-stage timing, chunk timing, resource sampling, environment capture, input metadata/checksums, output validation, repetitions/warm-up/statistics, failure isolation, exports, charts, report |

No existing inference code was rewritten; the web app is unchanged.

## 2. Architecture

```
benchmark/runner.py      lifecycle orchestration (stages, repetitions, failure isolation, exports)
  ├─ adapters/           ModelAdapter interface + demucs + center_cancel (registry: ADAPTERS)
  ├─ timing.py           run_stage(): perf_counter_ns + synchronize(); SubTimer for sub-stages / chunk times
  ├─ monitor.py          ResourceMonitor thread + exact boundary samples; window_stats()
  ├─ env.py              hardware / software detection (detected, never conflated with "used")
  ├─ audio_info.py       input inspection, SHA-256, tensor properties
  ├─ quality.py          Mode A (reference-based) / Mode B (reference-free proxies) / human-eval rubric
  ├─ validation.py       output file checks
  ├─ stats.py            mean/median/std/min/max/P90/P95 with sample-size gates
  ├─ compare.py          flatten → statistics → rankings (no composite winner)
  ├─ charts.py, report.py, session.py (reload), __main__.py (CLI), schema.py (Rec/provenance, config)
```

Lifecycle (13 stages): initialization → environment_detection → input_inspection → model_loading (per model, + warm-up) →
preprocessing → inference → *resource_monitoring (continuous, labelled per stage)* → post_processing → output_validation →
quality_evaluation → metric_aggregation → model_comparison → report_generation. Every stage records status, duration and
error; a failing stage marks the execution failed, the remaining stages `skipped`, and the session continues. Partial
results are written after every model.

## 3. Data-collection strategy & timing boundaries

* Clock: `time.perf_counter_ns()`. Each stage is bracketed by `adapter.synchronize()` (CUDA-safe).
* **Pipeline time** = preprocessing + inference + post-processing (including WAV encoding). Excluded: reading the input
  file from disk, resource sampling, output validation, quality evaluation.
* `pipeline_incl_load` = pipeline + model_loading + model_initialization (warm-up excluded; the one-off load is attributed in full).
* Warm-up: (a) `adapter.warmup()` once per model (reported as warm-up time); (b) `warmup_runs` full pipeline runs, stored with
  `kind: "warmup"` and **never** included in statistics.
* Resource monitor: periodic thread (default 0.25 s) + a boundary sample at the start and end of every stage. Process CPU
  % comes from the exact CPU-time delta over the stage window, so it is valid even for stages shorter than the sampling
  interval; system-wide CPU % needs periodic samples and is `null` (with a reason) otherwise. The sampler's own CPU
  fraction is measured and reported.
* Every value carries provenance in `_kinds`: **measured** (clock/counter/file), **calculated** (arithmetic on measured
  values), **estimated** (indirect/proxy). Unavailable values are `null` with a reason in `_unavailable`; CSV cells are empty. Nothing is zero-filled.

## 4. Metric definitions

| Metric | Definition |
|---|---|
| RTF | `inference_time / audio_duration` |
| Throughput | `audio_duration / inference_time` (× real time) |
| End-to-end RTF | `pipeline_time / audio_duration` (excl./incl. load) |
| Inference per audio minute | `inference_time / (duration/60)` |
| Chunk | one `forward()` call of a (sub)model on one segment (forward hooks, no change to inference). Count = segments × shifts × bag members |
| non-forward overhead | **estimated** = inference − Σ chunk times (splitting, padding, overlap-add inside `apply_model`, hook cost) |
| CPU avg (process) | ΔCPU-time / Δwall over the stage window (% of one core; also % of all logical CPUs) |
| CPU avg/peak (system) | mean/max of periodic `psutil.cpu_percent` samples inside the window |
| RAM | process RSS (initial / avg / peak / increase); system used RAM also stored. `footprint` = peak − RSS before model load |
| OOM events | `MemoryError` / "out of memory" exceptions seen by the runner (OS-level kills are not observable) |
| SDR | `10log10(‖ref‖²/‖ref−est‖²)` |
| SI-SDR | `10log10(‖αref‖²/‖est−αref‖²)`, `α=⟨est,ref⟩/‖ref‖²` |
| SIR / SAR | scalar-gain least-squares projection of `est` onto `[target, other source]`: SIR=`‖a·target‖²/‖b·other‖²`, SAR=`‖a·target+b·other‖²/‖residual‖²`. **No time-invariant distortion filters** → comparable inside this benchmark, not numerically identical to museval/mir_eval |
| Improvement | `metric(est,ref) − metric(mixture,ref)` |
| Overall | mean over vocals and instrumental; extra stems (drums/bass/other) reported per stem |
| Aggregation | channels concatenated (one value per track) → per run → mean/median/sample-std/min/max/P90 (n≥10)/P95 (n≥20) over measured successful runs |

Reference-free (Mode B) values are **proxies** and are never ranked against SDR/SI-SDR: reconstruction error, instrumental↔mixture
correlation, vocal-leakage proxy (STFT-magnitude correlation between the instrumental and the model's *own* vocal estimate —
cannot see leakage the model missed), vocal-band (200–4k) and high-band (8–20k) retention, noise floor, loudness variation.
Human evaluation: rubric in `metrics/quality.json`; fill `metrics/human_eval_template.json` and pass `--human-eval`.

### Comparison rules
* Only measured, successful runs enter statistics; failed/skipped runs are counted and listed separately.
* Models with no successful run are reported but not compared; the rest are compared on the **common inputs** only; excluded inputs are listed.
* No composite winner. Independent rankings: fastest (RTF), best quality (instrumental SI-SDR), lowest memory (peak RSS),
  quality-to-speed (Pareto set on SI-SDR↑/RTF↓ + dB-per-RTF when improvement > 0). The conclusion's recommendation uses
  an explicit rule (best SI-SDR among Pareto models with RTF ≤ 1, else the fastest Pareto model).

## 5. Session layout

```
benchmark/sessions/<session_id>/
  metadata.json  environment.json  input_metadata.json
  configurations/   benchmark_config.json, model_<label>.json
  metrics/          executions.json (canonical, reloadable) performance.json quality.json validation.json comparison.json
                    resource_summary.json resources.csv resources_per_core.csv executions.csv model_summary.csv human_eval_template.json
  outputs/<model>/<input>/rep1/*.wav      (other reps validated then deleted unless keep_all_rep_outputs)
  visualizations/   01..10 *.png + *.svg, index.json (charts skipped + reason)
  logs/benchmark.log   inputs/ (excerpts + reference excerpts)   report.html   report.md
```
`load_session()`, `recompute_comparison()` and `compare_sessions()` (warns when CPU/torch/inputs differ) reload exported data.

## 6. Adding a model adapter

1. Subclass `ModelAdapter` (see `adapters/center_cancel.py`, the smallest example). Accept `**params` (the runner also passes
   `checksum_checkpoints`; ignore what you do not use).
2. Implement `describe()` returning `(config, unavailable)`. Use the field names in the model-configuration list
   (`model_name, architecture, model_family, model_variant, checkpoint_id, checkpoint_sha256, parameters, trainable_parameters,
   model_file_size_bytes, precision, execution_device, batch_size, segment_size_s, chunk_size_s, overlap, shifts, inference_passes,
   output_stems, output_channels, model_specific`). **Do not assume your model has every field**: set it to `None` and put the reason in `unavailable`.
   `output_stems` drives validation: only list stems the model really produces.
3. Implement `load(sub)` (`with sub.time("model_loading")` / `"model_initialization"`), optionally `warmup(sub)`.
4. Implement `preprocess(raw, sub)`, `infer(prepared, sub)`, `postprocess(raw_out, prepared, raw, sub)`. `raw` is the file as read
   (`(channels, samples)` at its own rate). Return stems at the **input sample rate and exact input length**, including `instrumental`
   and `vocals` if available. Time sub-stages with `sub.time(name)`; for steps that do not exist or cannot be separated without
   changing the model, call `sub.na(name, reason)`. Append per-chunk seconds to `sub.chunk_times`.
5. Async backends: implement `synchronize()`. Report the real device in `runtime_info()`.
6. Register: `register_adapter("my_model", MyAdapter)` (or add to `adapters.ADAPTERS`) and run `--model my_model:param=value`.
7. **Never change inference behaviour to improve benchmark numbers.** Add an equivalence test against your production path
   (`test_demucs_adapter_matches_product_pipeline` is the template).

## 7. Known limitations (honest scope)
* GPU telemetry uses `nvidia-smi`; it could **not** be exercised on this CPU-only machine (code path untested here). Temperature, power and
  throttling are reported as unsupported where the OS exposes no sensor.
* RSS peaks of models run sequentially in one process can include allocator residue from earlier models.
* Demucs padding / chunk preparation / overlap-add happen inside `apply_model`; they are reported as unavailable (with the reason) and covered by the estimated non-forward overhead.
* ONNX Runtime is detected but no ONNX adapter ships; MDX-Net / RoFormer adapters are not implemented.
* Few repetitions give no P90/P95 by design (`null` + reason); pooled std mixes between-input and between-run variance (per-input stats are in `comparison.json`).
