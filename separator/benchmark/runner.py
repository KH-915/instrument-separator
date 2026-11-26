"""Benchmark lifecycle runner.

Session-level stages : initialization, environment_detection, input_inspection, metric_aggregation,
                       model_comparison, report_generation
Per-model stage      : model_loading (+ warm-up)
Per-execution stages : preprocessing, inference, post_processing, output_validation, quality_evaluation
Resource monitoring  : continuous, labelled per stage (see monitor.py)

Pipeline time = preprocessing + inference + post_processing (incl. WAV encoding). Disk read of the input,
resource sampling, validation and quality evaluation are outside it. "Including model loading" adds the
model's one-off load+initialisation time (warm-up excluded) in full to every execution.
Each stage has its own status, duration and error; a failing stage never aborts the session.
"""
import csv
import datetime as dt
import gc
import json
import logging
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from .. import __version__
from ..audio_io import save_wav
from . import quality as Q
from .adapters import build_adapter
from .adapters.base import RawAudio
from .audio_info import inspect_file, sha256_file, tensor_properties
from .compare import build_comparison, rank
from .env import detect_environment, git_info
from .monitor import FIELDS, ResourceMonitor, window_stats
from .schema import BenchmarkConfig, Rec, to_jsonable
from .stats import chunk_stats
from .timing import run_stage
from .validation import validate_outputs

TIMING_BOUNDARIES = {
    "clock": "time.perf_counter_ns (monotonic, high resolution)",
    "synchronisation": "adapter.synchronize() before and after each timed stage (torch.cuda.synchronize for CUDA)",
    "pipeline_time": "preprocessing + inference + post_processing (incl. WAV encoding)",
    "excluded_from_pipeline": ["disk read of the input file", "resource sampling", "output validation", "quality evaluation"],
    "pipeline_incl_load": "pipeline_excl_load + model_loading + model_initialization (one-off, warm-up excluded, attributed in full)",
    "rtf": "inference_time / input_audio_duration",
    "throughput": "input_audio_duration / inference_time (x real time)",
    "e2e_rtf": "pipeline_time / input_audio_duration (excl_load and incl_load variants)",
}


def _utc():
    return dt.datetime.now(dt.timezone.utc)


def _dump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(to_jsonable(obj), indent=2, allow_nan=False), encoding="utf-8")


class BenchmarkRunner:
    def __init__(self, config: BenchmarkConfig):
        self.cfg = config
        self.started = _utc()
        self.session_id = f"{self.started:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:6]}"
        self.dir = Path(config.output_root) / self.session_id
        self.lifecycle = []
        self.executions = []
        self.models = {}
        self.inputs = {}
        self.env = None
        self.comparison = None
        self.human_eval = None
        self.log = logging.getLogger(f"benchmark.{self.session_id}")
        self.monitor = ResourceMonitor(config.sampling_interval_s)
        self._t0_ns = time.perf_counter_ns()
        self._samples_by_exec = {}

    # ------------------------------------------------------------------------------------------
    def _stage(self, name, fn):
        ok, res, st = run_stage(name, fn, t_ref_ns=self._t0_ns)
        self.lifecycle.append({"stage": name, "status": st["status"], "duration_s": st["duration_s"],
                               "start_offset_s": st.get("start_offset_s"), "error": st["error"]})
        if not ok:
            self.log.error("stage %s failed: %s", name, st["error"]["message"])
        return ok, res

    def run(self):
        ok, _ = self._stage("initialization", self._init)
        if not ok:
            raise RuntimeError("benchmark initialization failed; see lifecycle in metadata")
        self._stage("environment_detection", self._detect_env)
        self._stage("input_inspection", self._prepare_inputs)
        self.monitor.start()
        try:
            for spec in self.cfg.models:
                try:
                    self._run_model(spec)
                except Exception as e:  # never let one model end the session
                    self.log.exception("model %s aborted", spec.adapter)
                    self.lifecycle.append({"stage": f"model:{spec.name or spec.adapter}", "status": "failed",
                                           "duration_s": None, "error": {"type": type(e).__name__, "message": str(e)}})
                self._write_data(final=False)   # partial results survive a later failure
        finally:
            self.monitor.stop()
        self._stage("metric_aggregation", self._aggregate)
        self._stage("model_comparison", lambda sub: self.comparison.__setitem__("rankings", rank(self.comparison)))
        self._write_data(final=True)     # reports read the saved session, so write the final state first
        self._stage("report_generation", self._report)
        self._write_data(final=True)
        return self.dir

    # ---- stages 1-3 -------------------------------------------------------------------------
    def _init(self, sub):
        for d in ("configurations", "metrics", "outputs", "visualizations", "logs", "inputs"):
            (self.dir / d).mkdir(parents=True, exist_ok=True)
        h = logging.FileHandler(self.dir / "logs" / "benchmark.log", encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self.log.addHandler(h)
        self.log.setLevel(logging.INFO)
        self.log.info("session %s started; app %s", self.session_id, __version__)
        np.random.seed(self.cfg.seed)
        import torch
        torch.manual_seed(self.cfg.seed)
        if self.cfg.torch_threads:
            torch.set_num_threads(self.cfg.torch_threads)
        _dump(self.dir / "configurations" / "benchmark_config.json", self.cfg.to_dict())
        if self.cfg.human_eval_path:
            ratings = json.loads(Path(self.cfg.human_eval_path).read_text())["ratings"]
            self.human_eval = Q.aggregate_human_eval(ratings)

    def _detect_env(self, sub):
        self.env = detect_environment(self.dir)
        self.env["monitoring_capabilities"] = self.monitor.capabilities()
        _dump(self.dir / "environment.json", self.env)

    def _prepare_inputs(self, sub):
        for spec in self.cfg.inputs:
            src = Path(spec.path)
            iid = spec.id or (src.parent.name if spec.reference_dir else src.stem)
            rec = Rec()
            rec["input_id"] = iid
            try:
                use, refdir = src, spec.reference_dir
                if spec.offset_s or spec.duration_s:
                    use, refdir = self._excerpt(spec, iid)
                    rec["excerpt"] = {"offset_s": spec.offset_s, "duration_s": spec.duration_s,
                                      "source_file": str(src), "source_sha256": sha256_file(src)}
                meta, x = inspect_file(use)
                rec["file"] = meta
                rec["raw_tensor"] = tensor_properties(x, meta["sample_rate"])
                inp = {"id": iid, "path": use, "raw": RawAudio(x.astype(np.float32), meta["sample_rate"]),
                       "meta": rec, "refs": None, "ref_error": None}
                if refdir:
                    try:
                        refs, al = Q.load_references(refdir, meta["sample_rate"], x.shape[1], self.cfg.duration_tolerance_frames)
                        inp["refs"] = refs
                        rec["reference_alignment"] = al
                    except Exception as e:
                        inp["ref_error"] = str(e)
                        rec["reference_alignment"] = {"error": str(e)}
                else:
                    rec["reference_alignment"] = {"reference_dir": None, "reason": "no ground-truth stems supplied: reference-free mode only"}
                rec["status"] = "ok"
                self.inputs[iid] = inp
            except Exception as e:
                rec["status"] = "failed"
                rec["error"] = {"type": type(e).__name__, "message": str(e)}
                self.log.error("input %s unusable: %s", iid, e)
                self.inputs[iid] = {"id": iid, "meta": rec, "failed": True}
        if not any(not i.get("failed") for i in self.inputs.values()):
            raise RuntimeError("no usable input audio")

    def _excerpt(self, spec, iid):
        """Write a trimmed copy of the input (and references) so metadata/checksums describe what models really see."""
        src = Path(spec.path)
        info = sf.info(str(src))
        a = int(spec.offset_s * info.samplerate)
        b = info.frames if spec.duration_s is None else min(info.frames, a + int(spec.duration_s * info.samplerate))
        out = self.dir / "inputs" / iid
        out.mkdir(parents=True, exist_ok=True)

        def cut(p, dst):
            i = sf.info(str(p))
            x, sr = sf.read(str(p), start=a, stop=b, dtype="float32", always_2d=True)
            sf.write(str(dst), x, sr, subtype=i.subtype if i.subtype.startswith("PCM") else "PCM_24")
        cut(src, out / "mixture.wav")
        if spec.reference_dir:
            for s in ("vocals", "drums", "bass", "other", "instrumental", "accompaniment"):
                p = Path(spec.reference_dir) / f"{s}.wav"
                if p.exists():
                    cut(p, out / f"{s}.wav")
        return out / "mixture.wav", (out if spec.reference_dir else None)

    # ---- per model --------------------------------------------------------------------------
    def _rss_mb(self):
        return self.monitor.proc.memory_info().rss / 2**20

    def _staged(self, name, fn, adapter):
        self.monitor.set_stage(name)
        ok, res, st = run_stage(name, fn, sync=adapter.synchronize, t_ref_ns=self._t0_ns)
        self.monitor.mark()
        self.monitor.set_stage("idle")
        return ok, res, st

    def _skip_all(self, label, reason, kind="skipped"):
        for inp in self.inputs.values():
            if inp.get("failed"):
                continue
            for rep in range(1, self.cfg.repetitions + 1):
                self.executions.append({"execution_id": uuid.uuid4().hex, "model": label, "input_id": inp["id"], "kind": "measured",
                                        "rep": rep, "status": kind, "error": {"type": "Skipped", "message": reason}, "stages": []})

    def _run_model(self, spec):
        extra = {"checksum_checkpoints": self.cfg.checksum_checkpoints}
        adapter = build_adapter(spec, **extra)
        label = spec.name or adapter.label
        ok, why = adapter.is_available()
        if not ok:
            self.models[label] = {"label": label, "status": "skipped", "reason": why, "adapter": spec.adapter, "params": spec.params}
            self._skip_all(label, why)
            return
        gc.collect()
        rss_before = self._rss_mb()
        okl, _, st = self._staged("model_loading", adapter.load, adapter)
        rss_after = self._rss_mb()
        rec = {"label": label, "adapter": spec.adapter, "params": spec.params, "rss_before_load_mb": rss_before,
               "stages": {"model_loading": {k: v for k, v in st.items() if not k.startswith("_")}}}
        self.models[label] = rec
        if not okl:
            rec["status"] = "load_failed"
            rec["error"] = st["error"]
            self._skip_all(label, f"model failed to load: {st['error']['message']}", kind="skipped")
            self.executions.append({"execution_id": uuid.uuid4().hex, "model": label, "input_id": None, "kind": "model_load",
                                    "rep": 0, "status": "failed", "error": st["error"], "stages": [st]})
            return
        sd = st["sub_durations_s"]
        load_t = sd.get("model_loading", 0.0) + sd.get("model_initialization", 0.0)
        rec["load_time_s"] = {"value": load_t, "kind": "measured", "unit": "s", "definition": "model_loading + model_initialization"}
        rec["checkpoint_loading_memory_overhead_mb"] = {"value": rss_after - rss_before, "kind": "measured",
                                                        "unit": "MB", "note": "process RSS delta around load; allocator reuse can under-report"}
        try:
            cfg, na = adapter.describe()
            rec["configuration"] = Rec(cfg)
            rec["configuration"]["_unavailable"] = na
        except Exception as e:
            rec["configuration"] = {"error": f"describe() failed: {e}"}
            cfg = {}
        okw, _, stw = self._staged("model_warmup", adapter.warmup, adapter)
        rec["stages"]["model_warmup"] = {k: v for k, v in stw.items() if not k.startswith("_")}
        rec["warmup_time_s"] = stw["sub_durations_s"].get("model_warmup") if okw else None
        rec["runtime_used"] = adapter.runtime_info()
        rec["status"] = "loaded"
        usable = [i for i in self.inputs.values() if not i.get("failed")]
        try:
            for w in range(self.cfg.warmup_runs):      # whole-pipeline warm-up: executed, recorded, never aggregated
                self._execute(adapter, label, usable[0], "warmup", w + 1, rec, cfg)
            for inp in usable:
                for rep in range(1, self.cfg.repetitions + 1):
                    self._execute(adapter, label, inp, "measured", rep, rec, cfg)
        finally:
            try:
                adapter.unload()
            except Exception:
                pass
            from .. import pipeline
            pipeline._MODEL_CACHE.clear()
            gc.collect()

    # ---- one execution ----------------------------------------------------------------------
    def _execute(self, adapter, label, inp, kind, rep, mrec, mcfg):
        mon, raw = self.monitor, inp["raw"]
        ex = {"execution_id": uuid.uuid4().hex, "model": label, "input_id": inp["id"], "kind": kind, "rep": rep,
              "started_utc": _utc().isoformat(), "status": "success", "error": None, "stages": [],
              "ram_available_before_mb": float(__import__("psutil").virtual_memory().available / 2**20),
              "runtime": adapter.runtime_info(), "model_load_time_s": mrec["load_time_s"]["value"]}
        i0 = len(mon.samples)
        t_exec = time.perf_counter_ns()
        oom = 0
        out_dir = self.dir / "outputs" / _safe(label) / _safe(inp["id"]) / f"{'warmup_' if kind == 'warmup' else ''}rep{rep}"
        if not (self.cfg.save_outputs and rep == 1 and kind == "measured") and not self.cfg.keep_all_rep_outputs:
            out_dir = self.dir / "outputs" / "_tmp" / ex["execution_id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        stages = {}

        def go(name, fn):
            nonlocal oom
            ok, res, st = self._staged(name, fn, adapter)
            stages[name] = st
            ex["stages"].append({k: v for k, v in st.items() if not k.startswith("_")})
            if not ok:
                oom += int(bool(st["error"].get("oom")))
                ex["status"] = "failed"
                ex["failure_stage"] = name
                ex["error"] = {**st["error"], "stage": name}
            return ok, res

        def skip(*names):
            for n in names:
                ex["stages"].append({"name": n, "status": "skipped", "error": None, "duration_s": None,
                                     "reason": f"earlier stage '{ex.get('failure_stage')}' failed"})

        files, peaks, outs = {}, {}, None
        ok, prepared = go("preprocessing", lambda sub: adapter.preprocess(raw, sub))
        raw_out = None
        if ok:
            ok, raw_out = go("inference", lambda sub: adapter.infer(prepared, sub))
        else:
            skip("inference")
        if ok:
            def post(sub):
                o = adapter.postprocess(raw_out, prepared, raw, sub)
                with sub.time("audio_encoding"):
                    for k, v in o.stems.items():
                        p = out_dir / f"{_safe(k)}.wav"
                        save_wav(p, v, raw.sr)
                        files[k] = p
                return o
            ok, outs = go("post_processing", post)
            if outs is not None:
                peaks = {k: float(np.abs(v).max()) for k, v in outs.stems.items()}
        else:
            skip("post_processing")
        # --- timings
        t = Rec()
        dur = raw.data.shape[1] / raw.sr
        t.put("audio_duration_s", dur, unit="s")
        pre, inf, post_st = stages.get("preprocessing"), stages.get("inference"), stages.get("post_processing")

        def stage_t(st, key, label_):
            if st and st["status"] == "success":
                t.put(key, st["duration_s"], unit="s")
            else:
                t.na(key, f"{label_} did not complete")
        stage_t(pre, "preprocessing_total_s", "preprocessing")
        stage_t(inf, "inference_s", "inference")
        stage_t(post_st, "postprocessing_total_s", "post-processing")
        for st, grp in ((pre, "preprocessing"), (inf, "inference"), (post_st, "postprocessing")):
            if st:
                t[f"{grp}_sub_s"] = st["sub_durations_s"]
                t[f"{grp}_sub_unavailable"] = st["sub_unavailable"]
        if post_st and "audio_encoding" in post_st["sub_durations_s"]:
            t.put("audio_encoding_s", post_st["sub_durations_s"]["audio_encoding"], unit="s")
        if inf and inf["status"] == "success":
            ct = inf["_chunk_times"]
            cs = chunk_stats(ct)
            if cs:
                t.put("n_chunks", cs["n_chunks"], kind="measured")
                for k in ("mean", "median", "min", "max"):
                    t.put(f"chunk_{k}_s", cs[f"{k}_s"], unit="s")
                t.put("non_forward_overhead_s", max(inf["duration_s"] - cs["sum_s"], 0.0), unit="s", kind="estimated")
                t["non_forward_overhead_note"] = ("estimated = inference time - sum of forward() times: chunk splitting, "
                                                  "padding and overlap-add inside the model's apply routine, plus hook overhead")
            else:
                t.na("n_chunks", "adapter reported no per-chunk timings")
            t.put("rtf", inf["duration_s"] / dur, kind="calculated")
            t.put("throughput_x_realtime", dur / inf["duration_s"], kind="calculated", unit="x real time")
            t.put("inference_per_audio_minute_s", inf["duration_s"] / (dur / 60), kind="calculated", unit="s per audio minute")
        else:
            for k in ("rtf", "throughput_x_realtime", "inference_per_audio_minute_s"):
                t.na(k, "inference did not complete")
        if ok and pre and inf and post_st:
            pipe = pre["duration_s"] + inf["duration_s"] + post_st["duration_s"]
            t.put("pipeline_excl_load_s", pipe, unit="s", kind="calculated")
            t.put("pipeline_incl_load_s", pipe + ex["model_load_time_s"], unit="s", kind="calculated")
            t.put("e2e_rtf_excl_load", pipe / dur, kind="calculated")
            t.put("e2e_rtf_incl_load", (pipe + ex["model_load_time_s"]) / dur, kind="calculated")
        else:
            for k in ("pipeline_excl_load_s", "pipeline_incl_load_s", "e2e_rtf_excl_load", "e2e_rtf_incl_load"):
                t.na(k, "pipeline did not complete")
        ex["timings"] = t
        # --- validation / quality
        if ok:
            expect = {"sample_rate": raw.sr, "channels": mcfg.get("output_channels", 2) if mcfg else 2, "frames": raw.data.shape[1],
                      "stems": mcfg.get("output_stems") if mcfg else None, "tolerance_frames": self.cfg.duration_tolerance_frames}
            okv, val = go("output_validation", lambda sub: validate_outputs(files, expect, peaks))
            ex["validation"] = val
            if okv and not val["valid"]:
                ex["status"] = "failed"
                ex["failure_stage"] = "output_validation"
                ex["error"] = {"type": "OutputValidationError", "message": "; ".join(val["errors"])[:500], "stage": "output_validation"}
                ok = False
        else:
            skip("output_validation")
        if ok:
            ex["quality"] = None

            def qual(sub):
                stems = {}
                for k, p in files.items():
                    x, _ = sf.read(str(p), dtype="float32", always_2d=True)   # evaluate the exported file
                    stems[k] = x.T
                mix = raw.data if raw.data.shape[0] == 2 else np.repeat(raw.data, 2, axis=0)
                q = Rec()
                q["reference_free"] = Q.reference_free(stems, mix, raw.sr)
                if inp["refs"]:
                    q["reference_based"] = Q.reference_based(stems, mix, inp["refs"])
                    q["mode"] = "reference_based + reference_free"
                else:
                    reason = inp["ref_error"] or "no ground-truth stems supplied"
                    q["reference_based"] = Rec().na("all", reason)
                    q["mode"] = "reference_free only"
                return q
            okq, q = go("quality_evaluation", qual)
            ex["quality"] = q if okq else None
            if not okq:                                    # quality failure keeps timing data but marks the run failed
                ex["error"]["message"] = "quality evaluation failed: " + ex["error"]["message"]
        else:
            skip("quality_evaluation")
        ex["oom_events"] = oom
        ex["allocation_failures"] = oom
        ex["total_execution_time_s"] = (time.perf_counter_ns() - t_exec) / 1e9
        samples = mon.samples[i0:]
        self._samples_by_exec[ex["execution_id"]] = list(samples)
        res = Rec()
        res["inference"] = window_stats(samples, "inference", mon.n_logical)
        res["pipeline"] = window_stats(samples, ("preprocessing", "inference", "post_processing"), mon.n_logical)
        res["initial"] = Rec().put("proc_rss_mb", samples[0]["proc_rss_mb"], unit="MB").put(
            "system_ram_used_mb", samples[0]["ram_used_mb"], unit="MB") if samples else {}
        res.put("oom_events", oom, kind="measured")
        res["oom_note"] = "counts MemoryError / CUDA out-of-memory exceptions seen by the runner; OS-level OOM kills are not observable"
        ex["resources"] = res
        peak = res["inference"].get("ram_peak_mb")
        ex["ram_footprint_mb"] = (peak - mrec["rss_before_load_mb"]) if peak is not None else None
        self.executions.append(ex)
        if "_tmp" in out_dir.parts:   # outputs of non-kept repetitions were validated; drop the files
            shutil.rmtree(out_dir, ignore_errors=True)
        self.log.info("%s %s %s rep%d -> %s (rtf=%s)", kind, label, inp["id"], rep, ex["status"], t.get("rtf"))
        return ex

    # ---- aggregation / export ---------------------------------------------------------------
    def _aggregate(self, sub):
        self.comparison = build_comparison(self.executions, self.human_eval)

    def _counts(self):
        m = [e for e in self.executions if e.get("kind") == "measured"]
        return {"measured_executions": len(m), "successful": sum(e["status"] == "success" for e in m),
                "failed": sum(e["status"] == "failed" for e in m) + sum(e.get("kind") == "model_load" for e in self.executions),
                "skipped": sum(e["status"] == "skipped" for e in m),
                "warmup_executions": sum(e.get("kind") == "warmup" for e in self.executions)}

    def _write_data(self, final):
        d = self.dir
        c = self._counts()
        status = "running"
        if final:
            status = "failed" if c["successful"] == 0 else ("completed_with_failures" if c["failed"] or c["skipped"] else "completed")
        meta = {
            "session_id": self.session_id, "schema_version": self.cfg.schema_version, "status": status,
            "started_utc": self.started.isoformat(), "started_local": self.started.astimezone().isoformat(),
            "timezone": str(self.started.astimezone().tzinfo), "duration_s": (time.perf_counter_ns() - self._t0_ns) / 1e9,
            "application_version": __version__, "git": git_info(), "config": self.cfg.to_dict(),
            "models_configured": len(self.cfg.models), "models_tested": sum(1 for m in self.models.values() if m.get("status") == "loaded"),
            "executions": c, "lifecycle": self.lifecycle, "timing_boundaries": TIMING_BOUNDARIES,
            "monitoring": {"capabilities": self.monitor.capabilities(), "overhead": self.monitor.overhead(),
                           "epoch_start_utc": self.monitor.epoch_start_utc},
        }
        _dump(d / "metadata.json", meta)
        _dump(d / "input_metadata.json", {k: v["meta"] for k, v in self.inputs.items()})
        for label, m in self.models.items():
            _dump(d / "configurations" / f"model_{_safe(label)}.json", m)
        ex_clean = [{k: v for k, v in e.items()} for e in self.executions]
        _dump(d / "metrics" / "executions.json", ex_clean)
        _dump(d / "metrics" / "performance.json", {"timing_boundaries": TIMING_BOUNDARIES, "models": {
            k: {x: m.get(x) for x in ("status", "load_time_s", "warmup_time_s", "checkpoint_loading_memory_overhead_mb", "runtime_used")}
            for k, m in self.models.items()},
            "executions": [{"execution_id": e["execution_id"], "model": e["model"], "input_id": e["input_id"], "kind": e["kind"],
                            "rep": e["rep"], "status": e["status"], "timings": e.get("timings"), "stages": e.get("stages")}
                           for e in self.executions],
            "model_stats": (self.comparison or {}).get("models")})
        _dump(d / "metrics" / "quality.json", {"human_evaluation_rubric": Q.HUMAN_RUBRIC, "human_evaluation": self.human_eval,
                                              "executions": [{"execution_id": e["execution_id"], "model": e["model"], "input_id": e["input_id"],
                                                              "kind": e["kind"], "quality": e.get("quality")} for e in self.executions if e.get("quality")]})
        _dump(d / "metrics" / "validation.json", [{"execution_id": e["execution_id"], "model": e["model"], "input_id": e["input_id"],
                                                    "kind": e["kind"], "status": e["status"], "validation": e.get("validation"),
                                                    "error": e.get("error")} for e in self.executions])
        if self.comparison:
            _dump(d / "metrics" / "comparison.json", self.comparison)
        _dump(d / "metrics" / "resource_summary.json", [{"execution_id": e["execution_id"], "model": e["model"], "input_id": e["input_id"],
                                                         "kind": e["kind"], "resources": e.get("resources")} for e in self.executions])
        self._write_csvs()
        self._write_human_template()

    def _write_csvs(self):
        d = self.dir / "metrics"
        with open(d / "resources.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["execution_id", "model", "input_id", "kind", "rep"] + FIELDS)
            for e in self.executions:
                for s in self._samples_by_exec.get(e["execution_id"], []):
                    w.writerow([e["execution_id"], e["model"], e["input_id"], e["kind"], e["rep"]] +
                               ["" if s[k] is None else s[k] for k in FIELDS])
        from .compare import flatten
        rows = [dict(execution_id=e["execution_id"], model=e["model"], input_id=e["input_id"], kind=e["kind"], rep=e["rep"],
                     status=e["status"], **(flatten(e) if e.get("timings") else {})) for e in self.executions]
        keys = ["execution_id", "model", "input_id", "kind", "rep", "status"] + sorted({k for r in rows for k in r} - {"execution_id", "model", "input_id", "kind", "rep", "status"})
        with open(d / "executions.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: ("" if r.get(k) is None else r[k]) for k in keys})   # empty cell = unavailable, never 0
        if self.comparison:
            with open(d / "model_summary.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["model", "metric", "n", "mean", "median", "std", "min", "max", "p90", "p95"])
                for m, md in self.comparison["models"].items():
                    for k, s in md["stats"].items():
                        w.writerow([m, k, s["n"]] + ["" if s[x] is None else s[x] for x in ("mean", "median", "std", "min", "max", "p90", "p95")])
        with open(d / "resources_per_core.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            n = self.monitor.n_logical
            w.writerow(["t_s"] + [f"core{i}_pct" for i in range(n)])
            for t, cores in self.monitor.per_core:
                w.writerow([t] + cores)

    def _write_human_template(self):
        rows = []
        for e in self.executions:
            if e.get("kind") == "measured" and e["status"] == "success" and e["rep"] == 1 and self.cfg.save_outputs:
                p = self.dir / "outputs" / _safe(e["model"]) / _safe(e["input_id"]) / "rep1" / "instrumental.wav"
                rows.append({"model": e["model"], "input": e["input_id"], "rater": "", "file": str(p.relative_to(self.dir)) if p.exists() else None,
                             "scores": {k: None for k in Q.HUMAN_RUBRIC["criteria"]}})
        _dump(self.dir / "metrics" / "human_eval_template.json", {"rubric": Q.HUMAN_RUBRIC, "ratings": rows})

    def _report(self, sub):
        from .charts import make_charts
        from .report import write_reports
        from .session import load_session
        s = load_session(self.dir)
        make_charts(s, self.dir / "visualizations")
        write_reports(s, self.dir)


def _safe(s):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(s))
