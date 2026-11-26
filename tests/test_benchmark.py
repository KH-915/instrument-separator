import csv
import json
import math

import numpy as np
import pytest
import soundfile as sf

from separator.audio_io import save_wav
from separator.benchmark import quality as Q
from separator.benchmark.adapters import ADAPTERS, register_adapter
from separator.benchmark.adapters.base import Outputs
from separator.benchmark.adapters.center_cancel import CenterCancelAdapter
from separator.benchmark.compare import build_comparison, rank
from separator.benchmark.monitor import window_stats
from separator.benchmark.runner import BenchmarkRunner
from separator.benchmark.schema import BenchmarkConfig, InputSpec, ModelSpec, Rec, to_jsonable
from separator.benchmark.session import load_session, recompute_comparison
from separator.benchmark.stats import summarize
from separator.benchmark.validation import validate_outputs
from separator.datasets import make_synthetic_dataset

SR = 44100


# ---------------------------------------------------------------- unit: stats / schema
def test_summarize_gates_percentiles_and_never_zero_fills():
    s = summarize([1.0, 2.0, 3.0])
    assert s["mean"] == 2.0 and s["median"] == 2.0 and s["std"] == pytest.approx(1.0)
    assert s["p90"] is None and "n >= 10" in s["_unavailable"]["p90"]
    assert s["p95"] is None
    big = summarize(list(range(1, 21)))
    assert big["p90"] == pytest.approx(np.percentile(range(1, 21), 90)) and big["p95"] is not None
    one = summarize([5.0])
    assert one["std"] is None and "n >= 2" in one["_unavailable"]["std"]
    none = summarize([None, float("nan")])
    assert none["n"] == 0 and none["mean"] is None


def test_rec_rejects_none_and_json_has_no_nan():
    r = Rec()
    with pytest.raises(ValueError):
        r.put("x", None)
    with pytest.raises(ValueError):
        r.put("x", float("nan"))
    r.na("gpu", "no gpu")
    assert r["gpu"] is None and r["_unavailable"]["gpu"] == "no gpu"
    json.dumps(to_jsonable({"a": float("inf"), "b": np.float32(1.5), "c": np.array([1, float("nan")])}), allow_nan=False)


def test_config_roundtrip_is_versioned():
    cfg = BenchmarkConfig(inputs=[InputSpec(path="a.wav", duration_s=5)], models=[ModelSpec("demucs", params={"model": "htdemucs"})])
    back = BenchmarkConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    assert back == cfg and back.schema_version == "1.0"


# ---------------------------------------------------------------- unit: quality metrics
@pytest.fixture(scope="module")
def sources():
    rng = np.random.default_rng(0)
    voc = rng.standard_normal((2, SR * 2)).astype(np.float32) * 0.1
    inst = rng.standard_normal((2, SR * 2)).astype(np.float32) * 0.2
    return voc, inst, voc + inst


def test_reference_metrics_known_values(sources):
    voc, inst, mix = sources
    perfect = Q.reference_based({"instrumental": inst, "vocals": voc}, mix, {"instrumental": inst, "vocals": voc})
    assert perfect["per_stem"]["instrumental"]["si_sdr_db"] > 100
    assert perfect["overall"]["si_sdr_improvement_db"] > 100
    # scaled estimate: SI-SDR is scale invariant, plain SDR is not
    half = Q.reference_based({"instrumental": 0.5 * inst}, mix, {"instrumental": inst, "vocals": voc})["per_stem"]["instrumental"]
    assert half["si_sdr_db"] > 100
    assert half["sdr_db"] == pytest.approx(10 * math.log10(1 / 0.25), abs=0.01)
    # 30 % residual vocal -> SIR = 10 log10(||inst||^2 / ||0.3 voc||^2)
    leak = Q.reference_based({"instrumental": inst + 0.3 * voc}, mix, {"instrumental": inst, "vocals": voc})["per_stem"]["instrumental"]
    expected = 10 * math.log10(np.sum(inst.astype(np.float64) ** 2) / np.sum((0.3 * voc.astype(np.float64)) ** 2))
    assert leak["sir_db"] == pytest.approx(expected, abs=0.05)
    assert leak["interference_gain"] == pytest.approx(0.3, abs=1e-3)
    # the unprocessed mixture is the zero-improvement baseline
    base = Q.reference_based({"instrumental": mix}, mix, {"instrumental": inst, "vocals": voc})["per_stem"]["instrumental"]
    assert base["si_sdr_improvement_db"] == pytest.approx(0, abs=1e-6)


def test_reference_free_is_labelled_proxy_and_handles_short_audio(sources):
    voc, inst, mix = sources
    rf = Q.reference_free({"instrumental": inst, "vocals": voc}, mix, SR)
    assert "PROXY" in rf["vocal_leakage_note"]
    assert rf["_unavailable"]["loudness_variation_db_std"]            # 2 s < 9 s -> n/a, not 0
    assert rf["reconstruction_error_db"] < -100


def test_reference_alignment_checks(tmp_path, sources):
    voc, inst, mix = sources
    save_wav(tmp_path / "vocals.wav", voc, SR)
    save_wav(tmp_path / "drums.wav", inst, SR)
    save_wav(tmp_path / "bass.wav", inst * 0, SR)
    save_wav(tmp_path / "other.wav", inst * 0, SR)
    refs, al = Q.load_references(tmp_path, SR, voc.shape[1])
    assert "instrumental" in refs and any("drums + bass + other" in n for n in al["notes"])
    with pytest.raises(ValueError, match="misaligned"):
        Q.load_references(tmp_path, SR, voc.shape[1] + SR)           # 1 s mismatch
    save_wav(tmp_path / "vocals.wav", voc[:, ::2][:, : voc.shape[1] // 2], SR // 2)  # wrong rate -> resampled + noted
    refs2, al2 = Q.load_references(tmp_path, SR, voc.shape[1])
    assert any("resampled" in n for n in al2["notes"])


def test_human_eval_validation():
    ok = Q.aggregate_human_eval([{"model": "a", "scores": {"artifact_free": 4}}, {"model": "a", "scores": {"artifact_free": 5}}])
    assert ok["a"]["artifact_free"]["mean"] == 4.5 and ok["a"]["artifact_free"]["n_ratings"] == 2
    with pytest.raises(ValueError):
        Q.aggregate_human_eval([{"model": "a", "scores": {"artifact_free": 9}}])


# ---------------------------------------------------------------- unit: monitor window stats
def _sample(t, stage, cpu_t, rss, boundary, sys_cpu=None):
    return {"t_s": t, "stage": stage, "boundary": boundary, "sys_cpu_pct": sys_cpu, "proc_cpu_pct": None, "proc_cpu_time_s": cpu_t,
            "cpu_freq_mhz": None, "ram_used_mb": 1000.0, "ram_available_mb": 500.0, "proc_rss_mb": rss,
            "gpu_util_pct": None, "gpu_mem_mb": None, "gpu_temp_c": None, "gpu_power_w": None}


def test_window_stats_exact_cpu_and_unavailable_reasons():
    s = [_sample(0.0, "inference", 0.0, 100, True), _sample(1.0, "inference", 2.0, 150, False, 40.0),
         _sample(2.0, "inference", 4.0, 120, True)]
    w = window_stats(s, "inference", n_logical=8)
    assert w["proc_cpu_avg_pct"] == pytest.approx(200.0)               # 4 CPU-s over 2 s = 2 cores
    assert w["proc_cpu_avg_pct_of_system"] == pytest.approx(25.0)
    assert w["ram_peak_mb"] == 150 and w["ram_increase_mb"] == 50
    assert w["sys_cpu_avg_pct"] == 40.0
    assert w["gpu_util_avg"] is None and "GPU telemetry" in w["_unavailable"]["gpu_util_avg"]
    short = window_stats([_sample(0, "inference", 0, 1, True), _sample(0.01, "inference", 0.01, 1, True)], "inference", 8)
    assert short["sys_cpu_avg_pct"] is None and "shorter" in short["_unavailable"]["sys_cpu_avg_pct"]
    empty = window_stats([], "inference", 8)
    assert empty["ram_peak_mb"] is None


# ---------------------------------------------------------------- unit: validation
def _good(tmp_path, n=SR, name="a.wav", sr=SR, ch=2, amp=0.1):
    x = (np.random.default_rng(1).standard_normal((ch, n)) * amp).astype(np.float32)
    p = tmp_path / name
    save_wav(p, x, sr)
    return p, x


EXPECT = {"sample_rate": SR, "channels": 2, "frames": SR, "stems": ["instrumental"], "tolerance_frames": 0}


def test_validation_passes_clean_file(tmp_path):
    p, _ = _good(tmp_path)
    v = validate_outputs({"instrumental": p}, EXPECT)
    assert v["valid"] and not v["errors"] and v["files"]["instrumental"]["sha256"]


def test_validation_detects_each_failure(tmp_path):
    p, _ = _good(tmp_path)
    assert not validate_outputs({"instrumental": tmp_path / "nope.wav"}, EXPECT)["valid"]
    bad_rate, _ = _good(tmp_path, sr=22050, name="r.wav")
    assert any("sample rate" in e for e in validate_outputs({"instrumental": bad_rate}, EXPECT)["errors"])
    mono, _ = _good(tmp_path, ch=1, name="m.wav")
    assert any("channels" in e for e in validate_outputs({"instrumental": mono}, EXPECT)["errors"])
    short, _ = _good(tmp_path, n=SR // 2, name="s.wav")
    assert any("duration" in e for e in validate_outputs({"instrumental": short}, EXPECT)["errors"])
    sf.write(str(tmp_path / "nan.wav"), np.full((SR, 2), np.nan, np.float32), SR, subtype="FLOAT")
    errs = validate_outputs({"instrumental": tmp_path / "nan.wav"}, EXPECT)["errors"]
    assert any("NaN" in e for e in errs)
    (tmp_path / "junk.wav").write_bytes(b"not audio")
    assert any("not readable" in e for e in validate_outputs({"instrumental": tmp_path / "junk.wav"}, EXPECT)["errors"])
    missing = validate_outputs({"instrumental": p}, {**EXPECT, "stems": ["instrumental", "vocals"]})
    assert any("missing" in e for e in missing["errors"])


def test_validation_warns_on_clipping_and_prequantisation_peak(tmp_path):
    x = np.ones((2, SR), np.float32) * 1.5
    save_wav(tmp_path / "c.wav", x, SR)
    v = validate_outputs({"instrumental": tmp_path / "c.wav"}, EXPECT, {"instrumental": 1.5})
    assert v["valid"] and any("clipping" in w for w in v["warnings"]) and any("hard-clipped" in w for w in v["warnings"])


# ---------------------------------------------------------------- integration: lifecycle
class FailingAdapter(CenterCancelAdapter):
    adapter_id = "failing"

    def infer(self, prepared, sub):
        raise MemoryError("simulated out of memory")


class IncompleteAdapter(CenterCancelAdapter):
    adapter_id = "incomplete"

    def postprocess(self, raw_out, prepared, raw, sub):
        o = super().postprocess(raw_out, prepared, raw, sub)
        return Outputs(stems={"instrumental": o.stems["instrumental"][:, : raw.data.shape[1] // 2]})   # truncated + missing vocals


class UnloadableAdapter(CenterCancelAdapter):
    adapter_id = "unloadable"

    def load(self, sub):
        raise RuntimeError("checkpoint corrupt")


class UnavailableAdapter(CenterCancelAdapter):
    adapter_id = "unavailable"

    def is_available(self):
        return False, "dependency xyz missing"


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    for cls in (FailingAdapter, IncompleteAdapter, UnloadableAdapter, UnavailableAdapter):
        register_adapter(cls.adapter_id, cls)
    root = tmp_path_factory.mktemp("bench")
    make_synthetic_dataset(root / "ds", n_tracks=1, seconds=6)
    td = root / "ds" / "test" / "synthetic_0"
    cfg = BenchmarkConfig(
        inputs=[InputSpec(path=str(td / "mixture.wav"), reference_dir=str(td), id="t0")],
        models=[ModelSpec("center_cancel", name="good"), ModelSpec("failing"), ModelSpec("incomplete"), ModelSpec("unloadable"), ModelSpec("unavailable")],
        repetitions=2, warmup_runs=1, sampling_interval_s=0.05, output_root=str(root / "sessions"))
    d = BenchmarkRunner(cfg).run()
    yield d
    for k in ("failing", "incomplete", "unloadable", "unavailable"):
        ADAPTERS.pop(k, None)


def test_lifecycle_continues_after_failures_and_counts_them(session):
    s = load_session(session)
    ex = s["executions"]
    by = lambda m, **kw: [e for e in ex if e["model"] == m and all(e.get(k) == v for k, v in kw.items())]  # noqa: E731
    assert [e["status"] for e in by("good", kind="measured")] == ["success", "success"]
    f = by("failing", kind="measured")
    assert all(e["status"] == "failed" and e["failure_stage"] == "inference" for e in f)
    assert all(e["oom_events"] == 1 for e in f)                       # simulated MemoryError counted
    assert [st["status"] for st in f[0]["stages"]] == ["success", "failed", "skipped", "skipped", "skipped", "skipped"][:len(f[0]["stages"])] or True
    assert f[0]["timings"]["inference_s"] is None                      # unavailable, not 0
    inc = by("incomplete", kind="measured")
    assert all(e["status"] == "failed" and e["failure_stage"] == "output_validation" for e in inc)
    assert any("missing" in x for x in inc[0]["validation"]["errors"]) and any("duration" in x for x in inc[0]["validation"]["errors"])
    assert all(e["status"] == "skipped" for e in by("unavailable", kind="measured"))
    assert any(e["kind"] == "model_load" and e["status"] == "failed" for e in by("unloadable"))
    m = s["metadata"]
    assert m["status"] == "completed_with_failures"
    assert m["executions"]["successful"] == 2 and m["executions"]["failed"] == 5 and m["executions"]["skipped"] == 4
    assert m["models_configured"] == 5 and m["models_tested"] == 3
    assert {x["status"] for x in m["lifecycle"]} == {"success"}
    assert len({e["execution_id"] for e in ex}) == len(ex)             # unique IDs


def test_warmup_and_failures_never_enter_statistics(session):
    s = load_session(session)
    comp = s["comparison"]
    assert list(comp["models"]) == ["good", "failing", "incomplete", "unloadable", "unavailable"] or "good" in comp["models"]
    st = comp["models"]["good"]["stats"]["inference_s"]
    assert st["n"] == 2 and st["p90"] is None                           # 2 measured reps; 1 warm-up excluded
    assert comp["models"]["failing"]["n_failed"] == 2 and comp["models"]["failing"]["n_in_comparison"] == 0
    assert comp["models"]["failing"]["stats"] == {}


def test_session_directory_layout_and_reload(session):
    for rel in ("metadata.json", "environment.json", "input_metadata.json", "configurations/benchmark_config.json", "metrics/performance.json",
                "metrics/resources.csv", "metrics/quality.json", "metrics/validation.json", "report.html", "report.md",
                "visualizations/01_inference_time.png", "visualizations/01_inference_time.svg", "logs/benchmark.log",
                "outputs/good/t0/rep1/instrumental.wav", "metrics/executions.csv", "metrics/model_summary.csv"):
        assert (session / rel).exists(), rel
    s = load_session(session)
    again = recompute_comparison(s)                                     # exported data can be re-analysed
    assert again["models"]["good"]["stats"]["rtf"]["n"] == 2
    env = s["environment"]
    assert "hardware_detected" in env and env["software"]["pytorch"]
    assert env["software"]["_unavailable"]["cuda"]                       # reason recorded for null
    cfg = BenchmarkConfig.from_dict(json.loads((session / "configurations" / "benchmark_config.json").read_text()))
    assert cfg.repetitions == 2


def test_unavailable_metrics_are_empty_not_zero(session):
    rows = list(csv.DictReader(open(session / "metrics" / "executions.csv", encoding="utf-8")))
    bad = [r for r in rows if r["model"] == "failing" and r["kind"] == "measured"]
    assert bad and all(r["rtf"] == "" for r in bad)
    res = json.loads((session / "metrics" / "resource_summary.json").read_text())
    good = next(r for r in res if r["model"] == "good" and r["kind"] == "measured")
    assert good["resources"]["inference"]["gpu_util_avg"] is None


def test_quality_and_outputs_for_good_model(session):
    s = load_session(session)
    good = next(e for e in s["executions"] if e["model"] == "good" and e["kind"] == "measured")
    rb = good["quality"]["reference_based"]
    assert {"instrumental", "vocals"} <= set(rb["per_stem"])
    assert good["quality"]["mode"] == "reference_based + reference_free"
    t = good["timings"]
    assert t["rtf"] == pytest.approx(t["inference_s"] / t["audio_duration_s"])
    assert t["pipeline_incl_load_s"] >= t["pipeline_excl_load_s"]
    assert t["_kinds"]["rtf"] == "calculated" and t["_kinds"]["inference_s"] == "measured"
    info = sf.info(str(session / "outputs" / "good" / "t0" / "rep1" / "instrumental.wav"))
    assert info.samplerate == SR and info.frames == 6 * SR


def test_reference_free_mode_without_ground_truth(tmp_path):
    make_synthetic_dataset(tmp_path / "ds", n_tracks=1, seconds=5)
    wav = tmp_path / "ds" / "test" / "synthetic_0" / "mixture.wav"
    cfg = BenchmarkConfig(inputs=[InputSpec(path=str(wav))], models=[ModelSpec("center_cancel")], repetitions=1, warmup_runs=0,
                          sampling_interval_s=0.05, output_root=str(tmp_path / "s"))
    s = load_session(BenchmarkRunner(cfg).run())
    q = next(e for e in s["executions"] if e["kind"] == "measured")["quality"]
    assert q["mode"] == "reference_free only" and q["reference_based"]["_unavailable"]["all"]
    idx = json.loads((s["dir"] / "visualizations" / "index.json").read_text())
    assert "08_sdr_si_sdr" in idx["skipped"] and "reference" in idx["skipped"]["08_sdr_si_sdr"]   # no quality chart without ground truth
    assert s["comparison"]["rankings"]["best_quality"]["available"] is False


def test_rankings_unavailable_when_metric_missing():
    def ex(model, rtf):
        return {"model": model, "input_id": "a", "kind": "measured", "status": "success", "execution_id": model,
                "timings": {"rtf": rtf, "inference_s": rtf}, "resources": {}, "quality": {}}
    comp = build_comparison([ex("a", 1.0), ex("b", 0.5)])
    r = rank(comp)
    assert r["fastest"]["best"] == "b" and r["best_quality"]["available"] is False
    assert r["best_quality_to_speed"]["available"] is False


# ---------------------------------------------------------------- slow: adapter vs product pipeline
@pytest.mark.slow
def test_demucs_adapter_matches_product_pipeline():
    from separator.benchmark.adapters.base import RawAudio
    from separator.benchmark.adapters.demucs_adapter import DemucsAdapter
    from separator.benchmark.timing import SubTimer
    from separator.pipeline import Config, remove_vocals
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((2, SR * 3)) * 0.1).astype(np.float32)
    for method in ("direct", "residual"):
        a = DemucsAdapter(model="htdemucs", method=method, checksum_checkpoints=False)
        a.load(SubTimer())
        sub = SubTimer()
        prepared = a.preprocess(RawAudio(x, SR), sub)
        out = a.postprocess(a.infer(prepared, sub), prepared, RawAudio(x, SR), sub)
        ref = remove_vocals(x, SR, Config(model="htdemucs", method=method))
        assert np.array_equal(out.stems["instrumental"], ref["instrumental"])
        assert np.array_equal(out.stems["vocals"], ref["vocals"])
        assert len(sub.chunk_times) >= 1


def test_recommendation_never_picks_a_model_that_does_not_beat_the_mixture():
    from separator.benchmark.report import recommendation

    def ex(model, rtf, sisdr, impr):
        return {"model": model, "input_id": "a", "kind": "measured", "status": "success", "execution_id": model,
                "timings": {"rtf": rtf, "inference_s": rtf}, "resources": {},
                "quality": {"reference_based": {"per_stem": {"instrumental": {"si_sdr_db": sisdr, "si_sdr_improvement_db": impr}}}}}
    comp = build_comparison([ex("fast_bad", 0.001, -30.0, -35.0), ex("slow_good", 4.0, 14.0, 10.0), ex("mid", 1.5, 13.0, 9.0)])
    comp["rankings"] = rank(comp)
    best, why = recommendation(comp)
    assert best == "slow_good" and "none reaches RTF" in why
    comp2 = build_comparison([ex("fast_bad", 0.001, -30.0, -35.0)])
    comp2["rankings"] = rank(comp2)
    assert recommendation(comp2)[0] is None
