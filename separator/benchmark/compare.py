"""Aggregation and model comparison.

Methodology (also written into every report):
  * Only MEASURED, SUCCESSFUL runs enter statistics; warm-up runs are never included; failures/skips are
    counted and reported separately.
  * Models with no successful measured run at all are reported (failed/skipped counts, reasons) but cannot be
    compared. The remaining ("comparable") models are compared on the COMMON INPUTS only: inputs on which every
    comparable model has >= 1 successful measured run. Inputs excluded for that reason are listed.
  * Pooled statistics mix between-input and between-run variation; per-input statistics are stored too.
  * There is NO combined "overall winner". Independent rankings are given per criterion; the trade-off
    ranking is defined below.
"""
import math

from .stats import summarize

METHODOLOGY = {
    "statistics": "mean/median/sample-std/min/max/P90/P95 over measured successful runs on common inputs; P90 needs n>=10, P95 n>=20",
    "common_inputs": "comparable models (>=1 successful run) are compared only on inputs where each of them has a successful measured run; models with no successful run are listed separately",
    "no_overall_winner": "no weighted overall score is computed; rankings below are independent per criterion",
    "ranking_fastest": "lowest mean RTF (inference_time / audio_duration)",
    "ranking_best_quality": "highest mean instrumental SI-SDR (dB) against ground truth; unavailable without references",
    "ranking_lowest_memory": "lowest mean peak process RSS during inference (MB). Models run sequentially in one process, so RSS can include allocator residue from earlier models; 'footprint' = peak - RSS before load is also reported",
    "ranking_tradeoff": "quality-to-speed: Pareto-optimal set on (instrumental SI-SDR up, RTF down), listed by quality; plus efficiency = instrumental SI-SDR improvement over the mixture (dB) per unit RTF, defined only when the improvement is > 0",
}

# flat metric key -> getter(execution) ; getters return None when unavailable (never 0)
def _g(d, *path):
    for p in path:
        if d is None or not isinstance(d, dict):
            return None
        d = d.get(p)
    return d


def flatten(ex):
    t, r, q = ex.get("timings") or {}, ex.get("resources") or {}, ex.get("quality") or {}
    inf, pipe = r.get("inference") or {}, r.get("pipeline") or {}
    rb, rf = q.get("reference_based") or {}, q.get("reference_free") or {}
    ps = _g(rb, "per_stem") or {}
    out = {
        "load_time_s": ex.get("model_load_time_s"),
        "preprocess_s": t.get("preprocessing_total_s"), "inference_s": t.get("inference_s"),
        "postprocess_s": t.get("postprocessing_total_s"), "pipeline_excl_load_s": t.get("pipeline_excl_load_s"),
        "pipeline_incl_load_s": t.get("pipeline_incl_load_s"), "rtf": t.get("rtf"), "throughput_x_realtime": t.get("throughput_x_realtime"),
        "e2e_rtf": t.get("e2e_rtf_excl_load"), "e2e_rtf_incl_load": t.get("e2e_rtf_incl_load"),
        "inference_per_audio_minute_s": t.get("inference_per_audio_minute_s"),
        "chunk_mean_s": t.get("chunk_mean_s"), "chunk_median_s": t.get("chunk_median_s"), "chunk_min_s": t.get("chunk_min_s"),
        "chunk_max_s": t.get("chunk_max_s"), "n_chunks": t.get("n_chunks"), "non_forward_overhead_s": t.get("non_forward_overhead_s"),
        "cpu_avg_sys_pct": inf.get("sys_cpu_avg_pct"), "cpu_peak_sys_pct": inf.get("sys_cpu_peak_pct"),
        "proc_cpu_avg_pct_of_system": inf.get("proc_cpu_avg_pct_of_system"), "proc_cpu_avg_pct_one_core": inf.get("proc_cpu_avg_pct"),
        "proc_cpu_peak_pct_one_core": inf.get("proc_cpu_peak_pct"), "cpu_time_s": inf.get("cpu_time_s"),
        "ram_initial_mb": inf.get("ram_initial_mb"), "ram_avg_mb": inf.get("ram_avg_mb"), "ram_peak_mb": inf.get("ram_peak_mb"), "ram_increase_mb": inf.get("ram_increase_mb"),
        "ram_footprint_mb": ex.get("ram_footprint_mb"),
        "gpu_util_avg_pct": inf.get("gpu_util_avg"), "gpu_mem_peak_mb": inf.get("gpu_mem_peak"),
        "pipeline_ram_peak_mb": pipe.get("ram_peak_mb"),
    }
    for stem, pre in (("instrumental", "inst"), ("vocals", "voc")):
        s = ps.get(stem) or {}
        for k in ("sdr_db", "si_sdr_db", "sir_db", "sar_db", "sdr_improvement_db", "si_sdr_improvement_db"):
            out[f"{pre}_{k}"] = s.get(k)
    ov = rb.get("overall") or {}
    for k in ("sdr_db", "si_sdr_db", "sir_db", "sar_db", "sdr_improvement_db"):
        out[f"overall_{k}"] = ov.get(k)
    for k in ("vocal_leakage_proxy_spectral_corr", "instrumental_mixture_correlation", "vocal_stem_level_vs_mixture",
              "vocal_band_retention_db", "high_band_retention_db", "noise_floor_dbfs", "loudness_variation_db_std",
              "reconstruction_error_db"):
        out[f"rf_{k}"] = rf.get(k)
    return out


def _models_in_order(execs):
    seen = []
    for e in execs:
        if e["model"] not in seen:
            seen.append(e["model"])
    return seen


def build_comparison(execs, human_eval=None):
    measured = [e for e in execs if e.get("kind") == "measured"]
    models = _models_in_order(measured)
    ok = {m: [e for e in measured if e["model"] == m and e["status"] == "success"] for m in models}
    inputs_ok = {m: {e["input_id"] for e in ok[m]} for m in models}
    comparable = [m for m in models if ok[m]]
    common = sorted(set.intersection(*[inputs_ok[m] for m in comparable])) if comparable else []
    all_inputs = sorted({e["input_id"] for e in measured})
    comp = {"methodology": METHODOLOGY, "common_inputs": common, "comparable_models": comparable,
            "not_comparable_models": [m for m in models if m not in comparable],
            "excluded_inputs": {i: "not successful for every model" for i in all_inputs if i not in common}, "models": {}}
    for m in models:
        mine = [e for e in measured if e["model"] == m]
        sel = [e for e in ok[m] if e["input_id"] in common]
        flat = [flatten(e) for e in sel]
        keys = sorted({k for f in flat for k in f}) if flat else []
        stats = {k: summarize([f.get(k) for f in flat]) for k in keys}
        by_input = {}
        for i in common:
            fi = [flatten(e) for e in sel if e["input_id"] == i]
            by_input[i] = {k: summarize([f.get(k) for f in fi]) for k in keys}
        comp["models"][m] = {"n_success": len([e for e in mine if e["status"] == "success"]),
                             "n_failed": len([e for e in mine if e["status"] == "failed"]),
                             "n_skipped": len([e for e in mine if e["status"] == "skipped"]),
                             "n_in_comparison": len(sel), "stats": stats, "by_input": by_input,
                             "failure_reasons": sorted({(e.get("error") or {}).get("message", "?")[:200]
                                                        for e in mine if e["status"] in ("failed", "skipped")})}
        if human_eval and m in human_eval:
            comp["models"][m]["human_eval"] = human_eval[m]
    comp["rankings"] = rank(comp)
    return comp


def mean_of(comp, model, key):
    s = comp["models"][model]["stats"].get(key)
    return s["mean"] if s else None


def _rank(comp, key, higher_better, unit, note=None):
    rows = [(m, mean_of(comp, m, key)) for m in comp["comparable_models"]]
    have = [(m, v) for m, v in rows if v is not None]
    if len(have) < len(rows) or not have:
        missing = [m for m, v in rows if v is None]
        return {"available": False, "reason": f"metric '{key}' unavailable for: {missing or 'all models'}"}
    have.sort(key=lambda x: x[1], reverse=higher_better)
    return {"available": True, "metric": key, "unit": unit, "ordered": [{"model": m, "value": v} for m, v in have],
            "best": have[0][0], **({"note": note} if note else {})}


def pareto(comp, qkey="inst_si_sdr_db", tkey="rtf"):
    pts = [(m, mean_of(comp, m, qkey), mean_of(comp, m, tkey)) for m in comp["comparable_models"]]
    if any(q is None or t is None for _, q, t in pts) or not pts:
        return None
    front = [m for m, q, t in pts if not any((q2 >= q and t2 <= t) and (q2 > q or t2 < t) for m2, q2, t2 in pts if m2 != m)]
    return sorted(front, key=lambda m: -mean_of(comp, m, qkey))


def rank(comp):
    r = {
        "fastest": _rank(comp, "rtf", False, "RTF (lower = faster)"),
        "best_quality": _rank(comp, "inst_si_sdr_db", True, "dB instrumental SI-SDR"),
        "lowest_memory": _rank(comp, "ram_peak_mb", False, "MB peak process RSS during inference",
                               note="models run sequentially in one process; see footprint column for incremental memory"),
    }
    front = pareto(comp)
    eff = {}
    for m in comp["comparable_models"]:
        imp, rtf = mean_of(comp, m, "inst_si_sdr_improvement_db"), mean_of(comp, m, "rtf")
        peak, cpu = mean_of(comp, m, "ram_peak_mb"), mean_of(comp, m, "proc_cpu_avg_pct_one_core")
        eff[m] = {
            "si_sdr_improvement_db": imp,
            "db_per_rtf_unit": (imp / rtf) if (imp is not None and rtf and imp > 0) else None,
            "db_per_gb_peak_ram": (imp / (peak / 1024)) if (imp is not None and peak and imp > 0) else None,
            "db_per_busy_core": (imp / (cpu / 100)) if (imp is not None and cpu and imp > 0) else None,
        }
    r["efficiency"] = eff
    vals = {m: e["db_per_rtf_unit"] for m, e in eff.items() if e["db_per_rtf_unit"] is not None}
    if front is None or not vals:
        r["best_quality_to_speed"] = {"available": False, "reason": "needs ground-truth quality and RTF for all models, with a positive SI-SDR improvement"}
    else:
        best = max(vals, key=vals.get)
        r["best_quality_to_speed"] = {"available": True, "pareto_front": front, "best_by_db_per_rtf": best,
                                      "note": "dB-per-RTF strongly favours very fast models; use the Pareto set to see non-dominated trade-offs"}
    return r
