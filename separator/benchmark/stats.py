"""Descriptive statistics over repeated measurements (warm-up runs are never passed in here)."""
import numpy as np

MIN_N_P90 = 10   # a 90th percentile from fewer than 10 samples is just the max/second-max
MIN_N_P95 = 20


def summarize(values):
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    n = len(vals)
    out = {"n": n, "mean": None, "median": None, "std": None, "min": None, "max": None, "p90": None, "p95": None,
           "_unavailable": {}}
    if n == 0:
        out["_unavailable"] = {k: "no successful measurements" for k in ("mean", "median", "std", "min", "max", "p90", "p95")}
        return out
    a = np.asarray(vals)
    out.update(mean=float(a.mean()), median=float(np.median(a)), min=float(a.min()), max=float(a.max()))
    if n >= 2:
        out["std"] = float(a.std(ddof=1))   # sample standard deviation
    else:
        out["_unavailable"]["std"] = "needs n >= 2"
    if n >= MIN_N_P90:
        out["p90"] = float(np.percentile(a, 90))
    else:
        out["_unavailable"]["p90"] = f"needs n >= {MIN_N_P90} for a meaningful estimate (n={n})"
    if n >= MIN_N_P95:
        out["p95"] = float(np.percentile(a, 95))
    else:
        out["_unavailable"]["p95"] = f"needs n >= {MIN_N_P95} for a meaningful estimate (n={n})"
    return out


def chunk_stats(chunk_times):
    """Per-forward-call timing statistics (seconds)."""
    if not chunk_times:
        return None
    a = np.asarray(chunk_times, dtype=float)
    return {"n_chunks": int(a.size), "mean_s": float(a.mean()), "median_s": float(np.median(a)),
            "min_s": float(a.min()), "max_s": float(a.max()), "sum_s": float(a.sum())}
