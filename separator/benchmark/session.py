"""Load a saved benchmark session so it can be re-reported or compared with other sessions."""
import csv
import json
from pathlib import Path

from .compare import build_comparison, rank


def _num(v):
    if v == "" or v is None:
        return None
    try:
        return float(v)
    except ValueError:
        return v


def load_session(path):
    d = Path(path)
    j = lambda *p: json.loads((d.joinpath(*p)).read_text(encoding="utf-8"))  # noqa: E731
    s = {"dir": d, "metadata": j("metadata.json"), "environment": j("environment.json"),
         "inputs": j("input_metadata.json"), "executions": j("metrics", "executions.json"),
         "models": {}}
    for f in (d / "configurations").glob("model_*.json"):
        m = json.loads(f.read_text(encoding="utf-8"))
        s["models"][m["label"]] = m
    cmp_path = d / "metrics" / "comparison.json"
    s["comparison"] = json.loads(cmp_path.read_text(encoding="utf-8")) if cmp_path.exists() else None
    q = d / "metrics" / "quality.json"
    s["quality"] = json.loads(q.read_text(encoding="utf-8")) if q.exists() else {}
    rows = []
    rp = d / "metrics" / "resources.csv"
    if rp.exists():
        with open(rp, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append({k: (_num(v) if k not in ("execution_id", "model", "input_id", "kind", "stage") else v) for k, v in r.items()})
    s["resources"] = rows
    return s


def recompute_comparison(session):
    """Rebuild statistics/rankings from the raw executions (e.g. after changing methodology)."""
    c = build_comparison(session["executions"], (session.get("quality") or {}).get("human_evaluation"))
    c["rankings"] = rank(c)
    return c


def compare_sessions(dirs):
    """Cross-session table of key model metrics. Flags differing environments / inputs instead of hiding them."""
    out, warnings, ref = [], [], None
    for dd in dirs:
        s = load_session(dd)
        sig = {"cpu": ((s["environment"].get("hardware_detected") or {}).get("cpu") or {}).get("model"),
               "torch": (s["environment"].get("software") or {}).get("pytorch"),
               "inputs": sorted(i.get("file", {}).get("sha256", "") for i in s["inputs"].values())}
        if ref is None:
            ref = sig
        else:
            for k in sig:
                if sig[k] != ref[k]:
                    warnings.append(f"{Path(dd).name}: {k} differs from the first session ({sig[k]} vs {ref[k]}); results are not directly comparable")
        for m, md in (s["comparison"] or {}).get("models", {}).items():
            st = md["stats"]
            g = lambda k: (st.get(k) or {}).get("mean")  # noqa: E731
            out.append({"session": s["metadata"]["session_id"], "model": m, "rtf": g("rtf"), "inference_s": g("inference_s"),
                        "ram_peak_mb": g("ram_peak_mb"), "inst_si_sdr_db": g("inst_si_sdr_db")})
    return {"rows": out, "warnings": warnings}
