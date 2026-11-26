"""Experiment runner: compare configurations on reference tracks, rank by the product objective.

Usage:
  python -m separator.experiment --root data/musdb18hq --split test --max-tracks 5 --seconds 30 \
      --models htdemucs htdemucs_ft --methods direct residual --out results/run1
Omit --root to use a generated synthetic fixture (plumbing smoke test only).

Selection rule: every config is compared against the first (baseline) config. A candidate is REJECTED
if it loses more than --max-inst-drop dB of instrumental SI-SDR vs baseline, or fails the acceptance
gates (positive SI-SDR improvement, vocal leakage below the mixture's). Among accepted configs the
best mean combined score Q wins (instrument preservation weighs most), never merely the highest
vocal suppression.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from . import metrics
from .audio_io import save_wav
from .datasets import load_track, make_synthetic_dataset
from .pipeline import Config, separate_stems, reconstruct, resolve_device

try:
    import psutil
except ImportError:  # optional
    psutil = None


def hardware_info():
    import torch
    return {"platform": platform.platform(), "cpu_count": psutil.cpu_count() if psutil else None,
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 1) if psutil else None,
            "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__}


def run_experiments(tracks, configs, out_dir, seconds=None, save_audio=False, budget_s=None):
    """tracks: list of track dirs. configs: list[Config]. Returns list of per-(track,config) records."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records, t_start = [], time.perf_counter()
    stem_cache = {}
    for td in tracks:
        t = load_track(td, seconds=seconds)
        sr, mix = t["sr"], t["mixture"]
        for cfg in configs:
            if budget_s and time.perf_counter() - t_start > budget_s:
                print("experiment budget exhausted; stopping")
                return records
            if psutil:
                psutil.cpu_percent(None)
            key = (str(td), cfg.stem_key())
            if key not in stem_cache:  # model inference is shared across reconstruction methods
                stem_cache.clear()
                stem_cache[key] = separate_stems(mix, sr, cfg)
            stems, info = stem_cache[key]
            cpu = psutil.cpu_percent(None) if psutil else None
            msr = info["sample_rate"]
            if msr != sr:
                raise ValueError("reference sample rate differs from model rate; use 44.1 kHz data")
            n = min(mix.shape[1], stems["vocals"].shape[1])
            inst, voc = reconstruct({k: v[:, :n] for k, v in stems.items()}, mix[:, :n], cfg.method)
            m = metrics.evaluate_instrumental(inst, mix[:, :n], t["instrumental_ref"][:, :n], t["vocals"][:, :n], sr)
            m["length_match"] = bool(inst.shape[1] == mix.shape[1])
            rec = {"track": Path(td).name, "config": cfg.asdict(), "metrics": m,
                   "perf": {k: info[k] for k in ("inference_s", "audio_s", "rtf", "peak_vram_mb", "device")}
                           | {"cpu_percent_after_inference": cpu}}
            records.append(rec)
            if save_audio:
                d = out_dir / "audio" / Path(td).name
                d.mkdir(parents=True, exist_ok=True)
                tag = f"{cfg.model}_{cfg.method}"
                save_wav(d / f"{tag}_instrumental.wav", inst, sr)
            print(f"{rec['track']:<24} {cfg.model:<12} {cfg.method:<9} Q={m['score']['Q']:.3f} "
                  f"dSI-SDR={m['inst_si_sdr_improvement']:+.2f} leak_red={m['vocal_leak_reduction_db']:+.1f}dB "
                  f"rtf={info['rtf']:.2f}")
    return records


def aggregate(records):
    groups = {}
    for r in records:
        c = r["config"]
        groups.setdefault(json.dumps(c, sort_keys=True), []).append(r)
    out = []
    for k, rs in groups.items():
        def mean(f):
            return float(np.mean([f(r) for r in rs]))
        out.append({
            "config": json.loads(k), "n_tracks": len(rs),
            "inst_si_sdr": mean(lambda r: r["metrics"]["inst_si_sdr"]),
            "inst_si_sdr_improvement": mean(lambda r: r["metrics"]["inst_si_sdr_improvement"]),
            "sir_db": mean(lambda r: r["metrics"]["sir_db"]),
            "sar_db": mean(lambda r: r["metrics"]["sar_db"]),
            "vocal_leak_reduction_db": mean(lambda r: r["metrics"]["vocal_leak_reduction_db"]),
            "vocal_gain_remaining": mean(lambda r: r["metrics"]["vocal_gain"]),
            "log_spectral_distance_db": mean(lambda r: r["metrics"]["log_spectral_distance_db"]),
            "clipped_fraction": mean(lambda r: r["metrics"]["q_clipped_fraction"]),
            "P_instrument": mean(lambda r: r["metrics"]["score"]["P_instrument"]),
            "P_vocal": mean(lambda r: r["metrics"]["score"]["P_vocal"]),
            "P_artifact": mean(lambda r: r["metrics"]["score"]["P_artifact"]),
            "Q": mean(lambda r: r["metrics"]["score"]["Q"]),
            "rtf": mean(lambda r: r["perf"]["rtf"]),
            "peak_vram_mb": max(r["perf"]["peak_vram_mb"] for r in rs),
        })
    return out


def select(aggs, max_inst_drop=1.0, min_leak_reduction_db=3.0):
    """Compare each aggregate to the baseline (first) and pick a winner. Adds 'verdict' fields in place."""
    base = aggs[0]
    for a in aggs:
        reasons = []
        if a["inst_si_sdr_improvement"] <= 0:
            reasons.append("no positive instrumental SI-SDR improvement")
        if a["vocal_leak_reduction_db"] < min_leak_reduction_db:
            reasons.append(f"vocal leakage reduced < {min_leak_reduction_db} dB")
        if a is not base and base["inst_si_sdr"] - a["inst_si_sdr"] > max_inst_drop:
            reasons.append(f"instrumental SI-SDR dropped > {max_inst_drop} dB vs baseline")
        if a["clipped_fraction"] > 0.001:
            reasons.append("critical clipping")
        a["rejected"], a["reject_reasons"] = bool(reasons), reasons
        a["delta_vs_baseline"] = {k: a[k] - base[k] for k in
                                  ("inst_si_sdr", "vocal_leak_reduction_db", "Q", "rtf")}
    ok = [a for a in aggs if not a["rejected"]]
    return max(ok, key=lambda a: a["Q"]) if ok else None


def markdown_report(aggs, winner, hw, dataset_desc):
    L = [f"# Benchmark results\n\nDataset: {dataset_desc}\n\nHardware: `{json.dumps(hw)}`\n",
         "| model | method | n | inst SI-SDR | dSI-SDR | SIR | SAR | leak red. (dB) | vocal gain left | LSD | Q | RTF | verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in aggs:
        c = a["config"]
        v = "REJECTED: " + "; ".join(a["reject_reasons"]) if a["rejected"] else ("**WINNER**" if a is winner else "accepted")
        L.append(f"| {c['model']} | {c['method']} | {a['n_tracks']} | {a['inst_si_sdr']:.2f} | {a['inst_si_sdr_improvement']:+.2f} | "
                 f"{a['sir_db']:.1f} | {a['sar_db']:.1f} | {a['vocal_leak_reduction_db']:.1f} | {a['vocal_gain_remaining']:.3f} | "
                 f"{a['log_spectral_distance_db']:.2f} | {a['Q']:.3f} | {a['rtf']:.2f} | {v} |")
    L.append("\nNote: these numbers do not demonstrate *complete* vocal removal; residual vocal gain > 0 means audible leakage "
             "may remain. Subjective listening of shortlisted configs is still required.")
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", help="MUSDB18-HQ root; default: synthetic fixture")
    p.add_argument("--split", default="test")
    p.add_argument("--max-tracks", type=int, default=3)
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--models", nargs="+", default=["htdemucs"])
    p.add_argument("--methods", nargs="+", default=["direct", "residual"])
    p.add_argument("--shifts", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="results/run")
    p.add_argument("--budget-s", type=float, default=None)
    p.add_argument("--save-audio", action="store_true")
    a = p.parse_args(argv)

    if a.root:
        root, desc = Path(a.root), f"MUSDB18-HQ ({a.split} split), first {a.max_tracks} tracks, {a.seconds}s excerpts"
    else:
        root = make_synthetic_dataset(Path(a.out) / "synthetic", n_tracks=a.max_tracks, seconds=min(a.seconds, 10))
        desc = "SYNTHETIC fixture (plumbing smoke test only, not representative of real music)"
    tracks = [d for d in sorted((root / a.split).glob("*")) if d.is_dir()][: a.max_tracks]
    configs = [Config(model=m, method=me, shifts=a.shifts, device=a.device) for m in a.models for me in a.methods]
    records = run_experiments(tracks, configs, a.out, seconds=a.seconds, save_audio=a.save_audio, budget_s=a.budget_s)
    aggs = aggregate(records)
    winner = select(aggs)
    hw = hardware_info()
    out = Path(a.out)
    (out / "per_track.json").write_text(json.dumps(records, indent=2))
    (out / "summary.json").write_text(json.dumps({"dataset": desc, "hardware": hw, "aggregate": aggs,
                                                  "winner": winner["config"] if winner else None}, indent=2))
    (out / "report.md").write_text(markdown_report(aggs, winner, hw, desc))
    print((out / "report.md").read_text())


if __name__ == "__main__":
    main()
