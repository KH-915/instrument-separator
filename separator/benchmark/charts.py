"""Benchmark charts (PNG + SVG). A chart is skipped, with a recorded reason, when its data is unavailable."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = ["#3b5bdb", "#e8590c", "#2f9e44", "#ae3ec9", "#e03131", "#0c8599", "#f08c00", "#5c940d"]


def _stat(comp, m, key, field="mean"):
    s = comp["models"][m]["stats"].get(key)
    return s[field] if s else None


def make_charts(session, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    comp = session["comparison"]
    produced, skipped = [], {}
    if not comp or not comp["comparable_models"]:
        (out / "index.json").write_text(json.dumps({"produced": [], "skipped": {"all": "no successful measured runs"}}))
        return
    models = list(comp["comparable_models"])
    color = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(models)}
    n_in = len(comp["common_inputs"])

    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(out / f"{name}.{ext}", dpi=140)
        plt.close(fig)
        produced.append(name)

    def bar(name, title, ylabel, key, log=False, extra=None):
        vals = [_stat(comp, m, key) for m in models]
        if any(v is None for v in vals):
            skipped[name] = f"metric '{key}' unavailable for: {[m for m, v in zip(models, vals) if v is None]}"
            return
        fig, ax = plt.subplots(figsize=(max(5, 1.6 * len(models) + 2), 4))
        err = [(_stat(comp, m, key, "std") or 0) for m in models]
        ax.bar(models, vals, color=[color[m] for m in models], yerr=err, capsize=4)
        ax.set_title(f"{title} (mean ± sample std, {n_in} input(s))")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Model")
        if log:
            ax.set_yscale("log")
        if extra:
            extra(ax)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        save(fig, name)

    bar("01_inference_time", "Inference time", "Inference time (s)", "inference_s")

    # 02 end-to-end: excl / incl load grouped
    ex, inc = [_stat(comp, m, "pipeline_excl_load_s") for m in models], [_stat(comp, m, "pipeline_incl_load_s") for m in models]
    if any(v is None for v in ex + inc):
        skipped["02_end_to_end_time"] = "pipeline times unavailable"
    else:
        fig, ax = plt.subplots(figsize=(max(5, 1.8 * len(models) + 2), 4))
        x = range(len(models))
        ax.bar([i - 0.2 for i in x], ex, 0.4, label="excluding model loading", color="#3b5bdb")
        ax.bar([i + 0.2 for i in x], inc, 0.4, label="including model loading", color="#adb5bd")
        ax.set_xticks(list(x))
        ax.set_xticklabels(models, rotation=20, ha="right")
        ax.set_ylabel("End-to-end pipeline time (s)")
        ax.set_xlabel("Model")
        ax.set_title("End-to-end execution time (mean)")
        ax.legend()
        save(fig, "02_end_to_end_time")

    bar("03_rtf", "Real-time factor", "RTF = inference time / audio duration (dimensionless, lower is faster)", "rtf",
        log=True, extra=lambda ax: ax.axhline(1.0, color="k", ls="--", lw=1, label="real time (RTF = 1)") or ax.legend())

    # time-series charts: first successful measured run of each model on the first common input
    series = {}
    if comp["common_inputs"]:
        for m in models:
            ex_ids = [e["execution_id"] for e in session["executions"] if e["model"] == m and e["kind"] == "measured"
                      and e["status"] == "success" and e["input_id"] == comp["common_inputs"][0]]
            if ex_ids:
                rows = [r for r in session["resources"] if r["execution_id"] == ex_ids[0]]
                series[m] = rows

    def timeline(name, title, col, ylabel, ylim=None):
        have = {m: [(r["t_s"], r[col]) for r in rows if r.get(col) is not None] for m, rows in series.items()}
        have = {m: v for m, v in have.items() if len(v) >= 2}
        if not have:
            skipped[name] = f"no '{col}' samples (unsupported sensor, or runs shorter than the sampling interval)"
            return
        fig, ax = plt.subplots(figsize=(7.5, 4))
        for m, pts in have.items():
            t0 = pts[0][0]
            ax.plot([t - t0 for t, _ in pts], [v for _, v in pts], label=m, color=color[m], marker="o", ms=3, lw=1.5)
        ax.set_xlabel("Time since start of execution (s)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if ylim:
            ax.set_ylim(*ylim)
        ax.legend()
        save(fig, name)

    timeline("04_cpu_over_time", "System CPU utilization over time (first measured run)", "sys_cpu_pct", "CPU utilization (% of all logical CPUs)", (0, 100))
    timeline("05_ram_over_time", "Process RAM (RSS) over time (first measured run)", "proc_rss_mb", "Process RSS (MB)")
    timeline("06_gpu_over_time", "GPU utilization over time (first measured run)", "gpu_util_pct", "GPU utilization (%)", (0, 100))

    # 07 peak memory
    peaks = [_stat(comp, m, "ram_peak_mb") for m in models]
    foot = [_stat(comp, m, "ram_footprint_mb") for m in models]
    if any(v is None for v in peaks):
        skipped["07_peak_memory"] = "peak RAM unavailable"
    else:
        fig, ax = plt.subplots(figsize=(max(5, 1.8 * len(models) + 2), 4))
        x = range(len(models))
        ax.bar([i - 0.2 for i in x], peaks, 0.4, label="peak process RSS during inference", color="#e8590c")
        if all(v is not None for v in foot):
            ax.bar([i + 0.2 for i in x], foot, 0.4, label="footprint (peak − RSS before load)", color="#adb5bd")
        ax.set_xticks(list(x))
        ax.set_xticklabels(models, rotation=20, ha="right")
        ax.set_ylabel("Memory (MB)")
        ax.set_xlabel("Model")
        ax.set_title("Peak memory (mean)")
        ax.legend()
        save(fig, "07_peak_memory")

    # 08-10 need ground-truth quality
    q = [_stat(comp, m, "inst_si_sdr_db") for m in models]
    if any(v is None for v in q):
        why = "no ground-truth stems for the common inputs: reference-based quality charts not generated"
        for n in ("08_sdr_si_sdr", "09_quality_vs_time", "10_quality_vs_memory"):
            skipped[n] = why
    else:
        keys = [("inst_sdr_db", "Instrumental SDR"), ("inst_si_sdr_db", "Instrumental SI-SDR"),
                ("voc_sdr_db", "Vocals SDR"), ("voc_si_sdr_db", "Vocals SI-SDR")]
        keys = [(k, l) for k, l in keys if all(_stat(comp, m, k) is not None for m in models)]
        fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(models) * len(keys) / 2 + 3), 4))
        w = 0.8 / len(models)
        for i, m in enumerate(models):
            ax.bar([j + i * w for j in range(len(keys))], [_stat(comp, m, k) for k, _ in keys], w, label=m, color=color[m])
        ax.set_xticks([j + 0.4 - w / 2 for j in range(len(keys))])
        ax.set_xticklabels([l for _, l in keys])
        ax.set_ylabel("dB (higher is better)")
        ax.set_xlabel("Metric (ground-truth based)")
        ax.set_title("SDR / SI-SDR comparison (mean)")
        ax.axhline(0, color="k", lw=0.8)
        ax.legend()
        save(fig, "08_sdr_si_sdr")
        for name, xkey, xl, title, log in (("09_quality_vs_time", "inference_s", "Inference time (s, log scale)", "Quality vs inference time", True),
                                           ("10_quality_vs_memory", "ram_peak_mb", "Peak process RSS (MB)", "Quality vs memory", False)):
            xs = [_stat(comp, m, xkey) for m in models]
            if any(v is None for v in xs):
                skipped[name] = f"'{xkey}' unavailable"
                continue
            fig, ax = plt.subplots(figsize=(6.5, 4.5))
            for m, xv, yv in zip(models, xs, q):
                ax.scatter(xv, yv, s=90, color=color[m], label=m, zorder=3)
                ax.annotate(m, (xv, yv), textcoords="offset points", xytext=(6, 6), fontsize=8)
            if log:
                ax.set_xscale("log")
            ax.set_xlabel(xl)
            ax.set_ylabel("Instrumental SI-SDR (dB, higher is better)")
            ax.set_title(title)
            ax.grid(alpha=0.3)
            ax.legend()
            save(fig, name)
    (out / "index.json").write_text(json.dumps({"produced": produced, "skipped": skipped}, indent=2))
