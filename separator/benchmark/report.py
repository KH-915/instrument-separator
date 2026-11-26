"""Markdown + self-contained interactive HTML report built from a loaded session (so it can be regenerated)."""
import html
import json
from pathlib import Path

NA = "n/a"
MAX_RTF_FOR_RECOMMENDATION = 1.0   # "real time or faster"; stated rule, not a weighted score


def f(v, nd=2, unit=""):
    if v is None:
        return NA
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int,)):
        return f"{v:,}{unit}"
    if isinstance(v, float):
        if v != 0 and abs(v) < 10 ** (-nd):     # keep tiny values (e.g. RTF 0.0002) visible
            return f"{v:.3g}{unit}"
        return f"{v:.{nd}f}{unit}"
    return str(v)


class Doc:
    def __init__(self):
        self.blocks = []

    def h(self, n, t): self.blocks.append(("h", n, t))
    def p(self, t): self.blocks.append(("p", t))
    def ul(self, items): self.blocks.append(("ul", list(items)))
    def table(self, headers, rows, caption=None): self.blocks.append(("table", headers, rows, caption))
    def img(self, name, caption): self.blocks.append(("img", name, caption))

    def md(self):
        o = []
        for b in self.blocks:
            if b[0] == "h":
                o.append("#" * b[1] + " " + b[2] + "\n")
            elif b[0] == "p":
                o.append(b[1] + "\n")
            elif b[0] == "ul":
                o.append("\n".join(f"- {i}" for i in b[1]) + "\n")
            elif b[0] == "table":
                if b[3]:
                    o.append(f"*{b[3]}*\n")
                o.append("| " + " | ".join(b[1]) + " |\n|" + "---|" * len(b[1]) + "\n" +
                         "\n".join("| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in b[2]) + "\n")
            elif b[0] == "img":
                o.append(f"![{b[2]}](visualizations/{b[1]}.png)\n")
        return "\n".join(o)

    def html(self, title, base):
        o = []
        for b in self.blocks:
            if b[0] == "h":
                o.append(f"<h{b[1]}>{html.escape(b[2])}</h{b[1]}>")
            elif b[0] == "p":
                o.append(f"<p>{html.escape(b[1])}</p>")
            elif b[0] == "ul":
                o.append("<ul>" + "".join(f"<li>{html.escape(str(i))}</li>" for i in b[1]) + "</ul>")
            elif b[0] == "table":
                cap = f"<caption>{html.escape(b[3])}</caption>" if b[3] else ""
                o.append(f"<div class='tw'><table class='sortable'>{cap}<thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in b[1]) +
                         "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in b[2]) +
                         "</tbody></table></div>")
            elif b[0] == "img":
                svg = base / "visualizations" / f"{b[1]}.svg"
                body = svg.read_text(encoding="utf-8") if svg.exists() else ""
                body = body[body.find("<svg"):]
                o.append(f"<figure>{body}<figcaption>{html.escape(b[2])}</figcaption></figure>")
        return _HTML.format(title=html.escape(title), body="\n".join(o))


_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
:root{{--bg:#fff;--fg:#1b1d22;--mut:#6a6f7a;--card:#f4f5f8;--line:#d9dce3;--acc:#3b5bdb}}
@media(prefers-color-scheme:dark){{:root{{--bg:#14161a;--fg:#e8eaee;--mut:#98a0ad;--card:#1d2026;--line:#2e323b;--acc:#7c93f5}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,sans-serif}}main{{max-width:1100px;margin:0 auto;padding:24px 16px 64px}}
h1{{font-size:1.6rem}}h2{{margin-top:2.2rem;border-bottom:1px solid var(--line);padding-bottom:4px}}h3{{margin-top:1.4rem}}
.tw{{overflow-x:auto}}table{{border-collapse:collapse;margin:10px 0;font-size:.88rem}}caption{{text-align:left;color:var(--mut);padding:4px 0}}
th,td{{border:1px solid var(--line);padding:4px 8px;text-align:left;white-space:nowrap}}th{{background:var(--card);cursor:pointer}}
figure{{margin:14px 0;background:#fff;border-radius:8px;padding:8px;overflow-x:auto}}figure svg{{max-width:100%;height:auto}}figcaption{{color:#555;font-size:.85rem}}
</style></head><body><main>{body}</main><script>
document.querySelectorAll('table.sortable').forEach(t=>t.querySelectorAll('th').forEach((th,i)=>th.onclick=()=>{{
const b=t.tBodies[0],rows=[...b.rows],asc=th.dataset.asc!=='1';th.dataset.asc=asc?'1':'0';
const v=r=>r.cells[i].textContent.replace(/,/g,'');
rows.sort((a,c)=>{{const x=parseFloat(v(a)),y=parseFloat(v(c));const n=!isNaN(x)&&!isNaN(y);return(n?x-y:v(a).localeCompare(v(c)))*(asc?1:-1)}});
rows.forEach(r=>b.appendChild(r))}}));
</script></body></html>"""


def _mean(comp, m, k):
    s = comp["models"][m]["stats"].get(k)
    return s["mean"] if s else None


def recommendation(comp):
    """Explicit rule (not a weighted score):
    1. eligibility gate: mean instrumental SI-SDR improvement over the mixture must be > 0 dB (a model that does not
       beat doing nothing is never recommended, however fast);
    2. among eligible Pareto-optimal models (SI-SDR up / RTF down) with mean RTF <= 1, take the best SI-SDR;
    3. if none is real-time, take the best-SI-SDR eligible Pareto model and say so."""
    q = comp["rankings"]["best_quality_to_speed"]
    if not q.get("available"):
        return None, "Recommendation needs ground-truth quality for every compared model; with reference-free proxies only, no model is recommended."
    eligible = [m for m in q["pareto_front"] if (_mean(comp, m, "inst_si_sdr_improvement_db") or 0) > 0]
    if not eligible:
        return None, "No model achieved a positive instrumental SI-SDR improvement over the mixture, so none is recommended."
    rt = [m for m in eligible if (_mean(comp, m, "rtf") or 9e9) <= MAX_RTF_FOR_RECOMMENDATION]
    pool = rt or eligible
    best = max(pool, key=lambda m: _mean(comp, m, "inst_si_sdr_db"))
    rule = (f"Rule: eligible = positive instrumental SI-SDR improvement; among eligible Pareto-optimal models "
            f"{'with mean RTF <= %s (real time or faster)' % MAX_RTF_FOR_RECOMMENDATION if rt else '(none reaches RTF <= %s, so speed could not be a criterion on this hardware)' % MAX_RTF_FOR_RECOMMENDATION}, "
            f"the highest instrumental SI-SDR. Eligible Pareto set: {eligible}; its mean RTF = {_mean(comp, best, 'rtf'):.3g}.")
    return best, rule


def build_doc(s):
    md, env, comp = s["metadata"], s["environment"], s["comparison"]
    d = Doc()
    d.h(1, f"Audio Separation Benchmark - {md['session_id']}")
    d.p(f"Status: {md['status']} | started {md['started_utc']} UTC ({md['started_local']} local, {md['timezone']}) | duration {f(md['duration_s'], 1)} s | "
        f"app v{md['application_version']} | git: {f((md['git'] or {}).get('commit'))}")
    c = md["executions"]
    # ---------------- 1
    d.h(2, "1. Executive summary")
    d.p("Objective: compare audio source-separation models on (1) processing speed, (2) computational resource use and (3) separation quality, "
        "under identical inputs and measurement boundaries. All numbers are measured on this machine; metrics that could not be measured are shown as n/a with the reason given in the relevant section.")
    d.ul([f"Models configured/tested: {md['models_configured']}/{md['models_tested']}",
          f"Measured executions: {c['measured_executions']} (successful {c['successful']}, failed {c['failed']}, skipped {c['skipped']}); warm-up executions (excluded from statistics): {c['warmup_executions']}",
          f"Repetitions per input: {md['config']['repetitions']}, warm-up runs per model: {md['config']['warmup_runs']}",
          "Inputs: " + "; ".join(f"{k} ({f(v['file']['duration_s'], 1)} s, {v['file']['sample_rate']} Hz, {v['file']['channels']} ch)" for k, v in s["inputs"].items() if v.get("file"))])
    if not comp or not comp["comparable_models"]:
        d.p("No model produced a successful measured run, so no comparison could be computed. See Section 8 for the recorded errors.")
        return _tail(d, s)
    rk = comp["rankings"]
    d.p("Best by category (independent rankings; no overall winner is defined):")
    items = []
    for key, name in (("fastest", "Fastest (lowest RTF)"), ("best_quality", "Best quality (highest instrumental SI-SDR)"), ("lowest_memory", "Lowest memory (peak RSS)")):
        r = rk[key]
        items.append(f"{name}: {r['best']} ({f(r['ordered'][0]['value'])})" if r.get("available") else f"{name}: unavailable - {r['reason']}")
    t = rk["best_quality_to_speed"]
    items.append(f"Best quality-to-speed trade-off: Pareto set {t['pareto_front']}; best dB-per-RTF: {t['best_by_db_per_rtf']}" if t.get("available")
                 else f"Best quality-to-speed trade-off: unavailable - {t['reason']}")
    d.ul(items)
    if comp["excluded_inputs"]:
        d.p(f"WARNING: inputs excluded from the comparison because not every model succeeded on them: {comp['excluded_inputs']}")
    # ---------------- 2
    d.h(2, "2. Benchmark environment")
    hw, sw = env["hardware_detected"], env["software"]
    cpu, gpu, ram = hw["cpu"], hw["gpu"], hw["ram"]
    unav = lambda r: "; ".join(f"{k}: {v}" for k, v in (r.get("_unavailable") or {}).items())  # noqa: E731
    d.table(["Component", "Detected", "Notes / unavailable"], [
        ["CPU", f"{f(cpu.get('manufacturer'))} {f(cpu.get('model'))}", unav(cpu)],
        ["CPU architecture / cores", f"{f(cpu.get('architecture'))}; {f(cpu.get('physical_cores'))} physical / {f(cpu.get('logical_processors'))} logical", ""],
        ["CPU frequency", f"max {f(cpu.get('max_frequency_mhz'), 0)} MHz", ""],
        ["GPU(s) detected", "; ".join(f"{g.get('model')} [{g.get('manufacturer')}] ({f(g.get('memory_mb'), 0)} MB)" for g in gpu.get("devices", [])) or "none", unav(gpu) + " " + " ".join(g.get("note", "") for g in gpu.get("devices", []))],
        ["RAM", f"{f(ram['total_mb'], 0)} MB total; {f(ram['available_at_detection_mb'], 0)} MB available at detection", ""],
        ["Storage (output drive)", f"{f(hw['storage'].get('media_type'))} {f(hw['storage'].get('device'), 0) if hw['storage'].get('device') else ''}", unav(hw["storage"])],
        ["OS", f"{env['operating_system']['platform']} ({env['operating_system']['version']})", ""]], "Hardware that EXISTS (detected)")
    libs = sw["audio_and_support_libraries"]
    d.table(["Software", "Version / value", "Notes"], [
        ["Python", sw["python"], sw["python_implementation"]], ["PyTorch", sw["pytorch"], ""],
        ["CUDA", f(sw.get("cuda")), unav(sw)], ["ONNX Runtime", f(sw.get("onnxruntime")), ""], ["NumPy", sw["numpy"], ""],
        ["Audio/support libs", ", ".join(f"{k} {v}" for k, v in libs.items() if v), ""],
        ["Inference backend", sw["inference_backend"], ""]])
    d.table(["Model", "Device ACTUALLY used", "Threads", "Precision", "Detected-but-unused"],
            [[m, (mr.get("runtime_used") or {}).get("device", NA), f((mr.get("runtime_used") or {}).get("threads")),
              f((mr.get("runtime_used") or {}).get("precision")), "GPU present but unused" if gpu.get("devices") and (mr.get("runtime_used") or {}).get("device") == "cpu" and any(g.get("manufacturer") == "NVIDIA" for g in gpu["devices"]) else ""]
             for m, mr in s["models"].items() if mr.get("status") == "loaded"], "Hardware actually used for inference")
    caps = md["monitoring"]["capabilities"]
    d.table(["Sensor", "Supported", "Reason if not"], [[k, v["supported"], v.get("reason") or ""] for k, v in caps.items()],
            f"Resource monitoring capabilities (sampling interval {md['monitoring']['overhead']['configured_interval_s']} s; "
            f"mean actual {f(md['monitoring']['overhead']['mean_actual_interval_s'], 3)} s; sampler thread CPU fraction of one core {f(md['monitoring']['overhead']['sampling_thread_cpu_fraction_of_one_core'], 4)})")
    # ---------------- 3
    d.h(2, "3. Input audio")
    rows = []
    for k, v in s["inputs"].items():
        if not v.get("file"):
            rows.append([k, "FAILED", v.get("error", {}).get("message", "")] + [""] * 6)
            continue
        fl, tp = v["file"], v["raw_tensor"]
        rows.append([k, fl["file_name"], fl["file_format"], f"{fl['file_size_bytes']:,}", f(fl["duration_s"], 2), f"{fl['sample_rate']}", fl["channels"],
                     f(fl.get("bit_depth")) + f" ({fl['encoding']})", f(fl["peak_amplitude"], 3), f(fl.get("rms_dbfs"), 1),
                     f"{fl['clipped_sample_fraction']:.5%} / run-clipping={fl['clipping_detected']}", fl["sha256"][:16] + "...", f"{tp['shape']} {tp['dtype']} {tp['channel_layout']} {tp['memory_bytes']:,} B"])
    d.table(["Input", "File", "Format", "Size (B)", "Duration (s)", "Rate (Hz)", "Ch", "Bit depth", "Peak", "RMS (dBFS)", "Clipping", "SHA-256", "Raw tensor"], rows)
    d.p("Reference alignment: " + "; ".join(f"{k}: {json.dumps((v.get('reference_alignment') or {}).get('stems_found') or (v.get('reference_alignment') or {}).get('reason') or (v.get('reference_alignment') or {}).get('error'))}" for k, v in s["inputs"].items()))
    pre = {}
    for e in s["executions"]:
        if e.get("kind") == "measured" and e["status"] == "success":
            for st in e["stages"]:
                if st["name"] == "preprocessing":
                    pre.setdefault(e["model"], st)
    d.table(["Model", "Preprocessing sub-stages (s, measured)", "Not applicable / not separable (reason)"],
            [[m, ", ".join(f"{k}={v:.4f}" for k, v in st["sub_durations_s"].items()) or NA, "; ".join(f"{k}: {v}" for k, v in st["sub_unavailable"].items())] for m, st in pre.items()],
            "Preprocessing configuration per model (first successful run)")
    # ---------------- 4
    d.h(2, "4. Model configurations")
    rows = []
    for m, mr in s["models"].items():
        cfg = mr.get("configuration") or {}
        na = cfg.get("_unavailable", {})
        for k, v in cfg.items():
            if k.startswith("_"):
                continue
            rows.append([m, k, json.dumps(v) if isinstance(v, (dict, list)) else f(v), na.get(k, "")])
        for k, reason in na.items():
            if k not in cfg or cfg[k] is None:
                pass
    d.table(["Model", "Field", "Value", "Unavailable reason"], rows)
    d.table(["Model", "Load time (s)", "Warm-up (s)", "Checkpoint load memory overhead (MB)"],
            [[m, f((mr.get("load_time_s") or {}).get("value"), 3), f(mr.get("warmup_time_s"), 3), f((mr.get("checkpoint_loading_memory_overhead_mb") or {}).get("value"), 1)]
             for m, mr in s["models"].items()], "Initialization (measured, once per model)")
    if not comp or not comp["comparable_models"]:
        return _tail(d, s)
    M = list(comp["comparable_models"])
    st = lambda m, k, fld="mean", nd=3: f((comp["models"][m]["stats"].get(k) or {}).get(fld), nd)  # noqa: E731
    # ---------------- 5
    d.h(2, "5. Performance results")
    d.table(["Model", "Load (s)", "Preprocess (s)", "Inference (s)", "Post-process (s)", "Pipeline excl. load (s)", "Pipeline incl. load (s)", "RTF", "Throughput (x RT)", "E2E RTF excl/incl load", "Inference s per audio min"],
            [[m, st(m, "load_time_s"), st(m, "preprocess_s"), st(m, "inference_s"), st(m, "postprocess_s"), st(m, "pipeline_excl_load_s"), st(m, "pipeline_incl_load_s"),
              st(m, "rtf"), st(m, "throughput_x_realtime", nd=2), f"{st(m, 'e2e_rtf')} / {st(m, 'e2e_rtf_incl_load')}", st(m, "inference_per_audio_minute_s", nd=2)] for m in M],
            "Stage-level timing, mean over measured runs on common inputs")
    d.table(["Model", "Chunks (forward calls)", "Chunk mean (s)", "Chunk median (s)", "Chunk min (s)", "Chunk max (s)", "Non-forward overhead (s, ESTIMATED)"],
            [[m, st(m, "n_chunks", nd=1), st(m, "chunk_mean_s", nd=4), st(m, "chunk_median_s", nd=4), st(m, "chunk_min_s", nd=4), st(m, "chunk_max_s", nd=4),
              st(m, "non_forward_overhead_s", nd=4)] for m in M],
            "Chunk statistics (chunk = one forward() call; each cell is the mean over runs of that per-run statistic)")
    sub_rows = []
    for e in s["executions"]:
        if e.get("kind") == "measured" and e["status"] == "success" and e["rep"] == 1:
            t = e["timings"]
            for grp in ("preprocessing", "postprocessing"):
                for k, v in (t.get(f"{grp}_sub_s") or {}).items():
                    sub_rows.append([e["model"], e["input_id"], grp, k, f"{v:.4f}", "measured"])
                for k, why in (t.get(f"{grp}_sub_unavailable") or {}).items():
                    sub_rows.append([e["model"], e["input_id"], grp, k, NA, why])
            if t.get("non_forward_overhead_s") is not None:
                sub_rows.append([e["model"], e["input_id"], "inference", "non_forward_overhead", f"{t['non_forward_overhead_s']:.4f}", "estimated (inference - sum of forward times)"])
    d.table(["Model", "Input", "Stage", "Sub-stage", "Seconds", "Kind / reason"], sub_rows, "Sub-stage timings (repetition 1)")
    srows = []
    for m in M:
        for k in ("inference_s", "rtf", "pipeline_excl_load_s"):
            sx = comp["models"][m]["stats"].get(k)
            if sx:
                srows.append([m, k, sx["n"]] + [f(sx[x], 4) for x in ("mean", "median", "std", "min", "max", "p90", "p95")])
    d.table(["Model", "Metric", "n", "Mean", "Median", "Std", "Min", "Max", "P90", "P95"], srows,
            "Statistics (n/a for P90 when n<10, P95 when n<20, std when n<2). Pooled over common inputs.")
    for name, cap in (("01_inference_time", "Inference time comparison"), ("02_end_to_end_time", "End-to-end execution time"), ("03_rtf", "RTF comparison")):
        d.img(name, cap)
    # ---------------- 6
    d.h(2, "6. Resource utilization")
    d.table(["Model", "Sys CPU avg (%)", "Sys CPU peak (%)", "Process CPU avg (% of 1 core)", "Process CPU avg (% of all CPUs)", "CPU time (s)", "RAM initial->avg->peak (MB, RSS)", "RAM increase (MB)", "Footprint (MB)", "GPU util avg (%)", "OOM events"],
            [[m, st(m, "cpu_avg_sys_pct", nd=1), st(m, "cpu_peak_sys_pct", nd=1), st(m, "proc_cpu_avg_pct_one_core", nd=0), st(m, "proc_cpu_avg_pct_of_system", nd=1), st(m, "cpu_time_s", nd=2),
              f"{st(m, 'ram_initial_mb', nd=0)} / {st(m, 'ram_avg_mb', nd=0)} / {st(m, 'ram_peak_mb', nd=0)}", st(m, "ram_increase_mb", nd=0), st(m, "ram_footprint_mb", nd=0), st(m, "gpu_util_avg_pct", nd=1),
              sum(e.get("oom_events", 0) for e in s["executions"] if e["model"] == m)] for m in M],
            "Inference-window resource use (mean over runs). n/a = unsupported or window shorter than the sampling interval")
    d.p("System CPU % = mean over all logical CPUs from periodic samples. Process CPU % comes from the process's exact CPU-time delta over the window "
        "(can exceed 100 % of one core with multi-threading). RAM is process RSS; system-wide RAM is stored per run in resource_summary.json. "
        "GPU, temperature, power and throttling: see Section 2 for what this machine can measure; unsupported sensors are never reported as 0.")
    idx = json.loads((s["dir"] / "visualizations" / "index.json").read_text()) if (s["dir"] / "visualizations" / "index.json").exists() else {"skipped": {}}
    for name, cap in (("04_cpu_over_time", "CPU utilization over time"), ("05_ram_over_time", "RAM utilization over time"), ("06_gpu_over_time", "GPU utilization over time"), ("07_peak_memory", "Peak memory comparison")):
        if name in idx.get("produced", []):
            d.img(name, cap)
        else:
            d.p(f"Chart '{name}' not generated: {idx.get('skipped', {}).get(name, 'unavailable')}")
    # ---------------- 7
    d.h(2, "7. Separation quality")
    has_ref = all((comp["models"][m]["stats"].get("inst_si_sdr_db") or {}).get("n") for m in M)
    if has_ref:
        d.table(["Model", "Inst SDR", "Inst SI-SDR", "Inst SI-SDR impr.", "Inst SIR", "Inst SAR", "Vocal SDR", "Vocal SI-SDR", "Vocal SIR", "Vocal SAR", "Overall SDR (mean of vocals+inst)", "Overall SDR impr."],
                [[m] + [st(m, k, nd=2) for k in ("inst_sdr_db", "inst_si_sdr_db", "inst_si_sdr_improvement_db", "inst_sir_db", "inst_sar_db", "voc_sdr_db", "voc_si_sdr_db", "voc_sir_db", "voc_sar_db", "overall_sdr_db", "overall_sdr_improvement_db")] for m in M],
                "Mode A - reference-based (dB, higher is better). Implementation: see metric definitions below")
        d.p("Metric implementation: SDR = 10log10(||ref||^2/||ref-est||^2); SI-SDR uses the optimal scalar a=<est,ref>/||ref||^2; SIR/SAR use a scalar-gain least-squares projection of the estimate onto "
            "[target, other source] (BSS-Eval-style WITHOUT time-invariant distortion filters, so values differ numerically from museval/mir_eval). Channels are concatenated: one value per track. "
            "Improvement = metric(estimate) - metric(mixture as estimate). Overall = mean over vocals and instrumental. Audio is verified aligned (rate, length) before evaluation; the exported WAV files are what is scored.")
    else:
        d.p("Mode A (reference-based SDR/SI-SDR/SIR/SAR) is NOT available: no ground-truth stems were supplied for the common inputs.")
    d.table(["Model", "Vocal-leakage proxy (spectral corr., lower=better)", "Instrumental<->mixture corr.", "Vocal stem level vs mixture", "Vocal-band (200-4k) retention (dB)", "High-band (8-20k) retention (dB)", "Noise floor (dBFS)", "Loudness variation std (dB)", "Mixture reconstruction err (dB)"],
            [[m] + [st(m, k, nd=3) for k in ("rf_vocal_leakage_proxy_spectral_corr", "rf_instrumental_mixture_correlation", "rf_vocal_stem_level_vs_mixture", "rf_vocal_band_retention_db", "rf_high_band_retention_db", "rf_noise_floor_dbfs", "rf_loudness_variation_db_std", "rf_reconstruction_error_db")] for m in M],
            "Mode B - reference-free PROXIES. These are NOT equivalent to SDR/SI-SDR and must not be ranked against them.")
    he = (s.get("quality") or {}).get("human_evaluation")
    if he:
        crit = list(next(iter(he.values())).keys())
        d.table(["Model"] + crit, [[m] + [f((he.get(m, {}).get(c_) or {}).get("mean"), 2) + f" (n={(he.get(m, {}).get(c_) or {}).get('n_ratings', 0)})" for c_ in crit] for m in M], "Human evaluation (1-5)")
    else:
        d.p("Subjective listening: no human ratings loaded. A rubric and a ratings template (listening files listed) are in metrics/human_eval_template.json; pass it back via --human-eval.")
    d.p("Instrumental focus: vocal leakage suppression = inst SIR / vocal-band proxy; instrumental detail = inst SDR/SI-SDR + high-band retention; artifacts = inst SAR; overall listening quality requires human rating.")
    for name, cap in (("08_sdr_si_sdr", "SDR / SI-SDR comparison"), ("09_quality_vs_time", "Quality vs inference time"), ("10_quality_vs_memory", "Quality vs memory consumption")):
        if name in idx.get("produced", []):
            d.img(name, cap)
        else:
            d.p(f"Chart '{name}' not generated: {idx.get('skipped', {}).get(name, 'unavailable')}")
    return _tail(d, s, comp, M, st)


def _tail(d, s, comp=None, M=None, st=None):
    # ---------------- 8
    d.h(2, "8. Output validation")
    vrows, errs, warns = [], {}, {}
    for e in s["executions"]:
        if e.get("kind") not in ("measured", "warmup") or not e.get("validation"):
            continue
        v = e["validation"]
        vrows.append([e["model"], e["kind"], e["input_id"], e["rep"], v["stem_count"], v["valid"], len(v["errors"]), len(v["warnings"])])
        for x in v["errors"]:
            errs[(e["model"], x)] = errs.get((e["model"], x), 0) + 1
        for x in v["warnings"]:
            warns[(e["model"], x)] = warns.get((e["model"], x), 0) + 1
    d.table(["Model", "Kind", "Input", "Rep", "Stems", "Valid", "Errors", "Warnings"], vrows, "Per-execution validation (file exists/readable, WAV, rate, channels, duration, stem count, NaN/Inf, peak, clipping, checksum in validation.json)")
    d.ul([f"ERROR [{m}] x{n}: {x}" for (m, x), n in errs.items()] + [f"WARNING [{m}] x{n}: {x}" for (m, x), n in warns.items()] or ["No validation errors or warnings."])
    bad = [e for e in s["executions"] if e["status"] in ("failed", "skipped")]
    d.table(["Model", "Kind", "Input", "Rep", "Status", "Stage", "Error"],
            [[e["model"], e["kind"], e.get("input_id"), e["rep"], e["status"], (e.get("error") or {}).get("stage", ""), ((e.get("error") or {}).get("message") or "")[:160]] for e in bad] or [["-", "", "", "", "none", "", ""]],
            "Failed / skipped executions (reported separately, never silently dropped)")
    if comp and M:
        # ---------------- 9
        d.h(2, "9. Comparative analysis")
        d.p("Methodology: " + " | ".join(f"{k}: {v}" for k, v in comp["methodology"].items()))
        d.table(["Model", "Runs in comparison", "Failed", "Skipped"], [[m, comp["models"][m]["n_in_comparison"], comp["models"][m]["n_failed"], comp["models"][m]["n_skipped"]] for m in comp["models"]], f"Common inputs: {comp['common_inputs']}; not comparable (no successful run): {comp['not_comparable_models']}")
        rk = comp["rankings"]
        rr = []
        for key, name in (("fastest", "Fastest"), ("best_quality", "Best quality"), ("lowest_memory", "Lowest memory")):
            r = rk[key]
            rr.append([name, " > ".join(f"{o['model']} ({o['value']:.4g})" for o in r["ordered"]) if r.get("available") else f"unavailable: {r['reason']}"])
        t = rk["best_quality_to_speed"]
        rr.append(["Quality-to-speed trade-off", f"Pareto set {t['pareto_front']}; best dB/RTF: {t['best_by_db_per_rtf']}" if t.get("available") else f"unavailable: {t['reason']}"])
        d.table(["Ranking", "Order (best first)"], rr, "Independent rankings")
        d.table(["Model", "SI-SDR improvement (dB)", "dB per RTF unit", "dB per GB peak RAM", "dB per busy core"],
                [[m] + [f(rk["efficiency"][m][k], 3) for k in ("si_sdr_improvement_db", "db_per_rtf_unit", "db_per_gb_peak_ram", "db_per_busy_core")] for m in M],
                "Efficiency: instrumental SI-SDR improvement relative to cost (n/a when improvement <= 0 or quality unavailable)")
        # ---------------- 10
        d.h(2, "10. Conclusion")
        best, why = recommendation(comp)
        d.p(f"Recommended model: {best}. {why}" if best else why)
        env = s["environment"]
        used = {(mr.get('runtime_used') or {}).get('device') for mr in s["models"].values()}
        d.p("Hardware limitations: " + f"inference ran on {sorted(x for x in used if x)}; "
            + ("no CUDA-capable GPU was used, so GPU speed/utilization/VRAM are not measured. " if "cuda" not in used else "")
            + "Unsupported sensors (temperature, power, throttling) are listed in Section 2. Models run sequentially in one process, so RSS-based memory can include allocator residue from earlier models.")
        opt = []
        for m in M:
            nf = [e["timings"].get("non_forward_overhead_s") for e in s["executions"] if e["model"] == m and e["kind"] == "measured" and e["status"] == "success" and e.get("timings") and e["timings"].get("non_forward_overhead_s") is not None]
            inf_s = (comp["models"][m]["stats"].get("inference_s") or {}).get("mean")
            if nf and inf_s and (sum(nf) / len(nf)) / inf_s > 0.15:
                opt.append(f"{m}: {100 * sum(nf) / len(nf) / inf_s:.0f}% of inference time is outside forward() (chunking/overlap-add): a lower overlap or larger segment may help (changes output; re-benchmark quality).")
            cpu = (comp["models"][m]["stats"].get("proc_cpu_avg_pct_of_system") or {}).get("mean")
            threads = (s["models"].get(m, {}).get("runtime_used") or {}).get("threads")
            if cpu is not None and cpu < 60 and threads:
                opt.append(f"{m}: average process CPU is {cpu:.0f}% of all logical CPUs with {threads} compute threads: testing other torch_threads values may help (verify output is unchanged).")
        opt.append("Test GPU/FP16 execution where hardware allows; compare shifts/overlap settings (quality vs time); evaluate on more tracks to tighten the statistics.")
        d.ul(opt)
        d.p("Limitations: sample size and input diversity bound every conclusion; only the listed inputs were used. See metrics/*.json for raw data.")
    return d


def write_reports(s, out_dir):
    out = Path(out_dir)
    d = build_doc(s)
    (out / "report.md").write_text(d.md(), encoding="utf-8")
    (out / "report.html").write_text(d.html(f"Benchmark {s['metadata']['session_id']}", out), encoding="utf-8")
