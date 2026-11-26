"""CLI.

  python -m separator.benchmark run --config benchmark/configs/example.json
  python -m separator.benchmark run --musdb-track data/musdb18hq/test/<track> --seconds 30 \
        --model demucs:model=htdemucs,method=residual --model center_cancel --reps 3 --warmup 1
  python -m separator.benchmark run --audio song.wav --model demucs:model=htdemucs     # reference-free
  python -m separator.benchmark report benchmark/sessions/<id>                          # regenerate report from saved data
  python -m separator.benchmark compare benchmark/sessions/<id1> benchmark/sessions/<id2>
"""
import argparse
import json
import sys
from pathlib import Path

from .schema import BenchmarkConfig, InputSpec, ModelSpec


def _parse_model(s):
    name, _, rest = s.partition(":")
    params = {}
    for kv in filter(None, rest.split(",")):
        k, _, v = kv.partition("=")
        params[k] = int(v) if v.lstrip("-").isdigit() else (float(v) if v.replace(".", "", 1).isdigit() else v)
    return ModelSpec(adapter=name, params=params)


def main(argv=None):
    p = argparse.ArgumentParser(prog="separator.benchmark")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config")
    r.add_argument("--audio", nargs="*", default=[])
    r.add_argument("--musdb-track", nargs="*", default=[], help="MUSDB-layout folder(s): mixture.wav + vocals/drums/bass/other.wav")
    r.add_argument("--seconds", type=float)
    r.add_argument("--offset", type=float, default=0.0)
    r.add_argument("--model", action="append", default=[], help="adapter[:k=v,...], e.g. demucs:model=htdemucs,method=residual")
    r.add_argument("--reps", type=int)
    r.add_argument("--warmup", type=int)
    r.add_argument("--interval", type=float)
    r.add_argument("--out", default=None)
    r.add_argument("--human-eval")
    r.add_argument("--keep-all-outputs", action="store_true")
    rp = sub.add_parser("report")
    rp.add_argument("session")
    c = sub.add_parser("compare")
    c.add_argument("sessions", nargs="+")
    a = p.parse_args(argv)

    if a.cmd == "run":
        cfg = BenchmarkConfig.from_dict(json.loads(Path(a.config).read_text())) if a.config else BenchmarkConfig()
        for f in a.audio:
            cfg.inputs.append(InputSpec(path=f, offset_s=a.offset, duration_s=a.seconds))
        for d in a.musdb_track:
            cfg.inputs.append(InputSpec(path=str(Path(d) / "mixture.wav"), reference_dir=d, offset_s=a.offset, duration_s=a.seconds))
        cfg.models += [_parse_model(m) for m in a.model]
        for k, v in (("repetitions", a.reps), ("warmup_runs", a.warmup), ("sampling_interval_s", a.interval),
                     ("output_root", a.out), ("human_eval_path", a.human_eval)):
            if v is not None:
                setattr(cfg, k, v)
        cfg.keep_all_rep_outputs = cfg.keep_all_rep_outputs or a.keep_all_outputs
        if not cfg.inputs or not cfg.models:
            p.error("need at least one input (--audio/--musdb-track/config) and one --model")
        from .runner import BenchmarkRunner
        d = BenchmarkRunner(cfg).run()
        print(f"session written to {d}\n  report: {d / 'report.html'}")
    elif a.cmd == "report":
        from .charts import make_charts
        from .report import write_reports
        from .session import load_session, recompute_comparison
        s = load_session(a.session)
        s["comparison"] = recompute_comparison(s)
        make_charts(s, Path(a.session) / "visualizations")
        write_reports(s, a.session)
        print("report regenerated")
    else:
        from .session import compare_sessions
        res = compare_sessions(a.sessions)
        for w in res["warnings"]:
            print("WARNING:", w)
        for row in res["rows"]:
            print(row)


if __name__ == "__main__":
    sys.exit(main())
