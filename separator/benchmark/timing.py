"""Monotonic stage timing.

Timing boundaries (identical for every model):
  * clocks: time.perf_counter_ns() (monotonic, high resolution)
  * each stage is bracketed by synchronize() calls so asynchronous backends (CUDA) are fully drained
  * a stage's duration covers the adapter call only; resource sampling, validation and quality
    evaluation are separate stages and are NOT part of "pipeline time"
"""
import time
import traceback
from contextlib import contextmanager


class SubTimer:
    """Passed to adapter hooks so they can report sub-stage timings and mark inapplicable ones."""

    def __init__(self, sync=None):
        self._sync = sync or (lambda: None)
        self.durations = {}      # name -> seconds (accumulated)
        self.unavailable = {}    # name -> reason
        self.info = {}           # free-form per-stage facts (tensor shapes, chunk counts, ...)
        self.chunk_times = []    # seconds per model forward call (inference only)

    @contextmanager
    def time(self, name):
        self._sync()
        t0 = time.perf_counter_ns()
        try:
            yield
        finally:
            self._sync()
            self.durations[name] = self.durations.get(name, 0.0) + (time.perf_counter_ns() - t0) / 1e9

    def na(self, name, reason):
        self.unavailable[name] = reason


def run_stage(name, fn, sync=None, t_ref_ns=None, on_start=None):
    """Run fn(SubTimer) and return (ok, result, stage_record). Exceptions are captured, not raised."""
    sub = SubTimer(sync)
    if on_start:
        on_start(name)
    if sync:
        sync()
    t0 = time.perf_counter_ns()
    rec = {"name": name, "status": "success", "error": None}
    result = None
    try:
        result = fn(sub)
    except BaseException as e:  # noqa: BLE001 - a failed stage must not kill the session (KeyboardInterrupt re-raised below)
        if isinstance(e, KeyboardInterrupt):
            raise
        rec["status"] = "failed"
        rec["error"] = {"type": type(e).__name__, "message": str(e),
                        "traceback": traceback.format_exc(limit=6),
                        "oom": isinstance(e, MemoryError) or "out of memory" in str(e).lower()}
    try:
        if sync:
            sync()
    except Exception:
        pass
    t1 = time.perf_counter_ns()
    rec.update(duration_s=(t1 - t0) / 1e9, start_ns=t0, end_ns=t1,
               sub_durations_s=dict(sub.durations), sub_unavailable=dict(sub.unavailable), info=dict(sub.info),
               n_chunks=len(sub.chunk_times))
    rec["_chunk_times"] = list(sub.chunk_times)
    if t_ref_ns is not None:
        rec["start_offset_s"] = (t0 - t_ref_ns) / 1e9
    return rec["status"] == "success", result, rec
