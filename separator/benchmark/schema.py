"""Shared data conventions for the benchmark subsystem.

Every metric record is a plain JSON-able dict. Provenance is tracked next to the values:
  _kinds        {field: "measured" | "calculated" | "estimated"}
  _units        {field: unit string}
  _unavailable  {field: reason}      -- the field value is null; it is NEVER replaced with 0

measured   = read directly from a clock / counter / file.
calculated = deterministic arithmetic on measured values (e.g. RTF).
estimated  = inferred indirectly (e.g. time = total - sum of parts) or a proxy; see the field docs.
"""
import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

SCHEMA_VERSION = "1.0"
KINDS = ("measured", "calculated", "estimated")


class Rec(dict):
    """dict with provenance bookkeeping; serialises as an ordinary dict."""

    def put(self, key, value, kind="measured", unit=None):
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            raise ValueError(f"{key}: use na() for unavailable values, never put None/NaN")
        assert kind in KINDS
        self[key] = value
        self.setdefault("_kinds", {})[key] = kind
        if unit:
            self.setdefault("_units", {})[key] = unit
        return self

    def na(self, key, reason):
        self[key] = None
        self.setdefault("_unavailable", {})[key] = reason
        return self


def to_jsonable(o):
    """Recursively convert numpy / dataclasses / NaN so json.dumps(allow_nan=False) always works."""
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return to_jsonable(dataclasses.asdict(o))
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


@dataclass
class InputSpec:
    path: str
    id: Optional[str] = None
    reference_dir: Optional[str] = None   # folder with vocals.wav + drums/bass/other.wav (MUSDB layout)
    offset_s: float = 0.0
    duration_s: Optional[float] = None    # excerpt length; None = whole file


@dataclass
class ModelSpec:
    adapter: str                          # key in adapters.ADAPTERS
    name: Optional[str] = None            # label used in reports (defaults to adapter + params)
    params: dict = field(default_factory=dict)


@dataclass
class BenchmarkConfig:
    """Versioned, serialisable benchmark configuration (saved verbatim in every session)."""
    inputs: list = field(default_factory=list)
    models: list = field(default_factory=list)
    name: str = "benchmark"
    schema_version: str = SCHEMA_VERSION
    repetitions: int = 3
    warmup_runs: int = 1
    sampling_interval_s: float = 0.25
    seed: int = 0
    output_root: str = "benchmark/sessions"
    save_outputs: bool = True
    keep_all_rep_outputs: bool = False
    checksum_checkpoints: bool = True
    torch_threads: Optional[int] = None
    duration_tolerance_frames: int = 0
    human_eval_path: Optional[str] = None

    def to_dict(self):
        return to_jsonable(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["inputs"] = [InputSpec(**i) if not isinstance(i, InputSpec) else i for i in d.get("inputs", [])]
        d["models"] = [ModelSpec(**m) if not isinstance(m, ModelSpec) else m for m in d.get("models", [])]
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})
