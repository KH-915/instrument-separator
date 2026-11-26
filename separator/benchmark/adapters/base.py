"""Common model-adapter interface.

The runner only talks to this interface, so benchmarking logic never depends on a model architecture.
Adapters must NOT change inference behaviour to look better in a benchmark; they only expose stage
boundaries and report sub-timings through the SubTimer they are handed.

Lifecycle (each call is timed by the runner with the same boundaries for every model):
    is_available() -> load() -> warmup() -> [preprocess() -> infer() -> postprocess()] x N -> unload()
"""
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class RawAudio:
    """Audio exactly as read from disk: (channels, samples) float32 at the file's own rate."""
    data: np.ndarray
    sr: int


@dataclass
class Outputs:
    """Separated stems at the *input* sample rate and length. Keys are stem names; adapters should
    provide at least 'instrumental' and 'vocals'. Never label a stem the model does not really produce."""
    stems: dict


class ModelAdapter:
    adapter_id = "base"

    def __init__(self, **params):
        self.params = params

    # -- identity --------------------------------------------------------------------------
    @property
    def label(self):
        """Default report label; ModelSpec.name overrides it."""
        return self.adapter_id

    def is_available(self):
        """Return (ok, reason). Unavailable adapters are recorded as *skipped*, not failed."""
        return True, None

    def describe(self):
        """Return (config, unavailable) -- see docs/BENCHMARK.md for the field list.
        Do not assume every field applies: put non-applicable fields in `unavailable` with a reason."""
        raise NotImplementedError

    def runtime_info(self):
        """What is *actually used*: {'device': ..., 'threads': ..., 'precision': ...}."""
        return {"device": "cpu", "threads": None, "precision": None}

    # -- lifecycle --------------------------------------------------------------------------
    def load(self, sub):
        """Load weights. Use `with sub.time('model_loading')` / `sub.time('model_initialization')`."""
        raise NotImplementedError

    def warmup(self, sub):
        sub.na("model_warmup", "adapter defines no warm-up")

    def preprocess(self, raw: RawAudio, sub) -> Any:
        raise NotImplementedError

    def infer(self, prepared, sub) -> Any:
        """Append per-forward-call seconds to sub.chunk_times when the model processes chunks."""
        raise NotImplementedError

    def postprocess(self, raw_out, prepared, raw: RawAudio, sub) -> Outputs:
        raise NotImplementedError

    def synchronize(self):
        """Block until asynchronous backends finish (CUDA). Called around every timed stage."""

    def unload(self):
        pass
