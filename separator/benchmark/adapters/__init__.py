"""Adapter registry. Add a model by subclassing ModelAdapter and calling register_adapter()."""
from .base import ModelAdapter, Outputs, RawAudio
from .center_cancel import CenterCancelAdapter
from .demucs_adapter import DemucsAdapter

ADAPTERS = {"demucs": DemucsAdapter, "center_cancel": CenterCancelAdapter}


def register_adapter(adapter_id, cls):
    ADAPTERS[adapter_id] = cls


def build_adapter(spec, **extra):
    if spec.adapter not in ADAPTERS:
        raise KeyError(f"unknown adapter {spec.adapter!r}; registered: {sorted(ADAPTERS)}")
    return ADAPTERS[spec.adapter](**{**spec.params, **extra})


__all__ = ["ModelAdapter", "Outputs", "RawAudio", "ADAPTERS", "register_adapter", "build_adapter"]
