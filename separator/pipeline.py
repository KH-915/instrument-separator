"""Vocal-removal pipeline: Original -> preprocessing -> separation model -> instrumental.

Backends wrap pretrained Demucs checkpoints (no training). Instrumental reconstruction methods:
  direct   : sum of the model's non-vocal stems (drums+bass+other)  -- model's own prediction
  residual : mixture - estimated vocals                                -- keeps anything the model missed
"""
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch

from .audio_io import load_audio

METHODS = ("direct", "residual")
_MODEL_CACHE = {}


@dataclass(frozen=True)
class Config:
    model: str = "htdemucs"
    method: str = "direct"
    shifts: int = 0
    overlap: float = 0.25
    device: str = "auto"

    def stem_key(self):
        """Fields that affect the raw model output (method only affects reconstruction)."""
        return (self.model, self.shifts, self.overlap, self.device)

    def asdict(self):
        return asdict(self)


def resolve_device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def get_model(name, device):
    key = (name, device)
    if key not in _MODEL_CACHE:
        from demucs.pretrained import get_model as _get
        m = _get(name)
        m.to(device).eval()
        _MODEL_CACHE[key] = m
    return _MODEL_CACHE[key]


def separate_stems(mix, sr, cfg: Config):
    """Run the model. mix: (2, n) float32 at any sr. Returns ({stem: (2,n) @model sr}, info)."""
    from demucs.apply import apply_model
    from .audio_io import load_audio as _l  # noqa: F401  (keeps import order explicit)
    device = resolve_device(cfg.device)
    model = get_model(cfg.model, device)
    if sr != model.samplerate:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(model.samplerate), int(sr))
        mix = resample_poly(mix, model.samplerate // g, sr // g, axis=1).astype(np.float32)
    x = torch.from_numpy(mix)
    ref = x.mean(0)
    x_n = (x - ref.mean()) / (ref.std() + 1e-8)  # preprocessing: standardize like demucs.separate
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = apply_model(model, x_n[None], shifts=cfg.shifts, overlap=cfg.overlap,
                          device=device, progress=False)[0]
    dur = time.perf_counter() - t0
    out = out * (ref.std() + 1e-8) + ref.mean()
    stems = {name: out[i].numpy() for i, name in enumerate(model.sources)}
    info = {"inference_s": dur, "audio_s": mix.shape[1] / model.samplerate,
            "sample_rate": model.samplerate, "device": device, "sources": list(model.sources),
            "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0.0}
    info["rtf"] = dur / info["audio_s"]
    return stems, info


def reconstruct(stems, mix_at_model_sr, method):
    """Build (instrumental, vocals) from raw stems."""
    voc = stems["vocals"]
    if method == "direct":
        inst = sum(v for k, v in stems.items() if k != "vocals")
    elif method == "residual":
        inst = mix_at_model_sr - voc
    else:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    return inst.astype(np.float32), voc.astype(np.float32)


def remove_vocals(mix, sr, cfg: Config = Config()):
    """Returns dict: instrumental, vocals (both (2,n) float32 at sr_out), sr, info.
    Output length equals the input length (sample-aligned)."""
    n_in, sr_in = mix.shape[1], sr
    stems, info = separate_stems(mix, sr, cfg)
    msr = info["sample_rate"]
    if sr != msr:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(msr), int(sr))
        mix_m = resample_poly(mix, msr // g, sr // g, axis=1).astype(np.float32)
    else:
        mix_m = mix
    m = min(mix_m.shape[1], stems["vocals"].shape[1])
    stems = {k: v[:, :m] for k, v in stems.items()}
    inst, voc = reconstruct(stems, mix_m[:, :m], cfg.method)
    if msr != sr_in:  # return at the user's original rate and length
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(msr), int(sr_in))
        inst = resample_poly(inst, sr_in // g, msr // g, axis=1).astype(np.float32)
        voc = resample_poly(voc, sr_in // g, msr // g, axis=1).astype(np.float32)
    inst = _fit_length(inst, n_in)
    voc = _fit_length(voc, n_in)
    return {"instrumental": inst, "vocals": voc, "sr": sr_in, "info": info, "config": cfg.asdict()}


def _fit_length(x, n):
    if x.shape[1] >= n:
        return x[:, :n]
    return np.pad(x, ((0, 0), (0, n - x.shape[1])))


def remove_vocals_file(path, cfg: Config = Config()):
    mix, sr = load_audio(path)
    return mix, remove_vocals(mix, sr, cfg)
