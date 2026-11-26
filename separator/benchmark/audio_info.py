"""Input audio inspection and tensor properties."""
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf

from .schema import Rec

_BITS = {"PCM_S8": 8, "PCM_U8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32, "FLOAT": 32, "DOUBLE": 64}


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def clipping_stats(x, thr=0.999, min_run=3):
    """Clipped fraction (|x| >= thr) and whether any run of >= min_run consecutive clipped samples exists."""
    m = (np.abs(x) >= thr)
    frac = float(m.mean()) if m.size else 0.0
    runs = False
    if m.any():
        mm = m.any(axis=0) if m.ndim == 2 else m
        k = np.convolve(mm.astype(np.int8), np.ones(min_run, dtype=np.int8), mode="valid")
        runs = bool((k >= min_run).any())
    return frac, runs


def tensor_properties(x, sr):
    """Properties of an in-memory (channels, samples) array."""
    layout = {1: "mono", 2: "stereo"}.get(x.shape[0], f"{x.shape[0]}-channel")
    return Rec(shape=list(x.shape), dtype=str(x.dtype), sample_rate=int(sr), channel_layout=layout,
               memory_bytes=int(x.nbytes), memory_layout="channels-first (channels, samples)")


def inspect_file(path):
    path = Path(path)
    info = sf.info(str(path))
    x, _ = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.T
    rec = Rec()
    rec.put("file_name", path.name)
    rec.put("path", str(path))
    rec.put("file_format", info.format)
    rec.put("file_size_bytes", path.stat().st_size, unit="bytes")
    rec.put("duration_s", info.frames / info.samplerate, unit="s")
    rec.put("frames", int(info.frames))
    rec.put("sample_rate", int(info.samplerate), unit="Hz")
    rec.put("channels", int(info.channels))
    rec.put("encoding", info.subtype)
    if info.subtype in _BITS:
        rec.put("bit_depth", _BITS[info.subtype])
    else:
        rec.na("bit_depth", f"encoding {info.subtype!r} is lossy/compressed; bit depth is not defined")
    rec.put("peak_amplitude", float(np.abs(x).max()), kind="measured")
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    if rms > 0:
        rec.put("rms_dbfs", 20 * np.log10(rms), unit="dBFS")
    else:
        rec.na("rms_dbfs", "signal is digital silence (RMS = 0)")
    frac, runs = clipping_stats(x)
    rec.put("clipped_sample_fraction", frac)
    rec.put("clipping_detected", runs, kind="calculated")
    rec.put("sha256", sha256_file(path))
    return rec, x
