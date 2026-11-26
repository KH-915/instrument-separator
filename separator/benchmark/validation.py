"""Output validation: every generated file is checked and failures are recorded with descriptive messages.

severity: error   -> the execution's output is unusable (counts as a validation failure)
          warning -> usable but noteworthy (e.g. clipping, near-silence)
"""
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio_info import clipping_stats, sha256_file
from .schema import Rec

CLIP_WARN_FRACTION = 1e-3
SILENCE_DBFS = -80.0


def validate_outputs(files, expect, pre_encode_peaks=None):
    """files: {stem: path}. expect: {sample_rate, channels, frames, stems:[...], tolerance_frames}.
    Returns Rec with per-file results, flat error/warning lists and an overall `valid` flag."""
    res = Rec()
    errors, warnings, per = [], [], {}
    expected_stems = list(expect.get("stems") or [])
    missing_stems = [s for s in expected_stems if s not in files]
    if missing_stems:
        errors.append(f"expected stems missing from output: {missing_stems}")
    extra = [s for s in files if expected_stems and s not in expected_stems]
    if extra:
        warnings.append(f"unexpected extra stems: {extra}")
    for stem, path in files.items():
        p = Path(path)
        f = Rec()
        e = []
        if not p.exists():
            e.append(f"{stem}: output file does not exist ({p})")
            f["errors"] = e
            errors += e
            per[stem] = f
            continue
        f.put("file_size_bytes", p.stat().st_size, unit="bytes")
        try:
            info = sf.info(str(p))
            x, sr = sf.read(str(p), dtype="float32", always_2d=True)
        except Exception as ex:
            e.append(f"{stem}: file is not readable as audio: {ex}")
            f["errors"] = e
            errors += e
            per[stem] = f
            continue
        x = x.T
        if info.format != "WAV":
            e.append(f"{stem}: format is {info.format}, expected WAV")
        if sr != expect["sample_rate"]:
            e.append(f"{stem}: sample rate {sr} != expected {expect['sample_rate']}")
        if info.channels != expect["channels"]:
            e.append(f"{stem}: {info.channels} channels != expected {expect['channels']}")
        tol = expect.get("tolerance_frames", 0)
        if abs(info.frames - expect["frames"]) > tol:
            e.append(f"{stem}: duration {info.frames} frames ({info.frames / sr:.3f}s) != expected {expect['frames']} "
                     f"frames ({expect['frames'] / expect['sample_rate']:.3f}s)")
        if np.isnan(x).any():
            e.append(f"{stem}: contains NaN values")
        if np.isinf(x).any():
            e.append(f"{stem}: contains Inf values")
        if p.stat().st_size <= 44:
            e.append(f"{stem}: file is empty (header only)")
        peak = float(np.nanmax(np.abs(x))) if x.size and np.isfinite(x).any() else None
        frac, runs = clipping_stats(np.nan_to_num(x))
        rms = float(np.sqrt(np.mean(np.nan_to_num(x).astype(np.float64) ** 2)))
        f.put("format", info.format)
        f.put("sample_rate", int(sr))
        f.put("channels", int(info.channels))
        f.put("duration_s", info.frames / sr, unit="s")
        f.put("frames", int(info.frames))
        (f.put("peak_amplitude", peak) if peak is not None else f.na("peak_amplitude", "no finite samples"))
        f.put("clipped_sample_fraction", frac)
        f.put("rms_dbfs", 20 * np.log10(rms + 1e-12), unit="dBFS")
        f.put("sha256", sha256_file(p))
        w = []
        if frac > CLIP_WARN_FRACTION:
            w.append(f"{stem}: {frac:.4%} of samples are at full scale (clipping)")
        pre = (pre_encode_peaks or {}).get(stem)
        if pre is not None and pre > 1.0:
            w.append(f"{stem}: float output peaked at {pre:.3f} (> 1.0) and was hard-clipped by the WAV export")
            f["pre_encode_peak"] = pre
        if 20 * np.log10(rms + 1e-12) < SILENCE_DBFS and not e:
            w.append(f"{stem}: output is near-silent (RMS < {SILENCE_DBFS} dBFS)")
        f["errors"], f["warnings"] = e, w
        errors += e
        warnings += w
        per[stem] = f
    res["files"] = per
    res.put("stem_count", len(files), kind="measured")
    res["errors"], res["warnings"] = errors, warnings
    res.put("valid", not errors, kind="calculated")
    return res
