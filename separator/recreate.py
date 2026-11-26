"""Recreate: learn each part of a track as notes, then re-play it with clean instruments.

Instead of shipping separated audio (which always carries bleed and artifacts), each part is
transcribed to notes and re-synthesised from scratch:

    mix -> htdemucs stems (used only to decide *which notes belong to which part*)
        -> bass / other / vocals : basic-pitch (Spotify, pretrained ONNX model ~230 KB, offline, CPU)
        -> drums                 : band-limited onset detection -> kick / snare / hi-hat hits
        -> multi-track MIDI (the editable result) + built-in synth render of every part + a mix

Nothing is trained here. The synth is deliberately simple (pure numpy, no soundfont download);
load ``recreated.mid`` into a DAW for real instruments. ``other`` is Demucs' catch-all stem, so it
is rendered as neutral keys and never labelled guitar/piano.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

SR = 44100


@dataclass(frozen=True)
class Part:
    key: str            # Demucs stem it is transcribed from
    label: str
    program: int        # General MIDI program written to the .mid file
    is_drum: bool = False
    fmin: float = 30.0
    fmax: float = 4000.0
    mono: bool = False  # keep one note at a time (bass lines, melodies)
    onset: float = 0.5  # basic-pitch onset threshold
    frame: float = 0.3  # basic-pitch frame threshold
    min_ms: float = 90.0
    gain: float = 1.0
    pan: float = 0.0    # -1 left .. +1 right


PARTS = {
    "drums": Part("drums", "Drums", 0, is_drum=True, gain=0.9),
    "bass": Part("bass", "Bass", 33, fmin=28, fmax=420, mono=True, onset=0.45, frame=0.3, min_ms=70, gain=0.9),
    "other": Part("other", "Other (harmony)", 4, fmin=55, fmax=3500, onset=0.5, frame=0.3, min_ms=100, gain=0.55, pan=-0.2),
    "vocals": Part("vocals", "Lead melody (from vocals)", 81, fmin=75, fmax=1100, mono=True, onset=0.5, frame=0.35,
                   min_ms=100, gain=0.45, pan=0.2),
}
DRUM_NOTES = {"kick": 36, "snare": 38, "hat": 42}


# ---------------------------------------------------------------------------- availability
def missing_dependencies() -> list[str]:
    """Names of optional packages this feature needs that are not importable (empty = ready)."""
    out = []
    for mod, pip in (("onnxruntime", "onnxruntime"), ("librosa", "librosa"), ("pretty_midi", "pretty_midi"),
                     ("resampy", "resampy")):
        try:
            __import__(mod)
        except Exception:
            out.append(pip)
    try:
        import importlib.util
        if importlib.util.find_spec("basic_pitch") is None:
            out.append("basic-pitch (install with --no-deps)")
    except Exception:
        out.append("basic-pitch (install with --no-deps)")
    return out


_BP_MODEL = None


def _basic_pitch_model():
    """Load basic-pitch's ONNX checkpoint once (bundled in the pip package, no download)."""
    global _BP_MODEL
    if _BP_MODEL is None:
        import logging
        logging.getLogger().setLevel(logging.ERROR)  # basic_pitch warns about every backend it can't find
        from basic_pitch import FilenameSuffix, build_icassp_2022_model_path
        from basic_pitch.inference import Model
        _BP_MODEL = Model(build_icassp_2022_model_path(FilenameSuffix.onnx))
    return _BP_MODEL


# ---------------------------------------------------------------------------- transcription
def _to_mono(x: np.ndarray) -> np.ndarray:
    return x.mean(0).astype(np.float32) if x.ndim == 2 else x.astype(np.float32)


def _resample(x, sr_from, sr_to):
    if sr_from == sr_to:
        return x
    g = gcd(int(sr_from), int(sr_to))
    return resample_poly(x, sr_to // g, sr_from // g, axis=-1).astype(np.float32)


def transcribe_pitched(stem_wav: Path, part: Part) -> list[dict]:
    """basic-pitch on one stem file. Returns [{start, end, pitch, velocity}] sorted by start."""
    from basic_pitch.inference import predict
    _, _, events = predict(str(stem_wav), _basic_pitch_model(), onset_threshold=part.onset,
                           frame_threshold=part.frame, minimum_note_length=part.min_ms,
                           minimum_frequency=part.fmin, maximum_frequency=part.fmax,
                           multiple_pitch_bends=False, melodia_trick=True)
    notes = [{"start": float(s), "end": float(e), "pitch": int(p), "velocity": int(np.clip(round(a * 127), 1, 127))}
             for s, e, p, a, _ in events]
    notes.sort(key=lambda n: (n["start"], n["pitch"]))
    if part.mono:
        notes = monophonize(notes, part.min_ms / 1000)
    return notes


def monophonize(notes: list[dict], min_len: float = 0.05) -> list[dict]:
    """One note at a time. A new note cuts the previous one, unless it looks like an overtone or a
    duplicate of it (starts within 80 ms and is quieter, or sits an octave/twelfth above and is
    clearly quieter, or is much quieter); then it is dropped."""
    out: list[dict] = []
    for n in sorted(notes, key=lambda n: (n["start"], -n["velocity"])):
        if out and n["start"] < out[-1]["end"]:
            prev = out[-1]
            same_event = n["start"] - prev["start"] < 0.08
            overtone = n["pitch"] - prev["pitch"] in (12, 19, 24)
            if (same_event and n["velocity"] <= prev["velocity"]) or (overtone and n["velocity"] < 0.8 * prev["velocity"]) \
                    or n["velocity"] < 0.5 * prev["velocity"]:
                continue
            prev["end"] = n["start"]
            if prev["end"] - prev["start"] < min_len:
                out.pop()
        out.append(dict(n))
    return out


def transcribe_drums(x: np.ndarray, sr: int) -> list[dict]:
    """Kick / snare / hi-hat hits from a drum stem.

    Each band (low-pass kick, mid snare, high-pass hat) gets a 10 ms RMS envelope at 200 fps; onsets
    are peaks of its rise in dB, picked against an adaptive threshold. Quiet bands are gated, and a
    snare-band rise that coincides with a kick only counts if the snare band is genuinely loud there
    (kick beaters leak into the mid band).
    """
    from scipy.signal import butter, sosfilt
    pad = int(0.05 * sr)                                           # so a hit at t=0 still has a rise
    y = np.r_[np.zeros(pad), _to_mono(x).astype(np.float64)]
    hop = sr // 200
    fps = sr / hop
    specs = {"kick": butter(4, 120, "lowpass", fs=sr, output="sos"),
             "snare": butter(4, [300, 3000], "bandpass", fs=sr, output="sos"),
             "hat": butter(4, 6000, "highpass", fs=sr, output="sos")}
    found = {}
    for name, sos in specs.items():
        b = sosfilt(sos, y)  # causal: zero-phase filtering would smear energy before the attack
        n = len(b) // hop
        rms = np.sqrt(np.convolve(b[: n * hop] ** 2, np.ones(2 * hop) / (2 * hop), "same")[::hop] + 1e-12)
        level = rms / (np.percentile(rms, 99.5) + 1e-12)          # 1.0 = this band's loud hits
        db = 20 * np.log10(rms + 1e-9)
        rise = np.maximum(0, db - np.r_[np.full(3, db[0]), db[:-3]])  # dB gained over 15 ms
        rise[:3] = 0
        rise = rise / (np.percentile(rise, 99.5) + 1e-9)
        peaks = _peak_pick(rise, fps, delta=0.25 if name != "hat" else 0.12, wait_s=0.06 if name != "hat" else 0.05)
        hits = []
        for p in peaks:
            lv = level[min(p + 4, len(level) - 1)]                 # level ~20 ms after the attack
            if lv < (0.04 if name == "hat" else 0.12):             # gate: bleed / room (hats sit low)
                continue
            hits.append((p / fps - pad / sr, lv))
        found[name] = hits
    kicks = np.array([t for t, _ in found["kick"]])
    out = []
    for name, hits in found.items():
        for t, lv in hits:
            if name == "snare" and len(kicks) and np.abs(kicks - t).min() < 0.03 and lv < 0.45:
                continue
            v = int(np.clip(40 + 87 * min(lv, 1.0), 1, 127))
            out.append({"start": float(max(0.0, t - 0.005)), "end": float(t + 0.1), "pitch": DRUM_NOTES[name], "velocity": v})
    out.sort(key=lambda n: (n["start"], n["pitch"]))
    return out


def _peak_pick(env, fps, delta, wait_s):
    """Local maxima (within ±wait_s) that exceed the local mean (±100 ms) by delta, at least wait_s apart."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    w = max(1, int(wait_s * fps))
    is_max = env == maximum_filter1d(env, 2 * w + 1)
    mean = uniform_filter1d(env, int(0.2 * fps) + 1)
    cand = np.flatnonzero(is_max & (env > mean + delta))
    out, last = [], -1e9
    for c in cand:
        if c - last >= wait_s * fps:
            out.append(int(c))
            last = c
    return out


def estimate_tempo(mix: np.ndarray, sr: int) -> float:
    """Global tempo for the MIDI file's grid (notes keep their absolute times either way)."""
    try:
        import librosa
        y = _resample(_to_mono(mix), sr, 22050)
        t = librosa.beat.beat_track(y=y, sr=22050)[0]
        t = float(np.atleast_1d(t)[0])
        return t if 40 <= t <= 240 else 120.0
    except Exception:
        return 120.0


def notes_to_midi(parts: dict[str, list[dict]], tempo: float = 120.0):
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    for key, notes in parts.items():
        p = PARTS[key]
        inst = pretty_midi.Instrument(program=p.program, is_drum=p.is_drum, name=p.label)
        for n in notes:
            if n["end"] > n["start"]:
                inst.notes.append(pretty_midi.Note(velocity=n["velocity"], pitch=n["pitch"], start=n["start"], end=n["end"]))
        pm.instruments.append(inst)
    return pm


# ---------------------------------------------------------------------------- synth
def _hz(pitch):
    return 440.0 * 2 ** ((pitch - 69) / 12)


def _adsr(n, sr, a, d, s, r_len, hold_n):
    """Envelope of total length n: attack a s, exp decay (tau d s) toward sustain s, release r_len s after hold_n samples."""
    t = np.arange(n) / sr
    env = s + (1 - s) * np.exp(-np.maximum(t - a, 0) / max(d, 1e-3))
    na = max(1, int(a * sr))
    env[:na] *= np.linspace(0, 1, na, endpoint=False)
    if hold_n < n:
        rel = np.exp(-np.arange(n - hold_n) / (max(r_len, 1e-3) * sr / 5))
        env[hold_n:] = env[hold_n - 1 if hold_n else 0] * rel
    return env


def _voice(kind, pitch, vel, dur, sr, rng):
    f = _hz(pitch)
    amp = (vel / 127) ** 1.3
    if kind == "bass":
        dur = min(dur, 3.0)
        rel = 0.06
        n = int((dur + rel) * sr)
        t = np.arange(n) / sr
        w = 2 * np.pi * f * t
        y = np.sin(w) + 0.35 * np.sin(2 * w) * np.exp(-t * 6) + 0.15 * np.sin(3 * w) * np.exp(-t * 10)
        return amp * y * _adsr(n, sr, 0.004, 0.5, 0.55, rel, int(dur * sr))
    if kind == "other":
        dur = min(dur, 4.0)
        rel = 0.25
        n = int((dur + rel) * sr)
        t = np.arange(n) / sr
        y = np.zeros(n)
        for k in range(1, 7):
            if k * f > sr / 2.2:
                break
            y += (1 / k ** 1.6) * np.exp(-t * (0.9 + 1.1 * k)) * np.sin(2 * np.pi * f * k * t + rng.random())
        y += 0.15 * np.sin(2 * np.pi * f * 1.003 * t)  # gentle chorus
        return amp * y * _adsr(n, sr, 0.003, 1.2, 0.35, rel, int(dur * sr))
    if kind == "vocals":
        dur = min(dur, 4.0)
        rel = 0.12
        n = int((dur + rel) * sr)
        t = np.arange(n) / sr
        vib = 1 + 0.004 * np.sin(2 * np.pi * 5.2 * t) * np.clip((t - 0.25) * 3, 0, 1)
        ph = 2 * np.pi * np.cumsum(f * vib) / sr
        y = np.zeros(n)
        for k in range(1, 13):
            if k * f > sr / 2.2:
                break
            y += np.sin(k * ph) / k * (0.6 if k % 2 == 0 else 1.0)
        return 0.6 * amp * y * _adsr(n, sr, 0.02, 0.4, 0.8, rel, int(dur * sr))
    if kind == "drums":
        if pitch == DRUM_NOTES["kick"]:
            n = int(0.45 * sr)
            t = np.arange(n) / sr
            fr = 45 + 110 * np.exp(-t / 0.035)
            y = np.sin(2 * np.pi * np.cumsum(fr) / sr) * np.exp(-t / 0.16)
            y[:int(0.003 * sr)] += rng.standard_normal(int(0.003 * sr)) * 0.3
            return 1.2 * amp * y
        if pitch == DRUM_NOTES["snare"]:
            n = int(0.3 * sr)
            t = np.arange(n) / sr
            noise = np.diff(rng.standard_normal(n + 1))
            y = 0.55 * noise * np.exp(-t / 0.07) + 0.6 * np.sin(2 * np.pi * 185 * t) * np.exp(-t / 0.04)
            return 0.8 * amp * y
        n = int(0.12 * sr)  # closed hat
        t = np.arange(n) / sr
        noise = np.diff(rng.standard_normal(n + 2), n=2)
        return 0.18 * amp * noise * np.exp(-t / 0.025)
    raise ValueError(kind)


def render_part(key: str, notes: list[dict], n_samples: int, sr: int = SR, seed: int = 0) -> np.ndarray:
    """Mono render of one part, exactly n_samples long."""
    rng = np.random.default_rng(seed)
    out = np.zeros(n_samples + 5 * sr, np.float64)
    for nt in notes:
        i = int(nt["start"] * sr)
        if i >= n_samples:
            continue
        v = _voice(key, nt["pitch"], nt["velocity"], max(nt["end"] - nt["start"], 0.03), sr, rng)
        out[i:i + len(v)] += v[:len(out) - i]
    return out[:n_samples].astype(np.float32)


def mix_parts(renders: dict[str, np.ndarray]) -> np.ndarray:
    """Stereo mix with per-part gain/pan; peak-normalised to -1 dBFS."""
    n = max(len(v) for v in renders.values())
    m = np.zeros((2, n), np.float32)
    for k, v in renders.items():
        p = PARTS[k]
        th = (p.pan + 1) * np.pi / 4
        m[0, :len(v)] += p.gain * np.cos(th) * v * np.sqrt(2)
        m[1, :len(v)] += p.gain * np.sin(th) * v * np.sqrt(2)
    peak = float(np.abs(m).max())
    return m * (0.89 / peak) if peak > 0 else m


def normalise(x: np.ndarray, peak=0.89) -> np.ndarray:
    p = float(np.abs(x).max())
    return x * (peak / p) if p > 0 else x


# ---------------------------------------------------------------------------- end to end
def recreate(mix: np.ndarray, sr: int, out_dir: Path, parts=tuple(PARTS), model: str = "htdemucs",
             stems: dict[str, np.ndarray] | None = None, progress=lambda msg: None) -> dict:
    """Full pipeline. mix: (2, n) float32. Writes into out_dir:
       guide/<part>.wav (Demucs stems used for transcription), <part>.wav (re-synthesised),
       mix.wav, recreated.mid, notes.json. Returns metadata.
    ``stems`` (at ``sr``) skips separation -- used by tests and when you already have stems.
    """
    from .audio_io import save_wav
    unknown = set(parts) - set(PARTS)
    if unknown:
        raise ValueError(f"unknown parts {sorted(unknown)}; choose from {list(PARTS)}")
    out_dir = Path(out_dir)
    (out_dir / "guide").mkdir(parents=True, exist_ok=True)
    timings = {}
    n = mix.shape[1]
    t0 = time.perf_counter()
    if stems is None:
        progress("Separating parts (htdemucs)…")
        from .pipeline import Config, separate_stems
        raw, info = separate_stems(mix, sr, Config(model=model))
        stems = {k: _resample(v, info["sample_rate"], sr) for k, v in raw.items()}
    timings["separate_s"] = time.perf_counter() - t0

    notes: dict[str, list[dict]] = {}
    for key in parts:
        t1 = time.perf_counter()
        progress(f"Transcribing {PARTS[key].label.lower()}…")
        stem = stems[key]
        guide = out_dir / "guide" / f"{key}.wav"
        save_wav(guide, stem if stem.ndim == 2 else stem[None], sr)
        notes[key] = transcribe_drums(stem, sr) if PARTS[key].is_drum else transcribe_pitched(guide, PARTS[key])
        timings[f"transcribe_{key}_s"] = time.perf_counter() - t1

    progress("Rendering instruments…")
    t1 = time.perf_counter()
    out_sr = SR
    n_out = int(round(n * out_sr / sr))
    renders = {k: render_part(k, notes[k], n_out, out_sr, seed=i) for i, k in enumerate(parts)}
    for k, v in renders.items():
        save_wav(out_dir / f"{k}.wav", np.stack([normalise(v)] * 2), out_sr)
    save_wav(out_dir / "mix.wav", mix_parts(renders), out_sr)
    tempo = estimate_tempo(mix, sr)
    notes_to_midi(notes, tempo).write(str(out_dir / "recreated.mid"))
    timings["render_s"] = time.perf_counter() - t1

    import json
    (out_dir / "notes.json").write_text(json.dumps({
        "duration_s": n / sr, "tempo": tempo,
        "parts": {k: {"label": PARTS[k].label, "program": PARTS[k].program, "is_drum": PARTS[k].is_drum,
                      "notes": [[round(x["start"], 4), round(x["end"], 4), x["pitch"], x["velocity"]] for x in notes[k]]}
                  for k in parts}}))
    return {"parts": list(parts), "note_counts": {k: len(v) for k, v in notes.items()}, "tempo": tempo,
            "duration_s": n / sr, "timings": timings, "model": model, "sample_rate": out_sr}
