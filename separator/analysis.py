"""Offline musical key + tempo estimate for an uploaded song (librosa, no network).

Key: CQT chroma averaged over the song, correlated with the 24 rotated Krumhansl-Kessler
major/minor profiles. Tempo: librosa's beat tracker on the onset-strength envelope.
Both are estimates: relative major/minor and half/double tempo are the usual confusions,
so the runner-up key and the tempo octave alternatives are returned too.
"""
import numpy as np
import soundfile as sf

PITCHES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
# Krumhansl & Kessler (1982) probe-tone profiles, tonic first.
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
SR = 22050
MAX_SECONDS = 600  # analyse at most the first 10 minutes


def key_name(tonic: int, mode: str) -> str:
    return f"{PITCHES[tonic % 12]} {mode}"


def estimate_key(chroma_mean: np.ndarray) -> dict:
    """chroma_mean: 12 pitch-class energies starting at C. Returns best key + runner-up."""
    c = np.asarray(chroma_mean, dtype=float)
    scores = []
    for mode, prof in (("major", MAJOR), ("minor", MINOR)):
        for t in range(12):
            r = np.corrcoef(c, np.roll(prof, t))[0, 1]
            scores.append((0.0 if np.isnan(r) else float(r), t, mode))
    scores.sort(reverse=True)
    (r1, t1, m1), (r2, t2, m2) = scores[0], scores[1]
    return {"key": key_name(t1, m1), "tonic": t1, "mode": m1, "key_corr": round(r1, 3),
            "key_confidence": round(r1 - r2, 3), "alt_key": key_name(t2, m2)}


def analyze(y: np.ndarray, sr: int) -> dict:
    """y: mono float array at sample rate sr."""
    import librosa  # imported lazily: ~1 s import, only needed here

    y = np.asarray(y, dtype=np.float32)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    y = y[: SR * MAX_SECONDS]
    if y.size < SR * 3 or float(np.abs(y).max()) < 1e-4:
        raise ValueError("audio too short or silent to analyse")
    hop = 512
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=hop)
    out = estimate_key(chroma.mean(axis=1))
    onset = librosa.onset.onset_strength(y=y, sr=SR, hop_length=hop)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset, sr=SR, hop_length=hop)
    bpm = float(np.atleast_1d(tempo)[0])
    out.update(bpm=round(bpm, 1), bpm_half=round(bpm / 2, 1), bpm_double=round(bpm * 2, 1),
               beats=int(len(beats)), analysed_s=round(y.size / SR, 1))
    return out


def analyze_file(path) -> dict:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return analyze(data.mean(axis=1), sr)
