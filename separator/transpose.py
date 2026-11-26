"""Offline pitch shifting (transpose) that keeps tempo and length.

Phase-vocoder time stretch with identity phase locking (Laroche & Dolson 1999), followed by
polyphase resampling back to the original length. numpy/scipy only: no extra dependency, no network.
Stereo channels share one set of spectral peaks so the stereo image stays coherent.

Known limits: like any phase vocoder, sharp transients (drum hits) are slightly softened and
large shifts (beyond about +-7 semitones) sound increasingly "phasey".
"""
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

MAX_SEMITONES = 12


def _fft_size(sr):
    """About 93 ms window (4096 at 44.1 kHz): enough frequency resolution for bass."""
    return 1 << int(round(np.log2(sr * 4096 / 44100)))


def time_stretch(x, rate_out, n_fft, hop):
    """Stretch (channels, samples) to about samples * rate_out without changing pitch."""
    C, n = x.shape
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    pad = n_fft // 2
    xp = np.pad(x, ((0, 0), (pad, pad + n_fft)))
    n_frames = 1 + (xp.shape[1] - n_fft) // hop
    bins = n_fft // 2 + 1
    omega = 2 * np.pi * hop * np.arange(bins) / n_fft  # expected phase advance per hop

    cache = {}

    def frame(i):
        if i not in cache:
            if len(cache) > 4:
                cache.clear()
            cache[i] = np.fft.rfft(xp[:, i * hop:i * hop + n_fft] * win, axis=1)
        return cache[i]

    steps = np.arange(0, n_frames - 1, 1.0 / rate_out)
    out = np.zeros((C, len(steps) * hop + n_fft), np.float64)
    norm = np.zeros(len(steps) * hop + n_fft, np.float64)
    w2 = win.astype(np.float64) ** 2
    phase = np.angle(frame(0))
    idx = np.arange(bins)
    for j, t in enumerate(steps):
        i = int(t)
        a, b = frame(i), frame(i + 1)
        frac = t - i
        mag = (1 - frac) * np.abs(a) + frac * np.abs(b)
        pa = np.angle(a)
        if j:
            # instantaneous frequency of every bin, then lock non-peak bins to their nearest peak
            dphi = np.angle(b) - pa - omega
            dphi -= 2 * np.pi * np.round(dphi / (2 * np.pi))
            phase = phase + omega + dphi
            m = mag.sum(0)
            pk = np.flatnonzero((m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:])) + 1
            if len(pk):
                edges = (pk[:-1] + pk[1:]) / 2
                owner = pk[np.searchsorted(edges, idx)]
                phase = phase[:, owner] + (pa - pa[:, owner])
        else:
            phase = pa.copy()
        y = np.fft.irfft(mag * np.exp(1j * phase), n_fft, axis=1)
        s = j * hop
        out[:, s:s + n_fft] += y * win
        norm[s:s + n_fft] += w2
        phase = np.angle(np.exp(1j * phase))  # keep numbers small
    out /= np.maximum(norm, 1e-8 * norm.max())
    return out[:, pad:pad + int(round(n * rate_out))].astype(np.float32)


def pitch_shift(x, sr, semitones):
    """Shift (channels, samples) float audio by `semitones`; returns the same shape and sample rate."""
    semitones = float(semitones)
    if abs(semitones) > MAX_SEMITONES:
        raise ValueError(f"semitones must be within +-{MAX_SEMITONES}")
    x = np.asarray(x, np.float32)
    if semitones == 0:
        return x.copy()
    ratio = 2.0 ** (semitones / 12)
    n_fft = _fft_size(sr)
    stretched = time_stretch(x, ratio, n_fft, n_fft // 4)
    f = Fraction(ratio).limit_denominator(400)  # pitch error < 0.01 cent
    y = resample_poly(stretched, f.denominator, f.numerator, axis=1)
    n = x.shape[1]
    y = y[:, :n] if y.shape[1] >= n else np.pad(y, ((0, 0), (0, n - y.shape[1])))
    return np.ascontiguousarray(y, dtype=np.float32)
