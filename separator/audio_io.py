"""Audio loading / WAV export. Arrays are float32 shaped (channels, samples)."""
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SUPPORTED = {".wav", ".flac", ".ogg", ".mp3", ".aiff", ".aif"}


def load_audio(path, sr=None, channels=2):
    data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = data.T
    if x.shape[0] == 1 and channels == 2:
        x = np.repeat(x, 2, axis=0)
    elif x.shape[0] > channels:
        x = x[:channels]
    if sr and sr != file_sr:
        g = gcd(int(sr), int(file_sr))
        x = resample_poly(x, sr // g, file_sr // g, axis=1).astype(np.float32)
        file_sr = sr
    return np.ascontiguousarray(x), file_sr


def save_wav(path, x, sr, subtype="PCM_24"):
    """Write (channels, samples) as WAV. Samples are clipped to [-1, 1] only at the file boundary."""
    sf.write(str(path), np.clip(x, -1.0, 1.0).T, sr, subtype=subtype)


def align(*arrays):
    """Trim arrays to the shortest common length."""
    n = min(a.shape[-1] for a in arrays)
    return [a[..., :n] for a in arrays]
