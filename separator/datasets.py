"""Dataset manifest + MUSDB18-HQ loader + synthetic fixture.

MUSDB18-HQ layout:  <root>/{train,test}/<track>/{mixture,vocals,drums,bass,other}.wav
Datasets are never downloaded or redistributed automatically (MUSDB18-HQ is ~22 GB, Zenodo 3338373,
non-commercial license). Point --root at a local copy.

Reference instrumental = drums + bass + other. Mixture-reconstruction error
(mixture vs sum of stems) is recorded in the manifest so sloppy tracks can be excluded.
"""
import json
from pathlib import Path

import numpy as np

from .audio_io import load_audio, save_wav, align

STEMS = ("vocals", "drums", "bass", "other")
LICENSES = {"musdb18hq": "CC BY-NC-SA 4.0 / per-track licenses (non-commercial research)",
            "synthetic": "generated locally (public domain)"}


def load_track(track_dir, sr=None, seconds=None, offset=0.0):
    """Returns dict with mixture, vocals, instrumental_ref (2,n) and sr; verified aligned."""
    d = Path(track_dir)
    arrs, rate = {}, None
    for name in ("mixture",) + STEMS:
        x, s = load_audio(d / f"{name}.wav", sr=sr)
        if rate is None:
            rate = s
        assert s == rate, f"sample-rate mismatch in {d.name}/{name}.wav"
        arrs[name] = x
    n = align(*arrs.values())[0].shape[-1]
    a = int(offset * rate)
    b = n if seconds is None else min(n, a + int(seconds * rate))
    arrs = {k: v[:, a:b] for k, v in arrs.items()}
    inst = arrs["drums"] + arrs["bass"] + arrs["other"]
    return {"mixture": arrs["mixture"], "vocals": arrs["vocals"], "instrumental_ref": inst, "sr": rate}


def build_manifest(root, dataset="musdb18hq", out=None):
    root = Path(root)
    rows = []
    for split in ("train", "test"):
        for td in sorted((root / split).glob("*")) if (root / split).exists() else []:
            if not td.is_dir():
                continue
            import soundfile as sf
            have = [s for s in ("mixture",) + STEMS if (td / f"{s}.wav").exists()]
            info = sf.info(str(td / "mixture.wav")) if "mixture" in have else None
            row = {"track_id": f"{split}/{td.name}", "source": dataset, "license": LICENSES.get(dataset, "unknown"),
                   "split": split, "stems": have,
                   "sample_rate": info.samplerate if info else None, "channels": info.channels if info else None,
                   "duration_s": round(info.duration, 2) if info else None}
            if len(have) == 5:
                t = load_track(td)
                err = t["mixture"] - (t["vocals"] + t["instrumental_ref"])
                row["mixture_recon_error_db"] = float(10 * np.log10(np.sum(err**2) / (np.sum(t["mixture"]**2) + 1e-12) + 1e-12))
            rows.append(row)
    seen, dup = set(), []
    for r in rows:  # dedupe by (title) within manifest; cross-dataset dedupe via normalized track name
        k = r["track_id"].split("/")[-1].lower()
        if k in seen:
            dup.append(r["track_id"])
        seen.add(k)
    manifest = {"dataset": dataset, "root": str(root), "tracks": rows, "duplicates": dup}
    if out:
        Path(out).write_text(json.dumps(manifest, indent=2))
    return manifest


def make_synthetic_dataset(root, n_tracks=2, seconds=8.0, sr=44100, seed=0):
    """Deterministic toy dataset (harmonic 'vocal' with vibrato + drums/bass/chords) in MUSDB layout.
    Only for smoke-testing the plumbing; metrics on it say nothing about real-music performance."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    for i in range(n_tracks):
        d = root / "test" / f"synthetic_{i}"
        d.mkdir(parents=True, exist_ok=True)
        f0 = 220 * 2 ** (np.floor(t * 2 + i) % 5 / 12) * (1 + 0.01 * np.sin(2 * np.pi * 5.5 * t))
        ph = 2 * np.pi * np.cumsum(f0) / sr
        voc = sum(np.sin(h * ph) / h for h in range(1, 12)) * 0.15 * (0.6 + 0.4 * np.sin(2 * np.pi * 1.5 * t) ** 2)
        kick = np.zeros(n)
        for s in np.arange(0, n, sr // 2):
            m = min(sr // 4, n - s)
            tt = np.arange(m) / sr
            kick[s:s + m] += np.sin(2 * np.pi * 60 * np.exp(-tt * 20) * tt * 8) * np.exp(-tt * 15) * 0.6
        hat = rng.standard_normal(n) * 0.05 * (np.sin(2 * np.pi * 4 * t) > 0.8)
        bass = np.sin(2 * np.pi * 55 * 2 ** ((i % 3) / 12) * t) * 0.3
        chords = sum(np.sin(2 * np.pi * f * t) for f in (261.6, 329.6, 392.0)) * 0.05
        def st(x, pan):
            return np.stack([x * (1 - pan), x * pan]).astype(np.float32)
        stems = {"vocals": st(voc, 0.5), "drums": st(kick + hat, 0.5), "bass": st(bass, 0.5), "other": st(chords, 0.35 + 0.1 * i)}
        for k, v in stems.items():
            save_wav(d / f"{k}.wav", v, sr)
        save_wav(d / "mixture.wav", sum(stems.values()), sr)
    return root
