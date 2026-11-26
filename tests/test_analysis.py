import json

import numpy as np
from fastapi.testclient import TestClient

from separator import server
from separator.analysis import MAJOR, MINOR, analyze, estimate_key
from separator.audio_io import save_wav

SR = 22050


def _song(chords, bpm, bars=8):
    """Block chords, one per bar, with a short noise click on every beat."""
    rng = np.random.default_rng(0)
    beat = 60 / bpm
    t = np.arange(int(SR * beat)) / SR
    out = []
    for b in range(bars):
        tone = sum(np.sin(2 * np.pi * 440 * 2 ** ((m - 69) / 12) * t) for m in chords[b % len(chords)])
        for _ in range(4):
            seg = tone / len(chords[0]) * 0.4 * np.exp(-t * 1.5)
            seg[:400] += rng.standard_normal(400) * 0.6 * np.exp(-np.arange(400) / 200)
            out.append(seg)
    return np.concatenate(out).astype(np.float32)


def test_estimate_key_matches_profiles():
    assert estimate_key(np.roll(MAJOR, 2))["key"] == "D major"
    k = estimate_key(np.roll(MINOR, 4))
    assert (k["key"], k["tonic"], k["mode"]) == ("E minor", 4, "minor")


def test_analyze_synthetic_key_and_tempo():
    d_major = [[38, 62, 66, 69], [43, 62, 67, 71], [45, 61, 64, 69], [38, 62, 66, 69]]
    r = analyze(_song(d_major, 128, 16), SR)
    assert r["key"] == "D major"
    assert abs(r["bpm"] - 128) < 4


def test_analysis_endpoint_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "WORK", tmp_path)
    jid = "an1"
    d = tmp_path / jid
    d.mkdir()
    e_minor = [[40, 55, 59, 64], [36, 55, 60, 64], [47, 54, 59, 63], [40, 55, 59, 64]]
    x = _song(e_minor, 100, 8)
    save_wav(d / "original.wav", np.stack([x, x]), SR)
    (d / "meta.json").write_text(json.dumps({"status": "done", "filename": "s.wav"}))
    server.JOBS.clear()
    c = TestClient(server.app)
    a = c.get(f"/api/jobs/{jid}/analysis").json()
    assert a["key"] == "E minor" and abs(a["bpm"] - 100) < 4
    assert json.loads((d / "analysis.json").read_text()) == a
    assert c.get("/api/jobs/missing/analysis").status_code == 404
