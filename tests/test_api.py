import json
from urllib.parse import unquote

import numpy as np
from fastapi.testclient import TestClient

from separator import server
from separator.audio_io import save_wav


def test_peaks_history_and_restart_recovery(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "WORK", tmp_path)
    jid = "abc123"
    d = tmp_path / jid
    d.mkdir()
    x = (np.sin(np.linspace(0, 200, 44100 * 2)) * 0.5).astype(np.float32)
    for name in ("original", "instrumental", "vocals"):
        save_wav(d / f"{name}.wav", np.stack([x, x]), 44100)
    (d / "meta.json").write_text(json.dumps({"status": "done", "filename": "s.wav", "duration_s": 2.0, "config": {"model": "htdemucs"}}))
    server.JOBS.clear()  # simulate a server restart
    c = TestClient(server.app)
    assert c.get(f"/api/jobs/{jid}").json()["status"] == "done"
    p = c.get(f"/api/jobs/{jid}/peaks/instrumental").json()
    assert 100 < len(p["peaks"]) <= 202 and max(p["peaks"]) == 1.0 and abs(p["duration_s"] - 2) < 0.01
    assert c.get("/api/history").json()[0]["filename"] == "s.wav"
    assert c.get(f"/api/jobs/{jid}/peaks/nope").status_code == 404
    assert c.get("/api/jobs/missing").status_code == 404


def test_transpose_keeps_length_and_names_downloads(tmp_path, monkeypatch):
    import soundfile as sf
    monkeypatch.setattr(server, "WORK", tmp_path)
    jid = "tr123"
    d = tmp_path / jid
    d.mkdir()
    sr = 44100
    t = np.arange(sr * 2) / sr
    x = (np.sin(2 * np.pi * 440 * t) * 0.5).astype(np.float32)
    for name in ("original", "instrumental", "vocals"):
        save_wav(d / f"{name}.wav", np.stack([x, x]), sr)
    (d / "meta.json").write_text(json.dumps({"status": "done", "filename": "song.mp3", "duration_s": 2.0}))
    server.JOBS.clear()
    c = TestClient(server.app)
    assert c.post(f"/api/jobs/{jid}/transpose", params={"semitones": 3}).status_code == 200
    for name in ("original", "instrumental", "vocals"):
        info = sf.info(str(d / f"{name}.t+3.wav"))
        assert info.frames == sr * 2 and info.samplerate == sr
    y, _ = sf.read(str(d / "instrumental.t+3.wav"), dtype="float32")
    seg = y[sr // 2:3 * sr // 2, 0]
    f = np.fft.rfftfreq(len(seg), 1 / sr)[np.argmax(np.abs(np.fft.rfft(seg * np.hanning(len(seg)))))]
    assert abs(1200 * np.log2(f / (440 * 2 ** 0.25))) < 5  # within 5 cents of C5
    # the original's lookup must not pick up its transposed copy
    assert server._original(d).name == "original.wav"
    r = c.get(f"/api/jobs/{jid}/instrumental", params={"semitones": 3, "download": True})
    assert r.status_code == 200 and "Instrumental (+3 st).wav" in unquote(r.headers["content-disposition"])
    r = c.get(f"/api/jobs/{jid}/original", params={"semitones": -2, "download": True})  # computed on demand
    assert r.status_code == 200 and "song (-2 st).wav" in unquote(r.headers["content-disposition"])
    assert c.get(f"/api/jobs/{jid}/vocals", params={"semitones": 13}).status_code == 400
    assert c.post(f"/api/jobs/{jid}/transpose", params={"semitones": -13}).status_code == 400


def test_pitch_shift_zero_is_identity():
    from separator.transpose import pitch_shift
    x = np.random.default_rng(0).standard_normal((2, 1000)).astype(np.float32)
    assert np.array_equal(pitch_shift(x, 44100, 0), x)


def test_link_download_only(tmp_path, monkeypatch):
    from separator import youtube
    monkeypatch.setattr(server, "WORK", tmp_path)

    def fake_fetch(url, dest, on_progress=None):
        on_progress(50)
        x = (np.sin(np.linspace(0, 200, 44100)) * 0.5).astype(np.float32)
        save_wav(dest.with_suffix(".wav"), np.stack([x, x]), 44100)
        dest.with_suffix(".wav").rename(dest)  # soundfile sniffs the content, not the extension
        return "Some Song"
    monkeypatch.setattr(youtube, "fetch_mp3", fake_fetch)
    c = TestClient(server.app)
    assert c.post("/api/link", params={"url": "not a link"}).status_code == 400
    jid = c.post("/api/link", params={"url": "https://youtu.be/x", "separate": False}).json()["job_id"]
    assert c.get(f"/api/jobs/{jid}").json()["status"] == "downloaded"
    r = c.get(f"/api/jobs/{jid}/original", params={"download": True})
    assert r.status_code == 200 and "Some Song.mp3" in unquote(r.headers["content-disposition"])
    assert c.get("/api/history").json() == []
