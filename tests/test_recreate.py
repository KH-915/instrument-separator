import json

import numpy as np
import pytest

from separator import recreate as rc

SR = 44100
needs_deps = pytest.mark.skipif(bool(rc.missing_dependencies()), reason="Recreate extras not installed")


def _tone(pitch, secs, sr=SR, amp=0.4):
    t = np.arange(int(secs * sr)) / sr
    f = 440 * 2 ** ((pitch - 69) / 12)
    return (amp * (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t)) * np.minimum(1, t * 50)).astype(np.float32)


def _melody(pitches, note_s=0.5, sr=SR):
    return np.concatenate([_tone(p, note_s, sr) * np.r_[np.ones(int(note_s * sr) - 2205), np.zeros(2205)] for p in pitches])


def _drums(sr=SR, secs=4.0, bpm=120):
    """Kick on beats 1 & 3, snare on 2 & 4, hats on 8ths."""
    n = int(secs * sr)
    y = np.zeros(n, np.float32)
    rng = np.random.default_rng(0)
    beat = 60 / bpm
    for i in range(int(secs / beat * 2)):
        t0 = int(i * beat / 2 * sr)
        hat = np.diff(rng.standard_normal(int(0.05 * sr) + 2), n=2) * np.exp(-np.arange(int(0.05 * sr)) / (0.01 * sr)) * 0.05
        y[t0:t0 + len(hat)] += hat[:n - t0]
        if i % 4 == 0:
            k = rc._voice("drums", 36, 120, 0.1, sr, rng)
            y[t0:t0 + len(k)] += k[:n - t0] * 0.5
        if i % 4 == 2:
            s = rc._voice("drums", 38, 120, 0.1, sr, rng)
            y[t0:t0 + len(s)] += s[:n - t0] * 0.5
    return y


def test_monophonize_keeps_one_note_at_a_time():
    notes = [{"start": 0.0, "end": 1.0, "pitch": 40, "velocity": 100},
             {"start": 0.5, "end": 1.5, "pitch": 43, "velocity": 90},   # cuts the first
             {"start": 0.6, "end": 0.9, "pitch": 55, "velocity": 20},   # quiet overtone: dropped
             {"start": 1.505, "end": 2.0, "pitch": 45, "velocity": 80}]
    out = rc.monophonize(notes)
    assert [n["pitch"] for n in out] == [40, 43, 45]
    assert out[0]["end"] == 0.5 and all(a["end"] <= b["start"] + 1e-9 for a, b in zip(out, out[1:]))


def test_render_length_and_silence():
    n = SR * 2
    y = rc.render_part("bass", [{"start": 0.5, "end": 1.0, "pitch": 40, "velocity": 100}], n)
    assert y.shape == (n,) and np.abs(y[: int(0.49 * SR)]).max() == 0 and np.abs(y).max() > 0.1
    assert rc.render_part("other", [], n).shape == (n,)
    for p in (36, 38, 42):
        assert np.isfinite(rc.render_part("drums", [{"start": 0, "end": 0.1, "pitch": p, "velocity": 100}], n)).all()


def test_rendered_bass_has_the_right_pitch():
    y = rc.render_part("bass", [{"start": 0, "end": 1.0, "pitch": 45, "velocity": 110}], SR)  # A2 = 110 Hz
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    assert abs(np.fft.rfftfreq(len(y), 1 / SR)[spec.argmax()] - 110) < 2


@needs_deps
def test_drum_transcription_finds_kicks_snares_hats():
    hits = rc.transcribe_drums(_drums(), SR)
    by = {p: [h["start"] for h in hits if h["pitch"] == p] for p in (36, 38, 42)}
    assert 3 <= len(by[36]) <= 5       # 4 kicks
    assert 3 <= len(by[38]) <= 5       # 4 snares
    assert 12 <= len(by[42]) <= 17     # 16 hats
    assert all(min(abs(t - k) for k in range(4)) < 0.03 for t in by[36])
    assert all(min(abs(t - k - 0.5) for k in range(4)) < 0.03 for t in by[38])


@needs_deps
def test_pipeline_with_given_stems(tmp_path):
    pitches = [45, 47, 48, 50, 52, 50, 48, 47]  # A2 B2 C3 D3 E3 ...
    bass = _melody(pitches)
    n = len(bass)
    mel = _melody([p + 24 for p in pitches])[:n]
    stems = {"bass": np.stack([bass, bass]), "vocals": np.stack([mel, mel]), "drums": np.stack([_drums(secs=n / SR)[:n]] * 2),
             "other": np.zeros((2, n), np.float32)}
    mix = sum(stems.values())
    meta = rc.recreate(mix, SR, tmp_path, stems=stems)
    assert set(meta["note_counts"]) == {"drums", "bass", "other", "vocals"}
    for f in ("mix.wav", "recreated.mid", "notes.json", "bass.wav", "drums.wav", "guide/bass.wav"):
        assert (tmp_path / f).exists(), f
    notes = json.loads((tmp_path / "notes.json").read_text())
    got = [p for _, _, p, _ in notes["parts"]["bass"]["notes"]]
    assert got == pitches, got
    got_v = [p for _, _, p, _ in notes["parts"]["vocals"]["notes"]]
    assert got_v == [p + 24 for p in pitches], got_v
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(str(tmp_path / "recreated.mid"))
    by_name = {i.name: i for i in pm.instruments}  # empty parts (here: other) are not read back
    assert by_name["Drums"].is_drum and not by_name["Bass"].is_drum
    assert [n.pitch for n in by_name["Bass"].notes] == pitches
    import soundfile as sf
    info = sf.info(str(tmp_path / "mix.wav"))
    assert info.samplerate == SR and abs(info.frames - n) <= 1


@needs_deps
def test_api_status_and_unknown_parts(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from separator import recreate_api, server
    monkeypatch.setattr(recreate_api, "WORK", tmp_path)
    c = TestClient(server.app)
    assert c.get("/api/recreate/status").json()["ready"] is True
    r = c.post("/api/recreate?parts=kazoo", files={"file": ("a.wav", b"RIFF", "audio/wav")})
    assert r.status_code == 400
    assert c.get("/api/recreate").json() == []
    assert c.get("/api/recreate/missing").status_code == 404
