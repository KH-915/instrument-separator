import numpy as np
import pytest

from separator import metrics
from separator.audio_io import load_audio, save_wav
from separator.datasets import make_synthetic_dataset, load_track, build_manifest
from separator.experiment import aggregate, select
from separator.pipeline import Config, reconstruct

SR = 44100


@pytest.fixture(scope="module")
def track(tmp_path_factory):
    root = make_synthetic_dataset(tmp_path_factory.mktemp("ds"), n_tracks=1, seconds=3)
    return root, load_track(root / "test" / "synthetic_0")


def test_wav_roundtrip_length_and_rate(tmp_path):
    x = (np.random.default_rng(0).standard_normal((2, 4410)) * 0.1).astype(np.float32)
    save_wav(tmp_path / "a.wav", x, SR)
    y, sr = load_audio(tmp_path / "a.wav")
    assert sr == SR and y.shape == x.shape and np.abs(x - y).max() < 1e-6


def test_mono_upmix_and_resample(tmp_path):
    save_wav(tmp_path / "m.wav", np.zeros((1, 22050), np.float32), 22050)
    y, sr = load_audio(tmp_path / "m.wav", sr=SR)
    assert y.shape == (2, SR) and sr == SR


def test_perfect_estimate_scores_best(track):
    _, t = track
    r = metrics.evaluate_instrumental(t["instrumental_ref"], t["mixture"], t["instrumental_ref"], t["vocals"], SR)
    assert r["vocal_gain"] == pytest.approx(0, abs=1e-6)
    assert r["inst_si_sdr_improvement"] > 20
    assert r["score"]["Q"] > 0.9


def test_mixture_is_baseline_and_zero_energy_is_not_rewarded(track):
    _, t = track
    r = metrics.evaluate_instrumental(t["mixture"], t["mixture"], t["instrumental_ref"], t["vocals"], SR)
    assert r["inst_si_sdr_improvement"] == pytest.approx(0, abs=1e-6)
    assert r["vocal_leak_reduction_db"] == pytest.approx(0, abs=1e-6)
    silent = metrics.evaluate_instrumental(np.zeros_like(t["mixture"]), t["mixture"], t["instrumental_ref"], t["vocals"], SR)
    assert silent["score"]["Q"] < 0.5  # silence must not look like good vocal removal


def test_partial_leakage_is_measured(track):
    _, t = track
    est = t["instrumental_ref"] + 0.3 * t["vocals"]
    r = metrics.evaluate_instrumental(est, t["mixture"], t["instrumental_ref"], t["vocals"], SR)
    assert r["vocal_gain"] == pytest.approx(0.3, abs=1e-3)
    assert 0 < r["vocal_leak_reduction_db"] < 30


def test_oversuppression_damaging_instrument_loses_to_faithful(track):
    _, t = track
    good = metrics.evaluate_instrumental(t["instrumental_ref"] + 0.1 * t["vocals"], t["mixture"], t["instrumental_ref"], t["vocals"], SR)
    rng = np.random.default_rng(1)
    bad_est = t["instrumental_ref"] * 0.2 + rng.standard_normal(t["mixture"].shape).astype(np.float32) * 0.05
    bad = metrics.evaluate_instrumental(bad_est, t["mixture"], t["instrumental_ref"], t["vocals"], SR)
    assert good["score"]["Q"] > bad["score"]["Q"]


def test_reconstruct_methods():
    mix = np.ones((2, 10), np.float32)
    stems = {"vocals": 0.25 * mix, "drums": 0.25 * mix, "bass": 0.25 * mix, "other": 0.125 * mix}
    d, v = reconstruct(stems, mix, "direct")
    r, _ = reconstruct(stems, mix, "residual")
    assert np.allclose(d, 0.625) and np.allclose(r, 0.75) and np.allclose(v, 0.25)
    with pytest.raises(ValueError):
        reconstruct(stems, mix, "nope")


def test_manifest(track):
    root, _ = track
    m = build_manifest(root)
    row = m["tracks"][0]
    assert row["split"] == "test" and len(row["stems"]) == 5 and row["sample_rate"] == SR
    assert row["mixture_recon_error_db"] < -60


def test_selection_rejects_instrument_damage():
    def agg(sdr, leak, q):
        return {"config": {"model": "m", "method": "x"}, "inst_si_sdr": sdr, "inst_si_sdr_improvement": 3,
                "vocal_leak_reduction_db": leak, "clipped_fraction": 0, "Q": q, "rtf": 1}
    base, aggressive, balanced = agg(10, 10, .5), agg(5, 30, .9), agg(10.5, 12, .6)
    win = select([base, aggressive, balanced])
    assert aggressive["rejected"] and win is balanced


@pytest.mark.slow
def test_end_to_end_with_real_model(track):
    """Needs the htdemucs checkpoint (downloaded on first use)."""
    from separator.pipeline import remove_vocals
    _, t = track
    res = remove_vocals(t["mixture"], SR, Config(model="htdemucs"))
    assert res["instrumental"].shape == t["mixture"].shape  # duration / sample alignment
    assert np.isfinite(res["instrumental"]).all()
