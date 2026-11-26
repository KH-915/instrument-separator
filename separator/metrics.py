"""Instrumental-first metrics.

Source-specific metrics use reference stems (vocals, instrumental). Decomposition of an
estimate (channels concatenated, least-squares gains):
    est = a*inst_ref + b*voc_ref + residual
    target = a*inst_ref, interference = b*voc_ref, artifacts = residual
"""
import numpy as np

EPS = 1e-10


def _db(num, den):
    return float(10 * np.log10((num + EPS) / (den + EPS)))


def si_sdr(est, ref):
    est, ref = est.ravel().astype(np.float64), ref.ravel().astype(np.float64)
    alpha = np.dot(est, ref) / (np.dot(ref, ref) + EPS)
    t = alpha * ref
    return _db(np.sum(t**2), np.sum((est - t) ** 2))


def sdr(est, ref):
    est, ref = est.ravel().astype(np.float64), ref.ravel().astype(np.float64)
    return _db(np.sum(ref**2), np.sum((ref - est) ** 2))


def decompose(est, inst_ref, voc_ref):
    e = est.ravel().astype(np.float64)
    A = np.stack([inst_ref.ravel(), voc_ref.ravel()], 1).astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, e, rcond=None)
    target = coef[0] * A[:, 0]
    interf = coef[1] * A[:, 1]
    return target, interf, e - target - interf, coef


def bss_metrics(est, inst_ref, voc_ref):
    t, i, a, coef = decompose(est, inst_ref, voc_ref)
    st, si, sa = np.sum(t**2), np.sum(i**2), np.sum(a**2)
    return {
        "sir_db": _db(st, si),
        "sar_db": _db(st + si, sa),
        "sdr_bss_db": _db(st, si + sa),
        # vocal energy remaining in the estimate relative to the reference instrumental (lower = better)
        "vocal_leak_db": _db(si, np.sum(inst_ref.astype(np.float64) ** 2)),
        "vocal_gain": float(coef[1]),  # fraction of reference vocal still present (0 = none)
        "inst_gain": float(coef[0]),
    }


def band_vocal_residual(est, inst_ref, voc_ref, sr, edges=(0, 200, 800, 3000, 8000, 30000)):
    """Per-band vocal energy left in est relative to the reference vocal (dB, lower = better)."""
    _, interf, _, _ = decompose(est, inst_ref, voc_ref)
    v = voc_ref.ravel().astype(np.float64)
    n = min(len(v), len(interf))
    F_i = np.abs(np.fft.rfft(interf[:n])) ** 2
    F_v = np.abs(np.fft.rfft(v[:n])) ** 2
    f = np.fft.rfftfreq(n, 1 / sr) * voc_ref.shape[0]  # ravel() concatenates channels
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (f >= lo) & (f < hi)
        out[f"{lo}-{hi}Hz"] = _db(F_i[m].sum(), F_v[m].sum())
    return out


def audio_quality(est):
    rms = float(np.sqrt(np.mean(est**2)))
    q = {
        "peak": float(np.max(np.abs(est))),
        "rms_dbfs": float(20 * np.log10(rms + EPS)),
        "clipped_fraction": float(np.mean(np.abs(est) >= 0.999)),
        "has_nan": bool(not np.isfinite(est).all()),
    }
    if est.shape[0] == 2:
        l, r = est[0].astype(np.float64), est[1].astype(np.float64)
        q["stereo_corr"] = float(np.corrcoef(l, r)[0, 1]) if l.std() > 0 and r.std() > 0 else 1.0
    return q


def stereo_error(est, ref):
    if est.shape[0] != 2 or ref.shape[0] != 2:
        return {}

    def ms(x):
        m, s = (x[0] + x[1]) / 2, (x[0] - x[1]) / 2
        return float(np.sum(s**2) / (np.sum(m**2) + EPS))

    return {"side_mid_ratio_est": ms(est), "side_mid_ratio_ref": ms(ref),
            "side_mid_delta_db": float(10 * np.log10((ms(est) + EPS) / (ms(ref) + EPS)))}


def spectral_preservation(est, ref, sr):
    """Log-spectral distance (dB, lower = better) and transient correlation via spectral flux."""
    from scipy.signal import stft
    _, _, Se = stft(est.mean(0), sr, nperseg=2048)
    _, _, Sr = stft(ref.mean(0), sr, nperseg=2048)
    Me, Mr = np.abs(Se) + 1e-6, np.abs(Sr) + 1e-6
    lsd = float(np.mean(np.sqrt(np.mean((20 * np.log10(Me / Mr)) ** 2, axis=0))))
    fe = np.maximum(np.diff(Me, axis=1), 0).sum(0)
    fr = np.maximum(np.diff(Mr, axis=1), 0).sum(0)
    tc = float(np.corrcoef(fe, fr)[0, 1]) if fe.std() > 0 and fr.std() > 0 else 0.0
    return {"log_spectral_distance_db": lsd, "transient_corr": tc}


def evaluate_instrumental(est, mixture, inst_ref, voc_ref, sr):
    """Full metric set for an instrumental estimate; all arrays share shape (ch, n)."""
    base_sisdr = si_sdr(mixture, inst_ref)
    r = {
        "inst_si_sdr": si_sdr(est, inst_ref),
        "inst_si_sdr_baseline_mixture": base_sisdr,
        "inst_sdr": sdr(est, inst_ref),
        "reconstruction_error_db": _db(np.sum((est - inst_ref) ** 2), np.sum(inst_ref**2)),
    }
    r["inst_si_sdr_improvement"] = r["inst_si_sdr"] - base_sisdr
    r.update(bss_metrics(est, inst_ref, voc_ref))
    base = bss_metrics(mixture, inst_ref, voc_ref)
    r["vocal_leak_baseline_db"] = base["vocal_leak_db"]
    r["vocal_leak_reduction_db"] = base["vocal_leak_db"] - r["vocal_leak_db"]
    r["sir_improvement_db"] = r["sir_db"] - base["sir_db"]
    r["band_vocal_residual_db"] = band_vocal_residual(est, inst_ref, voc_ref, sr)
    r.update({f"q_{k}": v for k, v in audio_quality(est).items()})
    r.update(stereo_error(est, inst_ref))
    r.update(spectral_preservation(est, inst_ref, sr))
    r["score"] = combined_score(r)
    return r


# Q = 0.50*P_instrument + 0.35*P_vocal + 0.15*P_artifact  (initial engineering weights)
# Each raw metric is mapped linearly to [0,1] between (worst, best) anchors below.
SCALES = {
    "inst_si_sdr_improvement": (0.0, 12.0),   # dB gain over mixture baseline
    "log_spectral_distance_db": (12.0, 1.0),
    "transient_corr": (0.0, 1.0),
    "side_mid_abs_delta_db": (6.0, 0.0),
    "vocal_leak_reduction_db": (0.0, 30.0),   # dB below the mixture's vocal leakage
    "sir_db": (0.0, 30.0),
    "sar_db": (0.0, 30.0),
    "clipped_fraction": (0.01, 0.0),
}


def _norm(v, key):
    lo, hi = SCALES[key]
    return float(np.clip((v - lo) / (hi - lo), 0.0, 1.0))


def combined_score(r):
    p_inst = np.mean([
        _norm(r["inst_si_sdr_improvement"], "inst_si_sdr_improvement"),
        _norm(r["log_spectral_distance_db"], "log_spectral_distance_db"),
        _norm(r["transient_corr"], "transient_corr"),
        _norm(abs(r.get("side_mid_delta_db", 0.0)), "side_mid_abs_delta_db"),
    ])
    p_voc = np.mean([_norm(r["vocal_leak_reduction_db"], "vocal_leak_reduction_db"),
                     _norm(r["sir_db"], "sir_db")])
    p_art = np.mean([_norm(r["sar_db"], "sar_db"), _norm(r["q_clipped_fraction"], "clipped_fraction")])
    return {"P_instrument": float(p_inst), "P_vocal": float(p_voc), "P_artifact": float(p_art),
            "Q": float(0.50 * p_inst + 0.35 * p_voc + 0.15 * p_art)}
