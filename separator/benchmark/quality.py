"""Separation-quality evaluation.

Mode A (reference-based) -- needs ground-truth stems.
  sdr        = 10 log10( ||ref||^2 / ||ref - est||^2 )                         (plain SDR, no scaling)
  si_sdr     = 10 log10( ||a*ref||^2 / ||est - a*ref||^2 ),  a = <est,ref>/||ref||^2   (scale-invariant)
  sir / sar  = BSS-Eval-style decomposition with a *scalar-gain* least-squares projection of the estimate
               onto [target_ref, other_refs_sum]:  est = a*target + b*others + residual
               SIR = 10 log10(||a*target||^2 / ||b*others||^2)   SAR = 10 log10(||a*target + b*others||^2 / ||residual||^2)
               NOTE: no time-invariant distortion filters (unlike museval/mir_eval bss_eval), so values are
               comparable between models in this benchmark but are NOT numerically identical to museval.
  *_improvement = metric(est, ref) - metric(mixture, ref)   (baseline = doing nothing)
  Signals are channel-concatenated before the sums, i.e. one global value per track, not a median of frame scores.
  Aggregation: per-stem value per execution -> mean/median/std over repetitions -> mean over inputs;
  "overall" = mean of the two-source stems (vocals, instrumental). Extra Demucs stems are reported separately.

Mode B (reference-free) -- proxies only. They are NOT equivalent to SDR/SI-SDR and must never be ranked against
them; they are for situations without ground truth and for sanity checks (see each field's note).
"""
import numpy as np
from scipy.signal import stft

from .. import metrics as M
from .schema import Rec

REF_STEMS = ("vocals", "drums", "bass", "other")
HUMAN_RUBRIC = {
    "scale": "1 (very poor) .. 5 (excellent); half points allowed",
    "criteria": {
        "vocal_leakage_suppression": "5 = no audible vocal (incl. backing vocals, reverb tails); 1 = lead vocal clearly audible",
        "instrumental_detail": "5 = drums/bass/instruments fully intact; 1 = instruments hollow or missing",
        "artifact_free": "5 = no audible artifacts (musical noise, warbling, pumping); 1 = distracting artifacts",
        "overall_listening_quality": "5 = would use as a karaoke/backing track; 1 = unusable",
    },
    "protocol": "Blind (model names hidden), randomised order, same loudness-matched excerpt, headphones, >= 3 raters.",
}


def load_references(reference_dir, sr, n, tol_frames=0, max_mismatch_s=0.1):
    """Load ground-truth stems and verify sample rate / duration / channels against the evaluated audio.
    Returns (refs dict (ch,n), alignment Rec). Raises ValueError with a descriptive message on misalignment."""
    from pathlib import Path
    import soundfile as sf
    from ..audio_io import load_audio
    d = Path(reference_dir)
    refs, align = {}, Rec()
    notes = []
    for name in REF_STEMS + ("instrumental", "accompaniment", "mixture"):
        f = d / f"{name}.wav"
        if not f.exists():
            continue
        info = sf.info(str(f))
        x, rate = load_audio(f, sr=sr)          # resamples only if the rates differ; always stereo
        if info.samplerate != sr:
            notes.append(f"{name}: resampled {info.samplerate}->{sr} Hz")
        diff = x.shape[1] - n
        if abs(diff) / sr > max_mismatch_s:
            raise ValueError(f"reference '{name}' length differs from the evaluated audio by {diff} samples "
                             f"({diff / sr:.3f}s > {max_mismatch_s}s): refusing to evaluate misaligned audio")
        if diff:
            notes.append(f"{name}: length differs by {diff} samples; trimmed/padded")
            x = x[:, :n] if diff > 0 else np.pad(x, ((0, 0), (0, -diff)))
        refs[name] = x
    inst = refs.get("instrumental", refs.get("accompaniment"))
    if inst is None and all(k in refs for k in ("drums", "bass", "other")):
        inst = refs["drums"] + refs["bass"] + refs["other"]
        notes.append("instrumental reference = drums + bass + other")
    if inst is not None:
        refs["instrumental"] = inst
    align.put("reference_dir", str(d))
    align.put("stems_found", sorted(refs))
    align.put("evaluated_sample_rate", int(sr))
    align["notes"] = notes
    return refs, align


def _pair(est, ref):
    return est.astype(np.float64), ref.astype(np.float64)


def reference_based(stems, mixture, refs):
    """Per-stem + overall metrics. stems/refs: dict name -> (ch,n); mixture: (ch,n)."""
    out = Rec()
    per = {}
    ref_inst, ref_voc = refs.get("instrumental"), refs.get("vocals")
    for name, est in stems.items():
        if name not in refs:
            continue
        ref = refs[name]
        # "other sources" for SIR/SAR: the complement within the reference mixture
        if name == "instrumental":
            others = ref_voc
        elif name == "vocals":
            others = ref_inst
        else:
            others = None
            if ref_voc is not None and ref_inst is not None:
                others = ref_voc + ref_inst - ref
        r = Rec()
        r.put("sdr_db", M.sdr(est, ref), unit="dB", kind="calculated")
        r.put("si_sdr_db", M.si_sdr(est, ref), unit="dB", kind="calculated")
        r.put("sdr_baseline_mixture_db", M.sdr(mixture, ref), unit="dB", kind="calculated")
        r.put("si_sdr_baseline_mixture_db", M.si_sdr(mixture, ref), unit="dB", kind="calculated")
        r.put("sdr_improvement_db", r["sdr_db"] - r["sdr_baseline_mixture_db"], unit="dB", kind="calculated")
        r.put("si_sdr_improvement_db", r["si_sdr_db"] - r["si_sdr_baseline_mixture_db"], unit="dB", kind="calculated")
        if others is not None:
            b = M.bss_metrics(est, ref, others)
            r.put("sir_db", b["sir_db"], unit="dB", kind="calculated")
            r.put("sar_db", b["sar_db"], unit="dB", kind="calculated")
            r.put("interference_gain", b["vocal_gain"], unit="fraction of the other source's amplitude remaining", kind="calculated")
        else:
            r.na("sir_db", "needs both vocal and instrumental references")
            r.na("sar_db", "needs both vocal and instrumental references")
        per[name] = r
    out["per_stem"] = per
    primary = [per[k] for k in ("vocals", "instrumental") if k in per]
    ov = Rec()
    if primary:
        for key in ("sdr_db", "si_sdr_db", "sdr_improvement_db", "si_sdr_improvement_db", "sir_db", "sar_db"):
            vals = [p[key] for p in primary if p.get(key) is not None]
            (ov.put(key, float(np.mean(vals)), unit="dB", kind="calculated") if vals
             else ov.na(key, "no stem with this metric"))
        ov["aggregation"] = f"mean over stems {[k for k in ('vocals', 'instrumental') if k in per]}"
    else:
        ov.na("sdr_db", "no vocals/instrumental reference available")
    out["overall"] = ov
    return out


def _band_db(x, sr, lo, hi):
    f, _, S = stft(x.mean(0), sr, nperseg=2048)
    m = (f >= lo) & (f < hi)
    return 10 * np.log10(np.mean(np.abs(S[m]) ** 2) + 1e-12)


def reference_free(stems, mixture, sr):
    """Proxy measurements from mixture + estimates only. Each entry carries a note on how to read it."""
    out = Rec()
    inst, voc = stems.get("instrumental"), stems.get("vocals")
    if inst is None:
        return out.na("all", "model produced no instrumental stem")
    mix64 = mixture.astype(np.float64)
    out.put("reconstruction_error_db", M._db(np.sum((mix64 - inst - (voc if voc is not None else 0)) ** 2), np.sum(mix64 ** 2)),
            unit="dB", kind="calculated")
    out["reconstruction_error_note"] = "energy of mixture - (instrumental + vocals) relative to the mixture; ~0 stems partition the mixture (lower = more consistent). Not a quality score by itself."
    c = np.corrcoef(mix64.ravel(), inst.ravel().astype(np.float64))[0, 1]
    out.put("instrumental_mixture_correlation", float(c), kind="calculated")
    out["instrumental_preservation_note"] = "PROXY: high correlation with the mixture suggests the instrumental was kept; it also rises if vocals leak. Interpret together with leakage proxy."
    if voc is not None:
        _, _, Si = stft(inst.mean(0), sr, nperseg=2048)
        _, _, Sv = stft(voc.mean(0), sr, nperseg=2048)
        a, b = np.abs(Si).ravel(), np.abs(Sv).ravel()
        out.put("vocal_leakage_proxy_spectral_corr", float(np.corrcoef(a, b)[0, 1]), kind="estimated")
        out["vocal_leakage_note"] = ("PROXY: correlation between the instrumental's and the model's own vocal estimate's STFT magnitudes. "
                                     "It depends on the model's vocal estimate, so it cannot detect leakage the model failed to detect. Lower is better.")
        vm = float(np.sqrt(np.mean(voc.astype(np.float64) ** 2)) / (np.sqrt(np.mean(mix64 ** 2)) + 1e-12))
        out.put("vocal_stem_level_vs_mixture", vm, kind="calculated")
        out["vocal_preservation_note"] = "PROXY: RMS of the vocal stem relative to the mixture; near 0 may mean vocals were lost, not that they were well separated."
    else:
        out.na("vocal_leakage_proxy_spectral_corr", "model produced no vocals stem")
    out.put("vocal_band_retention_db", _band_db(inst, sr, 200, 4000) - _band_db(mixture, sr, 200, 4000), unit="dB", kind="calculated")
    out["vocal_band_note"] = "PROXY: instrumental/mixture energy ratio in 200-4000 Hz. Strongly negative = over-suppression or vocals removed; ~0 = band unchanged."
    out.put("high_band_retention_db", _band_db(inst, sr, 8000, min(20000, sr / 2 - 1)) - _band_db(mixture, sr, 8000, min(20000, sr / 2 - 1)),
            unit="dB", kind="calculated")
    out["distortion_note"] = "PROXY for unwanted spectral attenuation: 8-20 kHz retention vs the mixture (vocals contribute little there)."
    # background noise: quietest 10% of 50 ms frames
    fr = int(0.05 * sr)
    x = inst.mean(0)
    nfr = len(x) // fr
    if nfr >= 10:
        rms = np.sqrt(np.mean(x[:nfr * fr].reshape(nfr, fr) ** 2, axis=1))
        out.put("noise_floor_dbfs", 20 * np.log10(np.percentile(rms, 10) + 1e-9), unit="dBFS", kind="measured")
        # loudness consistency: std of 3 s short-term RMS (dB) vs the mixture's
        w = int(3 * sr)
        nw = len(x) // w
        if nw >= 3:
            def st(sig):
                r = np.sqrt(np.mean(sig[:nw * w].reshape(nw, w) ** 2, axis=1))
                return float(np.std(20 * np.log10(r + 1e-9)))
            out.put("loudness_variation_db_std", st(x), unit="dB", kind="measured")
            out.put("loudness_variation_db_std_mixture", st(mixture.mean(0)), unit="dB", kind="measured")
        else:
            out.na("loudness_variation_db_std", "audio shorter than 9 s")
    else:
        out.na("noise_floor_dbfs", "audio too short")
        out.na("loudness_variation_db_std", "audio too short")
    frac = float(np.mean(np.abs(inst) >= 0.999))
    out.put("clipped_sample_fraction", frac, kind="measured")
    out.put("peak_amplitude", float(np.abs(inst).max()), kind="measured")
    out["subjective_evaluation"] = "not part of automatic measurement; see human evaluation (rubric in quality.json)"
    return out


def aggregate_human_eval(ratings):
    """ratings: list of {model, input, rater, scores{criterion: 1..5}} -> {model: {criterion: {mean, n}}}."""
    agg = {}
    for r in ratings:
        for k, v in r.get("scores", {}).items():
            if k not in HUMAN_RUBRIC["criteria"] or not (1 <= float(v) <= 5):
                raise ValueError(f"invalid human rating {k}={v} (criteria: {list(HUMAN_RUBRIC['criteria'])}, scale 1..5)")
            agg.setdefault(r["model"], {}).setdefault(k, []).append(float(v))
    return {m: {k: {"mean": float(np.mean(v)), "n_ratings": len(v)} for k, v in d.items()} for m, d in agg.items()}
