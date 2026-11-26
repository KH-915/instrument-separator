"""Demucs adapter: same inference as separator.pipeline (model cache, standardisation, apply_model,
reconstruct) with stage boundaries exposed. tests/test_benchmark.py asserts bit-identical output to
pipeline.remove_vocals so benchmarking cannot drift from product behaviour."""
import time
from math import gcd
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

from ...audio_io import load_audio  # noqa: F401  (documents the shared dependency)
from ...pipeline import Config, get_model, reconstruct, resolve_device
from ..audio_info import sha256_file
from .base import ModelAdapter, Outputs, RawAudio


def _resample(x, sr_from, sr_to):
    g = gcd(int(sr_to), int(sr_from))
    return resample_poly(x, sr_to // g, sr_from // g, axis=1).astype(np.float32)


def _checkpoint_files(model_name):
    """Locate cached checkpoint files in the HF hub cache (demucs 4.1 fetches adefossez/HTDemucs*)."""
    root = Path.home() / ".cache" / "huggingface" / "hub"
    want = model_name.lower().replace("_", "-")
    files = []
    for repo in root.glob("models--adefossez--*"):
        if repo.name.split("--")[-1].lower() == want:
            files += [p for p in repo.glob("snapshots/*/*") if p.is_file() and p.suffix in (".th", ".pt", ".bin", ".safetensors")]
    return sorted(files)


class DemucsAdapter(ModelAdapter):
    adapter_id = "demucs"

    def __init__(self, model="htdemucs", method="direct", shifts=0, overlap=0.25, device="auto",
                 checksum_checkpoints=True, **kw):
        super().__init__(model=model, method=method, shifts=shifts, overlap=overlap, device=device)
        self.cfg = Config(model=model, method=method, shifts=shifts, overlap=overlap, device=device)
        self.device = resolve_device(device)
        self.checksum = checksum_checkpoints
        self.model = None

    @property
    def label(self):
        return f"{self.cfg.model}/{self.cfg.method}" + (f"/shifts{self.cfg.shifts}" if self.cfg.shifts else "")

    def is_available(self):
        try:
            import demucs  # noqa: F401
            return True, None
        except Exception as e:
            return False, f"demucs not importable: {e}"

    def synchronize(self):
        if self.device == "cuda":
            torch.cuda.synchronize()

    def _submodels(self):
        return list(getattr(self.model, "models", [self.model]))

    def load(self, sub):
        with sub.time("model_loading"):
            self.model = get_model(self.cfg.model, self.device)   # downloads on first use; cached afterwards
        with sub.time("model_initialization"):
            self.model.to(self.device).eval()

    def warmup(self, sub):
        """One inference on 1 s of seeded noise: pays one-time costs (allocator, thread pool, kernels)."""
        from demucs.apply import apply_model
        g = torch.Generator().manual_seed(0)
        x = torch.randn(1, 2, int(self.model.samplerate), generator=g) * 0.1
        with sub.time("model_warmup"), torch.no_grad():
            apply_model(self.model, x, shifts=0, overlap=self.cfg.overlap, device=self.device, progress=False)

    def describe(self):
        subs = self._submodels()
        params = sum(p.numel() for m in subs for p in m.parameters())
        trainable = sum(p.numel() for m in subs for p in m.parameters() if p.requires_grad)
        files = _checkpoint_files(self.cfg.model)
        dtype = next(subs[0].parameters()).dtype
        cfg = {
            "model_name": self.cfg.model, "architecture": type(subs[0]).__name__,
            "model_family": "Demucs (Meta AI)",
            "model_variant": f"bag of {len(subs)} models" if len(subs) > 1 else "single model",
            "checkpoint_id": [f.name for f in files] or None,
            "parameters": params, "trainable_parameters": trainable,
            "precision": {torch.float32: "FP32", torch.float16: "FP16", torch.bfloat16: "BF16"}.get(dtype, str(dtype)),
            "execution_device": self.device, "batch_size": 1,
            "segment_size_s": float(getattr(self.model, "segment", None) or getattr(subs[0], "segment", 0)) or None,
            "chunk_size_s": None, "overlap": self.cfg.overlap, "shifts": self.cfg.shifts,
            "inference_passes": max(self.cfg.shifts, 1) * len(subs),
            "output_stems": list(self.model.sources) + ["instrumental"],
            "output_channels": int(getattr(self.model, "audio_channels", 2)),
            "model_specific": {"method": self.cfg.method, "native_sample_rate": int(self.model.samplerate),
                               "split": True, "sources": list(self.model.sources)},
        }
        na = {}
        if files:
            cfg["model_file_size_bytes"] = sum(f.stat().st_size for f in files)
            if self.checksum:
                cfg["checkpoint_sha256"] = {f.name: sha256_file(f) for f in files}
            else:
                cfg["checkpoint_sha256"] = None
                na["checkpoint_sha256"] = "disabled by configuration (checksum_checkpoints=false)"
        else:
            cfg.update(model_file_size_bytes=None, checkpoint_sha256=None)
            na.update(checkpoint_id="checkpoint file not found in the Hugging Face hub cache",
                      model_file_size_bytes="checkpoint file not found in cache", checkpoint_sha256="checkpoint file not found in cache")
        na["chunk_size_s"] = "Demucs uses 'segment' (reported as segment_size_s); there is no separate chunk size"
        return cfg, na

    def runtime_info(self):
        return {"device": self.device, "threads": torch.get_num_threads(),
                "precision": "FP32", "backend": "PyTorch eager"}

    # -- stages -----------------------------------------------------------------------------
    def preprocess(self, raw: RawAudio, sub):
        x = raw.data
        with sub.time("channel_conversion"):
            if x.shape[0] == 1:
                x = np.repeat(x, 2, axis=0)
            x = x[:2]
        msr = self.model.samplerate
        if raw.sr != msr:
            with sub.time("resampling"):
                x = _resample(x, raw.sr, msr)
        else:
            sub.na("resampling", f"not needed: input already {msr} Hz")
        with sub.time("normalization"):
            t = torch.from_numpy(np.ascontiguousarray(x))
            ref = t.mean(0)
            mean, std = ref.mean(), ref.std() + 1e-8
            t_n = (t - mean) / std          # same standardisation as pipeline.separate_stems
        sub.na("padding", "performed inside demucs.apply_model; not separable without modifying inference")
        sub.na("chunk_preparation", "segmenting is performed inside demucs.apply_model; see inference.non_forward_overhead")
        sub.info["input_tensor_shape"] = list(t_n.shape)
        return {"x": t_n, "mean": mean, "std": std, "mix_model_sr": x, "n_samples": raw.data.shape[1]}

    def infer(self, prepared, sub):
        from demucs.apply import apply_model
        starts, handles = {}, []

        def pre(m, _):
            self.synchronize()
            starts[id(m)] = time.perf_counter()

        def post(m, _, __):
            self.synchronize()
            sub.chunk_times.append(time.perf_counter() - starts.pop(id(m)))

        for m in self._submodels():
            handles += [m.register_forward_pre_hook(pre), m.register_forward_hook(post)]
        try:
            with torch.no_grad():
                out = apply_model(self.model, prepared["x"][None], shifts=self.cfg.shifts, overlap=self.cfg.overlap,
                                  device=self.device, progress=False)[0]
        finally:
            for h in handles:
                h.remove()
        sub.info["chunk_definition"] = ("one chunk = one forward() call of one (sub)model on one segment; "
                                        "count = segments x shifts x bag members")
        sub.info["output_tensor_shape"] = list(out.shape)
        return out

    def postprocess(self, raw_out, prepared, raw, sub):
        with sub.time("output_normalization"):         # undo the input standardisation
            out = raw_out * prepared["std"] + prepared["mean"]
        sub.na("chunk_reconstruction", "performed inside demucs.apply_model; included in inference.non_forward_overhead")
        sub.na("overlap_add", "performed inside demucs.apply_model; included in inference.non_forward_overhead")
        with sub.time("stem_reconstruction"):
            stems = {n: out[i].numpy() for i, n in enumerate(self.model.sources)}
            mix = prepared["mix_model_sr"]
            m = min(mix.shape[1], stems["vocals"].shape[1])
            stems = {k: v[:, :m] for k, v in stems.items()}
            inst, voc = reconstruct(stems, mix[:, :m], self.cfg.method)
            stems["instrumental"], stems["vocals"] = inst, voc
        msr, sr, n = self.model.samplerate, raw.sr, raw.data.shape[1]
        with sub.time("resample_to_input_rate_and_fit_length"):
            fixed = {}
            for k, v in stems.items():
                if msr != sr:
                    v = _resample(v, msr, sr)
                v = v[:, :n] if v.shape[1] >= n else np.pad(v, ((0, 0), (0, n - v.shape[1])))
                fixed[k] = v.astype(np.float32)
        return Outputs(stems=fixed)
