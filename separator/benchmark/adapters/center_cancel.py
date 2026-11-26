"""Classical non-neural baseline: centre-channel cancellation ("karaoke" trick).

instrumental = (L - R) / 2 written to both channels; vocals = mixture - instrumental.
It is a deliberately weak reference point (mono output, removes centred bass/kick) and demonstrates that the
benchmark is architecture-independent. Work is done in fixed 10 s chunks so chunk timing is meaningful.
"""
import numpy as np

from .base import ModelAdapter, Outputs, RawAudio

CHUNK_S = 10.0


class CenterCancelAdapter(ModelAdapter):
    adapter_id = "center_cancel"

    def describe(self):
        cfg = {
            "model_name": "center_cancel", "architecture": "mid/side centre-channel cancellation (signal processing)",
            "model_family": "classical DSP", "model_variant": "L-R", "checkpoint_id": None, "checkpoint_sha256": None,
            "parameters": 0, "trainable_parameters": 0, "model_file_size_bytes": None, "precision": "FP32",
            "execution_device": "cpu", "batch_size": 1, "segment_size_s": CHUNK_S, "chunk_size_s": CHUNK_S,
            "overlap": 0.0, "shifts": 0, "inference_passes": 1,
            "output_stems": ["instrumental", "vocals"], "output_channels": 2,
            "model_specific": {"chunk_s": CHUNK_S},
        }
        na = {"checkpoint_id": "no checkpoint: signal-processing baseline",
              "checkpoint_sha256": "no checkpoint", "model_file_size_bytes": "no model file"}
        return cfg, na

    def load(self, sub):
        with sub.time("model_loading"):
            pass
        with sub.time("model_initialization"):
            pass

    def preprocess(self, raw: RawAudio, sub):
        with sub.time("channel_conversion"):
            x = raw.data
            if x.shape[0] == 1:
                x = np.repeat(x, 2, axis=0)
            x = x[:2]
        sub.na("resampling", "not needed: operates at the file's own sample rate")
        sub.na("normalization", "none applied")
        sub.na("padding", "none applied")
        with sub.time("chunk_preparation"):
            n = int(CHUNK_S * raw.sr)
            chunks = [x[:, i:i + n] for i in range(0, x.shape[1], n)]
        sub.info["input_tensor_shape"] = list(x.shape)
        return {"x": x, "chunks": chunks}

    def infer(self, prepared, sub):
        import time
        outs = []
        for c in prepared["chunks"]:
            t0 = time.perf_counter()
            side = (c[0] - c[1]) / 2
            outs.append(np.stack([side, side]))
            sub.chunk_times.append(time.perf_counter() - t0)
        return outs

    def postprocess(self, raw_out, prepared, raw, sub):
        with sub.time("chunk_reconstruction"):
            inst = np.concatenate(raw_out, axis=1).astype(np.float32)
        sub.na("overlap_add", "chunks do not overlap")
        sub.na("output_normalization", "none applied")
        voc = (prepared["x"] - inst).astype(np.float32)
        return Outputs(stems={"instrumental": inst, "vocals": voc})
