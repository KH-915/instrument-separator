"""YouTube (or any yt-dlp supported) link -> 320 kbps MP3. No ffmpeg binary: PyAV decodes, lameenc encodes."""
import re
import tempfile
from pathlib import Path

import av
import lameenc
import numpy as np
import yt_dlp

SR = 44100


def _decode_s16(path: Path) -> np.ndarray:
    """Decode any container/codec to interleaved stereo int16 at 44.1 kHz."""
    rs = av.AudioResampler(format="s16", layout="stereo", rate=SR)
    chunks = []
    with av.open(str(path)) as c:
        for frame in c.decode(audio=0):
            chunks += [f.to_ndarray().ravel() for f in rs.resample(frame)]
    chunks += [f.to_ndarray().ravel() for f in rs.resample(None)]
    return np.concatenate(chunks)


def fetch_mp3(url: str, dest: Path, on_progress=None) -> str:
    """Download the single video's audio (playlist params ignored), write it to dest as MP3, return the title.

    on_progress(pct) gets the download percentage (0-100) while bytes arrive."""
    def hook(d):
        total = d.get("total_bytes") or d.get("total_bytes_estimate")
        if on_progress and d["status"] == "downloading" and total:
            on_progress(min(100, round(100 * d["downloaded_bytes"] / total)))

    with tempfile.TemporaryDirectory() as tmp:
        opts = {"format": "bestaudio/best", "noplaylist": True, "outtmpl": f"{tmp}/src.%(ext)s",
                "quiet": True, "no_warnings": True, "noprogress": True, "js_runtimes": {"node": {}, "deno": {}},
                "progress_hooks": [hook]}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
        pcm = _decode_s16(next(Path(tmp).glob("src.*")))
    enc = lameenc.Encoder()
    enc.set_bit_rate(320)
    enc.set_in_sample_rate(SR)
    enc.set_channels(2)
    enc.set_quality(2)
    dest.write_bytes(enc.encode(pcm.tobytes()) + enc.flush())
    title = " ".join(re.sub(r'[\\/:*?"<>|]+', " ", info.get("title") or "").split())
    return title or "youtube"
