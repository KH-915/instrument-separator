"""FastAPI app: upload -> Remove Vocals -> preview -> download Instrumental.wav.

Run:  python -m uvicorn separator.server:app --port 8000
"""
import json
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .analysis import analyze_file
from .audio_io import SUPPORTED, load_audio, save_wav
from .pipeline import Config, remove_vocals
from .transpose import MAX_SEMITONES, pitch_shift

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work"
WORK.mkdir(exist_ok=True)
app = FastAPI(title="Instrumental Separator")
JOBS: dict[str, dict] = {}
_LOCK = threading.Lock()  # one separation at a time (CPU/VRAM bound)


def _run(job_id, src: Path, cfg: Config):
    job = JOBS[job_id]
    try:
        with _LOCK:
            job["status"] = "processing"
            mix, sr = load_audio(src)
            res = remove_vocals(mix, sr, cfg)
            d = src.parent
            save_wav(d / "instrumental.wav", res["instrumental"], sr)
            save_wav(d / "vocals.wav", res["vocals"], sr)
            peak = float(abs(res["instrumental"]).max())
            job.update(status="done", info=res["info"], config=res["config"], instrumental_peak=peak,
                       clipped=peak > 1.0, duration_s=mix.shape[1] / sr)
            (d / "meta.json").write_text(json.dumps(job))
    except Exception as e:  # surface to UI
        job.update(status="error", error=str(e))


@app.post("/api/jobs")
async def create_job(bg: BackgroundTasks, file: UploadFile = File(...), model: str = "htdemucs", method: str = "direct"):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in SUPPORTED:
        raise HTTPException(400, f"Unsupported format {ext!r}. Supported: {sorted(SUPPORTED)}")
    job_id = uuid.uuid4().hex[:12]
    d = WORK / job_id
    d.mkdir()
    src = d / f"original{ext}"
    src.write_bytes(await file.read())
    try:
        sf.info(str(src))
    except Exception:
        raise HTTPException(400, "File could not be decoded as audio")
    JOBS[job_id] = {"status": "queued", "filename": file.filename}
    bg.add_task(_run, job_id, src, Config(model=model, method=method))
    return {"job_id": job_id}


def _run_link(job_id, d: Path, url: str, cfg: Config | None):
    """Fetch a YouTube link as original.mp3, then separate it (cfg) or stop there (MP3 download only)."""
    job = JOBS[job_id]
    try:
        from .youtube import fetch_mp3  # yt-dlp import is slow; only pay for it when used
        src = d / "original.mp3"
        job["filename"] = fetch_mp3(url, src, lambda pct: job.update(progress=pct)) + ".mp3"
        job.pop("progress", None)
    except Exception as e:
        job.update(status="error", error=f"Download failed: {e}")
        return
    if cfg is None:
        job["status"] = "downloaded"  # in-memory only: no stems, so it stays out of /api/history
        return
    job["status"] = "queued"
    _run(job_id, src, cfg)


@app.post("/api/link")
def create_link_job(bg: BackgroundTasks, url: str, separate: bool = True, model: str = "htdemucs", method: str = "direct"):
    if not url.startswith(("http://", "https://")):
        raise HTTPException(400, "Paste a full http(s) link")
    job_id = uuid.uuid4().hex[:12]
    d = WORK / job_id
    d.mkdir()
    JOBS[job_id] = {"status": "downloading", "filename": None, "source_url": url}
    bg.add_task(_run_link, job_id, d, url, Config(model=model, method=method) if separate else None)
    return {"job_id": job_id}


def _original(d: Path):
    return next((f for f in d.glob("original.*") if f.stem == "original" and f.suffix in SUPPORTED), None)


def _get_job(job_id):
    """Look up a job, falling back to its persisted meta.json (survives server restarts)."""
    if job_id in JOBS:
        return JOBS[job_id]
    meta = WORK / job_id / "meta.json"
    if job_id.isalnum() and meta.exists():
        JOBS[job_id] = json.loads(meta.read_text())
        return JOBS[job_id]
    raise HTTPException(404, "unknown job")


@app.get("/api/history")
def history():
    rows = []
    for meta in sorted(WORK.glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:50]:
        j = json.loads(meta.read_text())
        rows.append({"job_id": meta.parent.name, "filename": j.get("filename"), "duration_s": j.get("duration_s"),
                     "model": (j.get("config") or {}).get("model"), "finished": meta.stat().st_mtime})
    return rows


def _peaks(path: Path, n: int = 200):
    """Max-abs envelope in n buckets (cached) -- lets the browser draw waveforms without decoding audio."""
    cache = path.with_suffix(".peaks.json")
    if cache.exists():
        return json.loads(cache.read_text())
    frames = sf.info(str(path)).frames
    block = max(1, frames // n + 1)
    out = [round(float(np.abs(b).max()), 4) for b in sf.blocks(str(path), blocksize=block, dtype="float32")]
    ref = max(max(out), 1e-6)
    data = {"peaks": [round(v / ref, 3) for v in out], "duration_s": frames / sf.info(str(path)).samplerate}
    cache.write_text(json.dumps(data))
    return data


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    return _get_job(job_id)


@app.get("/api/jobs/{job_id}/peaks/{kind}")
def job_peaks(job_id: str, kind: str):
    _get_job(job_id)
    d = WORK / job_id
    f = _original(d) if kind == "original" else d / f"{kind}.wav"
    if kind not in ("original", "instrumental", "vocals") or f is None or not f.exists():
        raise HTTPException(404, "not available")
    return _peaks(f)


KINDS = ("original", "instrumental", "vocals")
_SHIFT_LOCKS: dict[Path, threading.Lock] = {}
_SHIFT_LOCKS_GUARD = threading.Lock()


def _source(d: Path, kind: str) -> Path:
    if kind == "original":
        f = _original(d)
        if f is None:
            raise HTTPException(404, "not available")
        return f
    if kind not in KINDS:
        raise HTTPException(404, "unknown stem")
    f = d / f"{kind}.wav"
    if not f.exists():
        raise HTTPException(409, "not ready")
    return f


def _check_semitones(semitones: int):
    if abs(semitones) > MAX_SEMITONES:
        raise HTTPException(400, f"semitones must be between -{MAX_SEMITONES} and +{MAX_SEMITONES}")


def _transposed(d: Path, kind: str, semitones: int) -> Path:
    """Pitch-shifted copy of a track (tempo and length unchanged), cached as <kind>.t+N.wav next to it."""
    src = _source(d, kind)
    if semitones == 0:
        return src
    out = d / f"{kind}.t{semitones:+d}.wav"
    with _SHIFT_LOCKS_GUARD:
        lock = _SHIFT_LOCKS.setdefault(out, threading.Lock())
    with lock:  # the page may ask for the same file several times at once
        if not out.exists():
            x, sr = load_audio(src)
            tmp = out.with_name(out.stem + ".part.wav")
            save_wav(tmp, pitch_shift(x, sr, semitones), sr)
            os.replace(tmp, out)
    return out


@app.post("/api/jobs/{job_id}/transpose")
def transpose_job(job_id: str, semitones: int):
    """Prepare all tracks of a job at the given transposition so preview and downloads are instant."""
    job = _get_job(job_id)
    if job.get("status") != "done":
        raise HTTPException(409, "not ready")
    _check_semitones(semitones)
    d = WORK / job_id
    t0 = time.perf_counter()
    with ThreadPoolExecutor(len(KINDS)) as ex:
        list(ex.map(lambda k: _transposed(d, k, semitones), KINDS))
    return {"semitones": semitones, "seconds": round(time.perf_counter() - t0, 2)}


def _download_name(job: dict, kind: str, f: Path, semitones: int) -> str:
    if kind == "instrumental":
        base, ext = "Instrumental", ".wav"
    elif kind == "vocals":
        base, ext = "vocals", ".wav"
    else:
        name = job.get("filename") or f.name
        base, ext = Path(name).stem, Path(name).suffix or f.suffix
    if semitones:
        return f"{base} ({semitones:+d} st).wav"
    return base + ext


_ANALYSIS_LOCKS: dict[str, threading.Lock] = {}


@app.get("/api/jobs/{job_id}/analysis")
def job_analysis(job_id: str):
    """Estimated key + BPM of the uploaded original (computed once, cached as analysis.json)."""
    _get_job(job_id)
    d = WORK / job_id
    cache = d / "analysis.json"
    with _ANALYSIS_LOCKS.setdefault(job_id, threading.Lock()):
        if cache.exists():
            return json.loads(cache.read_text())
        src = _original(d)
        if src is None:
            raise HTTPException(404, "original not available")
        try:
            data = analyze_file(src)
        except Exception as e:
            raise HTTPException(422, f"analysis failed: {e}")
        cache.write_text(json.dumps(data))
        return data


@app.get("/api/jobs/{job_id}/{kind}")
def job_file(job_id: str, kind: str, download: bool = False, semitones: int = 0):
    job = _get_job(job_id)
    _check_semitones(semitones)
    f = _transposed(WORK / job_id, kind, semitones)
    name = _download_name(job, kind, f, semitones)
    return FileResponse(f, filename=name if download else None, content_disposition_type="attachment" if download else "inline")


DEV = os.environ.get("SEPARATOR_DEV") == "1"


class _Static(StaticFiles):
    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        if DEV:
            resp.headers["Cache-Control"] = "no-store"
        return resp


if DEV:
    @app.get("/api/dev/stamp")
    def dev_stamp():
        """Newest mtime under static/ -- the page polls this and reloads itself when it changes."""
        return {"stamp": max(f.stat().st_mtime for f in (ROOT / "static").rglob("*") if f.is_file())}


from .recreate_api import router as _recreate_router  # noqa: E402  (Recreate: notes -> MIDI -> re-synthesised parts)
app.include_router(_recreate_router)

app.mount("/", _Static(directory=ROOT / "static", html=True), name="static")
