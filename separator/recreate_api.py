"""HTTP API for Recreate (transcribe each part -> MIDI -> re-synthesised lines). Mounted by server.py.

Jobs live in work/recreate/<id>/ (one level deeper than vocal-removal jobs, so /api/history is unaffected).
"""
import json
import threading
import uuid
from pathlib import Path

import soundfile as sf
from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .audio_io import SUPPORTED, load_audio
from .recreate import PARTS, missing_dependencies, recreate

router = APIRouter(prefix="/api/recreate")
WORK = Path(__file__).resolve().parent.parent / "work" / "recreate"
JOBS: dict[str, dict] = {}
_FALLBACK_LOCK = threading.Lock()
FILES = {"mix": "mix.wav", "midi": "recreated.mid", "notes": "notes.json", **{k: f"{k}.wav" for k in PARTS}}
DOWNLOAD_NAMES = {"mix": "Recreated mix.wav", "midi": "Recreated.mid", **{k: f"Recreated {k}.wav" for k in PARTS}}


def _lock():
    """Share the vocal-removal job lock so two CPU-heavy jobs never run at once."""
    try:
        from . import server
        return server._LOCK
    except Exception:
        return _FALLBACK_LOCK


def _run(job_id: str, src: Path, parts: tuple, model: str):
    job = JOBS[job_id]
    try:
        job["stage"] = "Waiting for the previous job…"
        with _lock():
            job.update(status="processing", stage="Loading audio…")
            mix, sr = load_audio(src)
            res = recreate(mix, sr, src.parent, parts=parts, model=model,
                           progress=lambda m: job.__setitem__("stage", m))
            job.update(status="done", stage="", **res)
    except Exception as e:  # surfaced to the UI
        job.update(status="error", error=f"{type(e).__name__}: {e}")
    finally:
        (src.parent / "meta.json").write_text(json.dumps(job))


@router.get("/status")
def availability():
    miss = missing_dependencies()
    return {"ready": not miss, "missing": miss, "parts": {k: p.label for k, p in PARTS.items()}}


@router.post("")
async def create(bg: BackgroundTasks, file: UploadFile = File(...), parts: str = ",".join(PARTS),
                 model: str = "htdemucs"):
    miss = missing_dependencies()
    if miss:
        raise HTTPException(503, "Recreate needs: " + ", ".join(miss) + ". See README → Recreate.")
    sel = tuple(p for p in parts.split(",") if p)
    if not sel or set(sel) - set(PARTS):
        raise HTTPException(400, f"parts must be a comma list of {list(PARTS)}")
    if model not in ("htdemucs", "htdemucs_ft"):
        raise HTTPException(400, "model must be htdemucs or htdemucs_ft")
    ext = Path(file.filename or "").suffix.lower()
    if ext not in SUPPORTED:
        raise HTTPException(400, f"Unsupported format {ext!r}. Supported: {sorted(SUPPORTED)}")
    job_id = uuid.uuid4().hex[:12]
    d = WORK / job_id
    d.mkdir(parents=True)
    src = d / f"original{ext}"
    src.write_bytes(await file.read())
    try:
        sf.info(str(src))
    except Exception:
        raise HTTPException(400, "File could not be decoded as audio")
    JOBS[job_id] = {"status": "queued", "stage": "Queued…", "filename": file.filename, "parts": list(sel), "model": model}
    bg.add_task(_run, job_id, src, sel, model)
    return {"job_id": job_id}


def _job(job_id: str):
    if job_id in JOBS:
        return JOBS[job_id]
    meta = WORK / job_id / "meta.json"
    if job_id.isalnum() and meta.exists():
        JOBS[job_id] = json.loads(meta.read_text())
        return JOBS[job_id]
    raise HTTPException(404, "unknown job")


@router.get("")
def history():
    rows = []
    if WORK.exists():
        for meta in sorted(WORK.glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:50]:
            j = json.loads(meta.read_text())
            if j.get("status") == "done":
                rows.append({"job_id": meta.parent.name, "filename": j.get("filename"), "duration_s": j.get("duration_s"),
                             "parts": j.get("parts"), "finished": meta.stat().st_mtime})
    return rows


@router.get("/{job_id}")
def status(job_id: str):
    return _job(job_id)


@router.get("/{job_id}/{name}")
def file(job_id: str, name: str, download: bool = False):
    _job(job_id)
    d = WORK / job_id
    if name == "original":
        f = next((x for x in d.glob("original.*") if x.suffix in SUPPORTED), None)
    elif name in FILES:
        f = d / FILES[name]
    else:
        raise HTTPException(404, "unknown file")
    if f is None or not f.exists():
        raise HTTPException(409, "not ready")
    media = {".mid": "audio/midi", ".json": "application/json"}.get(f.suffix)
    return FileResponse(f, media_type=media, filename=DOWNLOAD_NAMES.get(name, f.name) if download else None,
                        content_disposition_type="attachment" if download else "inline")
