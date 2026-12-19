import os
import time
from collections import defaultdict, deque
from typing import Deque, Dict
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from app.api.deps import AppContainer, get_container
from app.domain.contracts import err, ok

router = APIRouter(prefix="/videos", tags=["videos"])
ALLOWED_EXTS = {".mp4", ".avi", ".mov", ".mkv"}

_UPLOAD_HITS: Dict[str, Deque[float]] = defaultdict(deque)


def _is_rate_limited(client_ip: str, limit_per_min: int) -> bool:
    if limit_per_min <= 0:
        return False
    now = time.monotonic()
    q = _UPLOAD_HITS[client_ip]
    while q and (now - q[0]) > 60.0:
        q.popleft()
    if len(q) >= limit_per_min:
        return True
    q.append(now)
    return False


def _is_valid_video_header(ext: str, content: bytes) -> bool:
    if len(content) < 12:
        return False
    if ext in {".mp4", ".mov"}:
        return content[4:8] in {b"ftyp", b"moov", b"mdat", b"wide", b"free"}
    if ext == ".avi":
        return content[:4] == b"RIFF" and content[8:12] == b"AVI "
    if ext == ".mkv":
        return content[:4] == b"\x1a\x45\xdf\xa3"
    return False


@router.post("/analyze", status_code=202)
async def analyze_video(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    threshold: float = Form(0.5),
    ema_alpha: float = Form(0.35),
    container: AppContainer = Depends(get_container),
):
    client_ip = request.client.host if request.client else "unknown"
    if _is_rate_limited(client_ip, container.settings.upload_rate_limit_per_min):
        return JSONResponse(
            status_code=429,
            content=err(
                "Too many upload requests",
                [{"field": "rate_limit", "reason": "Please wait before uploading another video"}],
            ),
        )

    filename = file.filename or "upload.mp4"
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTS:
        return JSONResponse(
            status_code=400,
            content=err(
                "Unsupported video format",
                [{"field": "file", "reason": f"Allowed extensions: {', '.join(sorted(ALLOWED_EXTS))}"}],
            ),
        )

    content = await file.read()
    if len(content) == 0:
        return JSONResponse(
            status_code=400,
            content=err("Empty file", [{"field": "file", "reason": "Uploaded file is empty"}]),
        )
    if len(content) > container.settings.max_upload_bytes:
        return JSONResponse(
            status_code=413,
            content=err("File too large", [{"field": "file", "reason": "Exceeds maximum allowed upload size"}]),
        )
    if not _is_valid_video_header(ext, content):
        return JSONResponse(
            status_code=400,
            content=err("Invalid video signature", [{"field": "file", "reason": "File content does not match video format"}]),
        )

    job, input_path = container.video_service.create_job(filename, content)
    background_tasks.add_task(
        container.video_service.run_job,
        job.job_id,
        input_path,
        threshold,
        ema_alpha,
    )
    return ok(data={"job_id": job.job_id}, message="Video analysis queued")


@router.get("/jobs/{job_id}")
def get_job_status(job_id: str, container: AppContainer = Depends(get_container)):
    job = container.video_service.get_job(job_id)
    if job is None:
        return JSONResponse(
            status_code=404,
            content=err("Job not found", [{"field": "job_id", "reason": "Unknown or expired job_id"}]),
        )
    return ok(data=job.model_dump())


@router.get("/jobs/{job_id}/artifact")
def download_job_artifact(job_id: str, container: AppContainer = Depends(get_container)):
    job = container.video_service.get_job(job_id)
    if job is None or job.state != "completed":
        return JSONResponse(
            status_code=404,
            content=err("Artifact not ready", [{"field": "job_id", "reason": "Job not found or not completed"}]),
        )
    path = container.video_service.get_artifact_path(job_id)
    if not os.path.exists(path):
        return JSONResponse(
            status_code=404,
            content=err("Artifact missing", [{"field": "artifact", "reason": "File not found on disk"}]),
        )
    return FileResponse(path, media_type="video/mp4", filename=f"yawning_annotated_{job_id}.mp4")
