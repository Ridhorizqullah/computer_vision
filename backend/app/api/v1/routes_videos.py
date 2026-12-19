import os
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from app.api.deps import AppContainer, get_container
from app.domain.contracts import err, ok

router = APIRouter(prefix="/videos", tags=["videos"])
ALLOWED_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


@router.post("/analyze", status_code=202)
async def analyze_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    threshold: float = Form(0.5),
    ema_alpha: float = Form(0.35),
    container: AppContainer = Depends(get_container),
):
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
