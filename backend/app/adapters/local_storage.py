import os
import time
from typing import Dict, Optional
from app.domain.contracts import VideoJobData


class LocalDiskJobStorageAdapter:
    """Adapter behind JobStoragePort storing uploaded videos and outputs in local disk."""

    def __init__(self, base_dir: str, ttl_seconds: int = 3600) -> None:
        self.base_dir = os.path.abspath(base_dir)
        self.ttl_seconds = ttl_seconds
        os.makedirs(self.base_dir, exist_ok=True)
        self._jobs: Dict[str, VideoJobData] = {}

    def _job_dir(self, job_id: str) -> str:
        # Prevent path traversal by forcing basename
        safe_id = os.path.basename(job_id)
        d = os.path.join(self.base_dir, safe_id)
        os.makedirs(d, exist_ok=True)
        return d

    def cleanup_expired(self) -> None:
        now = time.time()
        for entry in os.scandir(self.base_dir):
            if entry.is_dir() and (now - entry.stat().st_mtime) > self.ttl_seconds:
                for root, dirs, files in os.walk(entry.path, topdown=False):
                    for fn in files:
                        os.remove(os.path.join(root, fn))
                    for dn in dirs:
                        os.rmdir(os.path.join(root, dn))
                os.rmdir(entry.path)
                self._jobs.pop(entry.name, None)

    def create_job(self, job_id: str) -> VideoJobData:
        self.cleanup_expired()
        job = VideoJobData(job_id=job_id, state="queued", progress=0)
        self._jobs[job_id] = job
        return job

    def update_job(self, job: VideoJobData) -> None:
        self._jobs[job.job_id] = job

    def get_job(self, job_id: str) -> Optional[VideoJobData]:
        return self._jobs.get(job_id)

    def save_upload(self, job_id: str, filename: str, content: bytes) -> str:
        ext = os.path.splitext(os.path.basename(filename))[1].lower() or ".mp4"
        path = os.path.join(self._job_dir(job_id), f"input{ext}")
        with open(path, "wb") as f:
            f.write(content)
        return path

    def get_artifact_path(self, job_id: str) -> str:
        return os.path.join(self._job_dir(job_id), "annotated.mp4")
