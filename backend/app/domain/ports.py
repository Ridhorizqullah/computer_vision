from typing import Any, Dict, Optional, Protocol
import numpy as np
from app.domain.contracts import ClassProbs, GeomFeatures, LandmarkResult, VideoJobData


class LandmarkExtractorPort(Protocol):
    """Seam for facial landmark & mouth ROI extraction."""

    def extract(self, rgb_frame: np.ndarray) -> LandmarkResult:
        ...


class InferenceEnginePort(Protocol):
    """Seam for model inference (ONNX, TorchScript, or Fake)."""

    @property
    def metadata(self) -> Dict[str, Any]:
        ...

    def predict(self, mouth_crop_rgb: np.ndarray, geom: GeomFeatures) -> ClassProbs:
        ...


class JobStoragePort(Protocol):
    """Seam for video job persistence and artifact storage."""

    def create_job(self, job_id: str) -> VideoJobData:
        ...

    def update_job(self, job: VideoJobData) -> None:
        ...

    def get_job(self, job_id: str) -> Optional[VideoJobData]:
        ...

    def save_upload(self, job_id: str, filename: str, content: bytes) -> str:
        ...

    def get_artifact_path(self, job_id: str) -> str:
        ...
