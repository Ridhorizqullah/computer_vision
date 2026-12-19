from typing import Any, Dict, Generic, List, Literal, Optional, TypeVar
from pydantic import BaseModel, Field

T = TypeVar("T")


class ValidationErrorItem(BaseModel):
    field: str
    reason: str


class ApiResponse(BaseModel, Generic[T]):
    status: Literal["success", "error"]
    message: str
    data: Optional[T] = None
    errors: Optional[List[ValidationErrorItem]] = None


def ok(data: Any = None, message: str = "OK") -> Dict[str, Any]:
    """Build a standard success envelope."""
    return {"status": "success", "message": message, "data": data}


def err(message: str, errors: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
    """Build a standard error envelope."""
    return {"status": "error", "message": message, "errors": errors or []}


class GeomFeatures(BaseModel):
    mar_inner: float
    mar_outer: float
    mouth_box_ratio: float


class LandmarkResult(BaseModel):
    face_detected: bool
    mouth_crop_rgb: Any = Field(default=None, exclude=True)
    geom_features: Optional[GeomFeatures] = None
    mouth_bbox: Optional[List[int]] = None  # [x1, y1, x2, y2] in original frame
    mouth_landmarks: Optional[List[List[int]]] = None  # [[x, y], ...] lip landmarks


class ClassProbs(BaseModel):
    Normal: float
    Talking: float
    Yawning: float


class FacePrediction(BaseModel):
    face_index: int
    predicted_class: str
    probs: ClassProbs
    is_alert_active: bool
    geom: GeomFeatures
    mouth_bbox: Optional[List[int]] = None
    mouth_landmarks: Optional[List[List[int]]] = None


class FramePredictionData(BaseModel):
    timestamp_s: float
    face_detected: bool
    raw_probs: Optional[ClassProbs] = None
    smoothed_probs: Optional[ClassProbs] = None
    predicted_class: str
    is_alert_active: bool
    geom: Optional[GeomFeatures] = None
    mouth_bbox: Optional[List[int]] = None
    mouth_landmarks: Optional[List[List[int]]] = None
    faces: Optional[List[FacePrediction]] = None


class YawnEvent(BaseModel):
    start_s: float
    end_s: float
    duration_s: float
    peak_prob: float


class VideoSummary(BaseModel):
    duration_s: float
    fps: float
    total_frames_analyzed: int
    yawn_count: int
    total_yawn_duration_s: float
    yawn_events: List[YawnEvent]


class VideoJobData(BaseModel):
    job_id: str
    state: Literal["queued", "processing", "completed", "failed"]
    progress: int
    error: Optional[str] = None
    summary: Optional[VideoSummary] = None
    annotated_video_url: Optional[str] = None


class HealthData(BaseModel):
    model_name: str
    backbone: str
    classes: List[str]
    runtime: str
    bundle_loaded: bool
