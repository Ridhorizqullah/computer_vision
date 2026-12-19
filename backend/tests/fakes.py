from typing import Any, Dict
import numpy as np
from app.domain.contracts import ClassProbs, GeomFeatures, LandmarkResult


class FakeLandmarkExtractor:
    def __init__(self, face_detected: bool = True, mar_inner: float = 0.5) -> None:
        self.face_detected = face_detected
        self.mar_inner = mar_inner

    def extract(self, rgb_frame: np.ndarray) -> LandmarkResult:
        if not self.face_detected:
            return LandmarkResult(face_detected=False)
        crop = np.zeros((112, 112, 3), dtype=np.uint8)
        return LandmarkResult(
            face_detected=True,
            mouth_crop_rgb=crop,
            geom_features=GeomFeatures(
                mar_inner=self.mar_inner,
                mar_outer=self.mar_inner + 0.1,
                mouth_box_ratio=0.75,
            ),
            mouth_bbox=[10, 10, 60, 60],
        )


class FakeInferenceEngine:
    def __init__(self, yawn_prob: float = 0.8) -> None:
        self.yawn_prob = yawn_prob

    @property
    def metadata(self) -> Dict[str, Any]:
        return {
            "model_name": "FusionLiteNet",
            "backbone": "MobileNetV4-Conv-S",
            "classes": ["Normal", "Talking", "Yawning"],
            "runtime": "fake-test",
            "bundle_loaded": True,
        }

    def predict(self, mouth_crop_rgb: np.ndarray, geom: GeomFeatures) -> ClassProbs:
        rem = max(0.0, 1.0 - self.yawn_prob)
        return ClassProbs(Normal=rem * 0.6, Talking=rem * 0.4, Yawning=self.yawn_prob)
