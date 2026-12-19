from typing import List, Optional, Tuple
import cv2
import numpy as np
from app.domain.contracts import GeomFeatures, LandmarkResult

# MediaPipe Face Mesh lip landmark indices matching driver_yawning_detection_v3.ipynb
MAR_INNER_V: List[Tuple[int, int]] = [(82, 87), (13, 14), (312, 317)]
MAR_INNER_H: Tuple[int, int] = (78, 308)
MAR_OUTER_V: List[Tuple[int, int]] = [(37, 84), (0, 17), (267, 314)]
MAR_OUTER_H: Tuple[int, int] = (61, 291)
LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
MOUTH_IDX = sorted(set(LIPS_OUTER + LIPS_INNER))
CHEEK_L, CHEEK_R = 234, 454


def _dist(pts: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(pts[a] - pts[b]))


def _compute_mar(pts: np.ndarray, v_pairs: List[Tuple[int, int]], h_pair: Tuple[int, int]) -> float:
    v_sum = sum(_dist(pts, a, b) for a, b in v_pairs)
    h = _dist(pts, h_pair[0], h_pair[1])
    return float(v_sum / max(1e-6, len(v_pairs) * h))


class MediaPipeFaceMeshAdapter:
    """
    Adapter behind LandmarkExtractorPort using MediaPipe FaceMesh.
    Lazy-imports mediapipe so domain/unit tests run without mediapipe installed.
    """

    def __init__(self, crop_scale_face: float = 0.60, crop_size: int = 112) -> None:
        self.crop_scale_face = crop_scale_face
        self.crop_size = crop_size
        self._face_mesh = None

    def _ensure_mesh(self) -> None:
        if self._face_mesh is not None:
            return
        import mediapipe as mp

        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def extract(self, rgb_frame: np.ndarray) -> LandmarkResult:
        self._ensure_mesh()
        h, w = rgb_frame.shape[:2]
        res = self._face_mesh.process(rgb_frame)
        if not res.multi_face_landmarks:
            return LandmarkResult(face_detected=False)

        lm = res.multi_face_landmarks[0].landmark
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)

        mar_inner = _compute_mar(pts, MAR_INNER_V, MAR_INNER_H)
        mar_outer = _compute_mar(pts, MAR_OUTER_V, MAR_OUTER_H)
        mouth_pts = pts[MOUTH_IDX]
        mw = float(mouth_pts[:, 0].max() - mouth_pts[:, 0].min())
        mh = float(mouth_pts[:, 1].max() - mouth_pts[:, 1].min())
        mouth_box_ratio = mh / max(1e-6, mw)

        face_w = _dist(pts, CHEEK_L, CHEEK_R)
        side = max(32, int(round(self.crop_scale_face * face_w)))
        cx = int(round(float(mouth_pts[:, 0].mean())))
        cy = int(round(float(mouth_pts[:, 1].mean())))
        half = side // 2
        x1, y1 = max(0, cx - half), max(0, cy - half)
        x2, y2 = min(w, cx + half), min(h, cy + half)
        if x2 <= x1 or y2 <= y1:
            return LandmarkResult(face_detected=False)

        crop = rgb_frame[y1:y2, x1:x2]
        crop_resized = cv2.resize(crop, (self.crop_size, self.crop_size), interpolation=cv2.INTER_LINEAR)

        return LandmarkResult(
            face_detected=True,
            mouth_crop_rgb=crop_resized,
            geom_features=GeomFeatures(
                mar_inner=round(mar_inner, 5),
                mar_outer=round(mar_outer, 5),
                mouth_box_ratio=round(mouth_box_ratio, 5),
            ),
            mouth_bbox=[x1, y1, x2, y2],
            mouth_landmarks=[[int(round(p[0])), int(round(p[1]))] for p in mouth_pts],
        )
