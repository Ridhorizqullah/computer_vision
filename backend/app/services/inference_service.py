from typing import List, Optional
import numpy as np
from app.domain.contracts import FacePrediction, FramePredictionData, LandmarkResult
from app.domain.ports import InferenceEnginePort, LandmarkExtractorPort
from app.domain.temporal_state import TemporalAlertStateMachine


class InferenceService:
    """Domain service orchestrating single-frame extraction, model inference, and temporal smoothing."""

    def __init__(
        self,
        extractor: LandmarkExtractorPort,
        engine: InferenceEnginePort,
        state_machine: Optional[TemporalAlertStateMachine] = None,
    ) -> None:
        self.extractor = extractor
        self.engine = engine
        self.state_machine = state_machine or TemporalAlertStateMachine()

    def process_frame(
        self,
        rgb_frame: np.ndarray,
        timestamp_s: float,
        threshold_override: Optional[float] = None,
        ema_alpha_override: Optional[float] = None,
    ) -> FramePredictionData:
        if hasattr(self.extractor, "extract_all"):
            landmarks_list: List[LandmarkResult] = self.extractor.extract_all(rgb_frame)  # type: ignore[attr-defined]
        else:
            single = self.extractor.extract(rgb_frame)
            landmarks_list = [single] if single.face_detected else []

        valid_lms = [
            lm for lm in landmarks_list if lm.face_detected and lm.mouth_crop_rgb is not None and lm.geom_features is not None
        ]
        if not valid_lms:
            return FramePredictionData(
                timestamp_s=round(timestamp_s, 3),
                face_detected=False,
                predicted_class="NoFace",
                is_alert_active=False,
                faces=[],
            )

        thr = threshold_override if threshold_override is not None else self.state_machine.yawn_prob_threshold
        faces: List[FacePrediction] = []
        raw_probs_list = []

        for idx, lm in enumerate(valid_lms):
            probs = self.engine.predict(lm.mouth_crop_rgb, lm.geom_features)  # type: ignore[arg-type]
            raw_probs_list.append(probs)
            if probs.Yawning >= thr:
                pred_cls = "Yawning"
            elif probs.Talking >= probs.Normal:
                pred_cls = "Talking"
            else:
                pred_cls = "Normal"
            faces.append(
                FacePrediction(
                    face_index=idx + 1,
                    predicted_class=pred_cls,
                    probs=probs,
                    is_alert_active=probs.Yawning >= thr,
                    geom=lm.geom_features,  # type: ignore[arg-type]
                    mouth_bbox=lm.mouth_bbox,
                    mouth_landmarks=lm.mouth_landmarks,
                )
            )

        # Primary face for temporal state machine: face with highest Yawning probability
        primary_idx = max(range(len(raw_probs_list)), key=lambda i: raw_probs_list[i].Yawning)
        primary_lm = valid_lms[primary_idx]
        primary_raw = raw_probs_list[primary_idx]

        alert_state = self.state_machine.update(
            raw_probs=primary_raw,
            timestamp_s=timestamp_s,
            threshold_override=threshold_override,
            ema_alpha_override=ema_alpha_override,
        )
        return FramePredictionData(
            timestamp_s=round(timestamp_s, 3),
            face_detected=True,
            raw_probs=primary_raw,
            smoothed_probs=alert_state.smoothed_probs,
            predicted_class=alert_state.predicted_class,
            is_alert_active=alert_state.is_alert_active,
            geom=primary_lm.geom_features,
            mouth_bbox=primary_lm.mouth_bbox,
            mouth_landmarks=primary_lm.mouth_landmarks,
            faces=faces,
        )
