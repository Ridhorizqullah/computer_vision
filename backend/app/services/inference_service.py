from typing import Optional
import numpy as np
from app.domain.contracts import FramePredictionData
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
        lm = self.extractor.extract(rgb_frame)
        if not lm.face_detected or lm.mouth_crop_rgb is None or lm.geom_features is None:
            return FramePredictionData(
                timestamp_s=round(timestamp_s, 3),
                face_detected=False,
                predicted_class="NoFace",
                is_alert_active=False,
            )

        raw_probs = self.engine.predict(lm.mouth_crop_rgb, lm.geom_features)
        alert_state = self.state_machine.update(
            raw_probs=raw_probs,
            timestamp_s=timestamp_s,
            threshold_override=threshold_override,
            ema_alpha_override=ema_alpha_override,
        )
        return FramePredictionData(
            timestamp_s=round(timestamp_s, 3),
            face_detected=True,
            raw_probs=raw_probs,
            smoothed_probs=alert_state.smoothed_probs,
            predicted_class=alert_state.predicted_class,
            is_alert_active=alert_state.is_alert_active,
            geom=lm.geom_features,
            mouth_bbox=lm.mouth_bbox,
            mouth_landmarks=lm.mouth_landmarks,
        )
