import logging
import uuid
from typing import Optional
import cv2
from app.domain.contracts import VideoJobData, VideoSummary
from app.domain.ports import InferenceEnginePort, JobStoragePort, LandmarkExtractorPort
from app.domain.temporal_state import TemporalAlertStateMachine
from app.services.inference_service import InferenceService

logger = logging.getLogger(__name__)

CLASS_COLORS_BGR = {
    "Normal": (80, 200, 80),
    "Talking": (40, 180, 250),
    "Yawning": (60, 60, 240),
    "NoFace": (160, 160, 160),
}


class VideoAnalysisService:
    """Domain service for asynchronous batch video yawning analysis."""

    def __init__(
        self,
        extractor: LandmarkExtractorPort,
        engine: InferenceEnginePort,
        storage: JobStoragePort,
    ) -> None:
        self.extractor = extractor
        self.engine = engine
        self.storage = storage

    def create_job(self, filename: str, content: bytes) -> tuple[VideoJobData, str]:
        job_id = str(uuid.uuid4())
        job = self.storage.create_job(job_id)
        input_path = self.storage.save_upload(job_id, filename, content)
        return job, input_path

    def get_job(self, job_id: str) -> Optional[VideoJobData]:
        return self.storage.get_job(job_id)

    def get_artifact_path(self, job_id: str) -> str:
        return self.storage.get_artifact_path(job_id)

    def run_job(
        self,
        job_id: str,
        input_path: str,
        threshold: float = 0.5,
        ema_alpha: float = 0.35,
    ) -> None:
        job = self.storage.get_job(job_id)
        if job is None:
            return

        job.state = "processing"
        job.progress = 5
        self.storage.update_job(job)

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            job.state = "failed"
            job.error = "Unable to decode video file."
            self.storage.update_job(job)
            return

        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            fps = fps if 1.0 < fps < 240.0 else 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

            out_path = self.storage.get_artifact_path(job_id)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

            state_machine = TemporalAlertStateMachine(
                ema_alpha=ema_alpha,
                yawn_prob_threshold=threshold,
            )
            infer_svc = InferenceService(self.extractor, self.engine, state_machine)

            step = max(1, int(round(fps / 5.0)))  # Sample at ~5 fps for inference speed
            last_pred = None
            idx = 0
            analyzed = 0

            while True:
                ok_read, bgr = cap.read()
                if not ok_read:
                    break
                t_s = idx / fps
                if idx % step == 0 or last_pred is None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    last_pred = infer_svc.process_frame(rgb, t_s)
                    analyzed += 1

                # Draw overlay on frame
                if last_pred is not None:
                    color = CLASS_COLORS_BGR.get(last_pred.predicted_class, (200, 200, 200))
                    if last_pred.mouth_bbox:
                        x1, y1, x2, y2 = last_pred.mouth_bbox
                        cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)
                    label = f"{last_pred.predicted_class}"
                    if last_pred.smoothed_probs:
                        label += f" (P_yawn={last_pred.smoothed_probs.Yawning:.2f})"
                    cv2.putText(bgr, label, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
                    if last_pred.is_alert_active:
                        cv2.putText(bgr, "ALERT: YAWNING", (16, 76), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3, cv2.LINE_AA)

                writer.write(bgr)
                idx += 1

                if total_frames > 0 and idx % max(1, total_frames // 10) == 0:
                    job.progress = min(95, int(10 + 85 * (idx / total_frames)))
                    self.storage.update_job(job)

            writer.release()
            duration_s = round(idx / fps, 3)
            events = state_machine.extract_events(dt_s=step / fps)
            total_yawn_dur = round(sum(e.duration_s for e in events), 3)

            job.state = "completed"
            job.progress = 100
            job.summary = VideoSummary(
                duration_s=duration_s,
                fps=round(fps, 2),
                total_frames_analyzed=analyzed,
                yawn_count=len(events),
                total_yawn_duration_s=total_yawn_dur,
                yawn_events=events,
            )
            job.annotated_video_url = f"/api/v1/videos/jobs/{job_id}/artifact"
            self.storage.update_job(job)
        except Exception as exc:
            logger.exception("Video analysis job %s failed", job_id)
            job.state = "failed"
            job.error = str(exc)
            self.storage.update_job(job)
        finally:
            cap.release()
