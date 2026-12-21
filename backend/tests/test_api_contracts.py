import cv2
import numpy as np
from fastapi.testclient import TestClient
from app.adapters.local_storage import LocalDiskJobStorageAdapter
from app.api.deps import AppContainer
from app.config import Settings
from app.main import create_app
from app.services.benchmark_service import BenchmarkService
from app.services.video_analysis_service import VideoAnalysisService
from tests.fakes import FakeInferenceEngine, FakeLandmarkExtractor


def _make_test_client(tmp_path) -> TestClient:
    settings = Settings(
        app_env="test",
        cors_origins=["http://localhost:3000"],
        model_bundle_dir=str(tmp_path / "bundle"),
        storage_dir=str(tmp_path / "storage"),
        benchmark_csv_path="",
        max_upload_bytes=10 * 1024 * 1024,
        job_ttl_seconds=3600,
        allow_demo_fallback=True,
        upload_rate_limit_per_min=5,
    )
    extractor = FakeLandmarkExtractor()
    engine = FakeInferenceEngine(yawn_prob=0.85)
    storage = LocalDiskJobStorageAdapter(base_dir=settings.storage_dir)
    container = AppContainer(
        settings=settings,
        extractor=extractor,
        engine=engine,
        storage=storage,
        video_service=VideoAnalysisService(extractor, engine, storage),
        benchmark_service=BenchmarkService(""),
    )
    app = create_app(settings=settings, container_override=container)
    return TestClient(app)


def test_health_endpoint(tmp_path):
    client = _make_test_client(tmp_path)
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "success"
    assert body["data"]["model_name"] == "FusionLiteNet"


def test_upload_rejects_invalid_extension(tmp_path):
    client = _make_test_client(tmp_path)
    res = client.post(
        "/api/v1/videos/analyze",
        files={"file": ("malware.exe", b"dummy", "application/octet-stream")},
    )
    assert res.status_code == 400
    body = res.json()
    assert body["status"] == "error"
    assert body["errors"][0]["field"] == "file"


def test_upload_rejects_spoofed_mp4_header(tmp_path):
    client = _make_test_client(tmp_path)
    res = client.post(
        "/api/v1/videos/analyze",
        files={"file": ("fake.mp4", b"not_a_real_mp4_payload_12345", "video/mp4")},
    )
    assert res.status_code == 400
    body = res.json()
    assert body["status"] == "error"
    assert body["message"] == "Invalid video signature"


def test_ws_stream_inference(tmp_path):
    client = _make_test_client(tmp_path)
    dummy = np.zeros((120, 160, 3), dtype=np.uint8)
    ok_enc, buf = cv2.imencode(".jpg", dummy)
    assert ok_enc

    with client.websocket_connect("/api/v1/ws/stream") as ws:
        ws.send_bytes(buf.tobytes())
        msg = ws.receive_json()
        assert msg["status"] == "success"
        assert msg["data"]["face_detected"] is True
        # Single frame (< min_sustained_s) does not trigger Yawning alert immediately
        assert msg["data"]["predicted_class"] == "Talking"
        assert msg["data"]["is_alert_active"] is False


def test_inference_service_multi_face():
    from app.domain.contracts import GeomFeatures, LandmarkResult
    from app.services.inference_service import InferenceService

    class _TwoFaceExtractor:
        def extract(self, rgb_frame):
            return self.extract_all(rgb_frame)[0]

        def extract_all(self, rgb_frame):
            crop = np.zeros((112, 112, 3), dtype=np.uint8)
            return [
                LandmarkResult(
                    face_detected=True,
                    mouth_crop_rgb=crop,
                    geom_features=GeomFeatures(mar_inner=0.1, mar_outer=0.2, mouth_box_ratio=0.3),
                    mouth_bbox=[10, 10, 50, 50],
                ),
                LandmarkResult(
                    face_detected=True,
                    mouth_crop_rgb=crop,
                    geom_features=GeomFeatures(mar_inner=0.6, mar_outer=0.7, mouth_box_ratio=0.8),
                    mouth_bbox=[100, 10, 140, 50],
                ),
            ]

    svc = InferenceService(_TwoFaceExtractor(), FakeInferenceEngine(yawn_prob=0.8))
    res = svc.process_frame(np.zeros((120, 160, 3), dtype=np.uint8), timestamp_s=0.0)
    assert res.face_detected is True
    assert res.faces is not None and len(res.faces) == 2
    assert res.faces[0].face_index == 1
    assert res.faces[1].face_index == 2
