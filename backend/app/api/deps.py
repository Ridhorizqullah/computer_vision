from dataclasses import dataclass
from fastapi import Request
from app.adapters.local_storage import LocalDiskJobStorageAdapter
from app.adapters.mediapipe_landmark import MediaPipeFaceMeshAdapter
from app.adapters.onnx_inference import OnnxInferenceAdapter
from app.config import Settings
from app.domain.ports import InferenceEnginePort, JobStoragePort, LandmarkExtractorPort
from app.services.benchmark_service import BenchmarkService
from app.services.video_analysis_service import VideoAnalysisService


@dataclass
class AppContainer:
    settings: Settings
    extractor: LandmarkExtractorPort
    engine: InferenceEnginePort
    storage: JobStoragePort
    video_service: VideoAnalysisService
    benchmark_service: BenchmarkService


def build_container(settings: Settings) -> AppContainer:
    extractor = MediaPipeFaceMeshAdapter()
    engine = OnnxInferenceAdapter(
        bundle_dir=settings.model_bundle_dir,
        allow_demo_fallback=settings.allow_demo_fallback,
    )
    storage = LocalDiskJobStorageAdapter(
        base_dir=settings.storage_dir,
        ttl_seconds=settings.job_ttl_seconds,
    )
    video_service = VideoAnalysisService(extractor=extractor, engine=engine, storage=storage)
    benchmark_service = BenchmarkService(csv_path=settings.benchmark_csv_path)
    return AppContainer(
        settings=settings,
        extractor=extractor,
        engine=engine,
        storage=storage,
        video_service=video_service,
        benchmark_service=benchmark_service,
    )


def get_container(request: Request) -> AppContainer:
    return request.app.state.container
