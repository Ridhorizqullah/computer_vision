import os
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class Settings:
    """Application configuration loaded from environment variables."""

    app_env: str
    cors_origins: List[str]
    model_bundle_dir: str
    storage_dir: str
    benchmark_csv_path: str
    max_upload_bytes: int
    job_ttl_seconds: int
    allow_demo_fallback: bool
    upload_rate_limit_per_min: int


def load_settings() -> Settings:
    """Load runtime settings from environment variables with safe defaults."""
    raw_origins = os.getenv("CORS_ORIGINS", "http://localhost:3000")
    origins = [o.strip() for o in raw_origins.split(",") if o.strip()]
    max_mb = int(os.getenv("MAX_UPLOAD_MB", "200"))
    return Settings(
        app_env=os.getenv("APP_ENV", "development"),
        cors_origins=origins,
        model_bundle_dir=os.getenv("MODEL_BUNDLE_DIR", "./model_bundle"),
        storage_dir=os.getenv("STORAGE_DIR", "./storage"),
        benchmark_csv_path=os.getenv("BENCHMARK_CSV_PATH", ""),
        max_upload_bytes=max_mb * 1024 * 1024,
        job_ttl_seconds=int(os.getenv("JOB_TTL_SECONDS", "3600")),
        allow_demo_fallback=os.getenv("ALLOW_DEMO_FALLBACK", "true").lower() == "true",
        upload_rate_limit_per_min=int(os.getenv("UPLOAD_RATE_LIMIT_PER_MIN", "5")),
    )
