from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from app.api.deps import AppContainer, build_container
from app.api.v1 import routes_benchmarks, routes_health, routes_videos, routes_ws
from app.config import Settings, load_settings
from app.domain.contracts import err, ok


def create_app(
    settings: Optional[Settings] = None,
    container_override: Optional[AppContainer] = None,
) -> FastAPI:
    cfg = settings or load_settings()
    is_prod = cfg.app_env.lower() == "production"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if container_override is not None:
            app.state.container = container_override
        else:
            app.state.container = build_container(cfg)
        yield

    app = FastAPI(
        title="Driver Yawning Detection API",
        version="1.0.0",
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
        lifespan=lifespan,
    )

    if container_override is not None:
        app.state.container = container_override

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_: Request, exc: RequestValidationError):
        errors = [
            {"field": ".".join(str(x) for x in e.get("loc", [])), "reason": e.get("msg", "Invalid value")}
            for e in exc.errors()
        ]
        return JSONResponse(status_code=422, content=err("Validation error", errors))

    app.include_router(routes_health.router, prefix="/api/v1")
    app.include_router(routes_ws.router, prefix="/api/v1")
    app.include_router(routes_videos.router, prefix="/api/v1")
    app.include_router(routes_benchmarks.router, prefix="/api/v1")

    @app.get("/")
    def root():
        return ok(
            data={"health": "/api/v1/health"},
            message="Driver Yawning Detection API",
        )

    return app


app = create_app()
