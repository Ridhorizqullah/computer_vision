from fastapi import APIRouter, Depends
from app.api.deps import AppContainer, get_container
from app.domain.contracts import ok

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check(container: AppContainer = Depends(get_container)):
    return ok(data=container.engine.metadata, message="Service healthy")
