from fastapi import APIRouter, Depends
from app.api.deps import AppContainer, get_container
from app.domain.contracts import ok

router = APIRouter(tags=["benchmarks"])


@router.get("/benchmarks")
def get_benchmarks(container: AppContainer = Depends(get_container)):
    return ok(data=container.benchmark_service.get_benchmarks())
