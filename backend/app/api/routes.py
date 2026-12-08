
from fastapi import APIRouter

from backend.app.core.config import settings


router = APIRouter()


@router.get("/")
def root():
    return {
        "project": settings.app_name,
        "version": settings.app_version,
        "status": "running",
    }


@router.get("/health")
def health_check():
    return {
        "status": "healthy",
        "environment": settings.environment,
    }
