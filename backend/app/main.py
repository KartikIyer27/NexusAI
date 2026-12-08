
from fastapi import FastAPI

from backend.app.api.routes import router
from backend.app.api.documents import router as documents_router
from backend.app.core.config import settings


app = FastAPI(
    title=settings.app_name,
    description="Agentic Knowledge and Workflow Copilot",
    version=settings.app_version,
)

app.include_router(router)
app.include_router(documents_router)
