from fastapi import FastAPI
from backend.app.api.conversations import router as conversations_router
from backend.app.api.routes import router
from backend.app.api.documents import router as documents_router
from backend.app.api.retrieval import router as retrieval_router
from backend.app.api.generation import router as generation_router
from backend.app.api.evaluation import router as evaluation_router
from backend.app.api.suggestions import router as suggestions_router

from backend.app.core.config import settings


app = FastAPI(
    title=settings.app_name,
    description="Agentic Knowledge and Workflow Copilot",
    version=settings.app_version,
)


app.include_router(router)
app.include_router(documents_router)
app.include_router(retrieval_router)
app.include_router(generation_router)
app.include_router(evaluation_router)
app.include_router(suggestions_router)
app.include_router(conversations_router)