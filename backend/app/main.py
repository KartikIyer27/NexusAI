
from fastapi import FastAPI

app = FastAPI(
    title="NEXUS AI",
    description="Agentic Knowledge and Workflow Copilot",
    version="0.1.0",
)


@app.get("/")
def root():
    return {
        "project": "NEXUS AI",
        "message": "Agentic Knowledge and Workflow Copilot",
        "status": "running",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
    }
