"""
main.py — FastAPI application entry point.

Start with:
    uvicorn main:app --reload --port 8000

API docs available at:
    http://localhost:8000/docs
    http://localhost:8000/redoc
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from .config import HOST, PORT
from .routers.predict import router as predict_router
from .routers.health  import router as health_router


# ── App setup ──────────────────────────────────────────────────────────

app = FastAPI(
    title="IPC FIR Prediction API",
    description=(
        "Explainable Multi-Label IPC Prediction from FIR Narratives "
        "using Retrieval-Augmented Legal Language Models."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS (allow frontend dev server)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(predict_router)
app.include_router(health_router)


@app.on_event("startup")
async def startup():
    logger.info("IPC Predictor API starting up...")
    logger.info("Visit http://localhost:8000/docs for interactive API documentation.")


@app.get("/")
async def root():
    return {
        "service":  "IPC FIR Prediction API",
        "version":  "1.0.0",
        "docs":     "/docs",
        "health":   "/health",
        "predict":  "POST /predict",
    }


if __name__ == "__main__":
    import uvicorn

    backend_dir = Path(__file__).resolve().parent
    project_dir = backend_dir.parent

    uvicorn.run(
        "backend.main:app",
        host=HOST,
        port=PORT,
        reload=True,
        reload_dirs=[str(backend_dir), str(project_dir / "frontend")],
        reload_excludes=[
            str(project_dir / "venv"),
            str(project_dir / ".dist"),
            str(project_dir / "node_modules"),
            "__pycache__",
            "*.pyc",
        ],
    )
