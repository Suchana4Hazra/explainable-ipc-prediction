"""
health.py — Health check and service status endpoint.
"""

from fastapi import APIRouter
from ..models.schemas import HealthResponse
from ..config import LLM_PROVIDER, LLM_MODEL, EMBEDDING_MODEL
from pathlib import Path
import sys

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health():
    data_dir = Path(__file__).parent.parent / "data"

    def check(path): return "ready" if path.exists() else "missing"

    try:
        import faiss
        faiss_status = "ready"
    except ImportError:
        faiss_status = "faiss-cpu not installed (numpy fallback active)"

    try:
        import sentence_transformers
        st_status = "ready"
    except ImportError:
        st_status = "not installed (TF-IDF fallback active)"

    return HealthResponse(
        status="ok",
        services={
            "faiss":       faiss_status,
            "embeddings":  st_status,
            "llm":         f"{LLM_PROVIDER} ({LLM_MODEL})",
            "ipc_index":   check(data_dir / "faiss_ipc.index"),
            "cases_index": check(data_dir / "faiss_cases.index"),
        },
        models_loaded={
            "ipc_knowledge_base": (data_dir / "ipc_sections.json").exists(),
            "sample_firs":        (data_dir / "sample_firs.json").exists(),
            "trained_classifier": (data_dir / "classifier.joblib").exists(),
            "faiss_ipc_index":    (data_dir / "faiss_ipc.index").exists(),
            "faiss_cases_index":  (data_dir / "faiss_cases.index").exists(),
        }
    )
