"""
config.py — Central configuration using environment variables.
All settings come from .env (loaded via python-dotenv).
"""

import os
from pathlib import Path
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

# Load backend-local overrides first, then let the project-root .env win.
# This keeps the IDE-visible root .env as the primary runtime config.
load_dotenv(BACKEND_DIR / ".env", override=False)
load_dotenv(PROJECT_ROOT / ".env", override=True)

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR = BACKEND_DIR
DATA_DIR = BASE_DIR / "data"

IPC_SECTIONS_PATH   = DATA_DIR / "ipc_sections.json"
SAMPLE_FIRS_PATH    = DATA_DIR / "sample_firs.json"
FAISS_IPC_INDEX     = DATA_DIR / "faiss_ipc.index"
FAISS_IPC_META      = DATA_DIR / "faiss_ipc_meta.json"
FAISS_CASES_INDEX   = DATA_DIR / "faiss_cases.index"
FAISS_CASES_META    = DATA_DIR / "faiss_cases_meta.json"
CLASSIFIER_PATH     = DATA_DIR / "classifier.joblib"
LABEL_ENCODER_PATH  = DATA_DIR / "label_encoder.joblib"
VECTORIZER_PATH     = DATA_DIR / "tfidf_vectorizer.joblib"

# ── Embedding ──────────────────────────────────────────────────────────
EMBEDDING_MODEL     = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DIM       = 384   # all-MiniLM-L6-v2 dimension

# ── Classifier ─────────────────────────────────────────────────────────
CLASSIFIER_MODEL    = os.getenv("CLASSIFIER_MODEL", "tfidf-lr")
PREDICTION_THRESHOLD = float(os.getenv("PREDICTION_THRESHOLD", "0.4"))

# ── Retrieval ──────────────────────────────────────────────────────────
TOP_K_RETRIEVAL     = int(os.getenv("TOP_K_RETRIEVAL", "5"))

# ── LLM ────────────────────────────────────────────────────────────────
LLM_PROVIDER         = os.getenv("LLM_PROVIDER", "mock")   # anthropic | ollama | huggingface | mock
LLM_MODEL            = os.getenv("LLM_MODEL", "claude-haiku-4-5-20251001")
ANTHROPIC_API_KEY    = os.getenv("ANTHROPIC_API_KEY", "")
HUGGINGFACE_API_KEY  = os.getenv("HUGGINGFACE_API_KEY", "")
HF_TOKEN             = os.getenv("HF_TOKEN", "")
HUGGINGFACE_PROVIDER = os.getenv("HUGGINGFACE_PROVIDER", "auto")
OLLAMA_BASE_URL      = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL         = os.getenv("OLLAMA_MODEL", "mistral")
LLM_MAX_TOKENS       = int(os.getenv("LLM_MAX_TOKENS", "220"))
LLM_TIMEOUT_SECONDS  = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
ALLOW_MOCK_FALLBACK  = os.getenv("ALLOW_MOCK_FALLBACK", "false").lower() == "true"

# ── Server ─────────────────────────────────────────────────────────────
HOST                = os.getenv("HOST", "0.0.0.0")
PORT                = int(os.getenv("PORT", "8000"))
