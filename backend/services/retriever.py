"""
retriever.py — FAISS-based vector similarity search.

Maintains two separate indexes:
  1. IPC sections index   — retrieve relevant legal definitions
  2. FIR cases index      — retrieve similar past cases / precedents

Index building is done in data/build_index.py.
At runtime this module loads the pre-built index + metadata.
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple
from loguru import logger

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("faiss-cpu not installed. Using cosine similarity fallback.")

from ..config import (
    FAISS_IPC_INDEX, FAISS_IPC_META,
    FAISS_CASES_INDEX, FAISS_CASES_META,
    TOP_K_RETRIEVAL
)


class FaissRetriever:
    """
    Wraps FAISS flat index for inner-product (cosine) search.
    Falls back to numpy cosine similarity if FAISS is unavailable.

    Usage:
        retriever = FaissRetriever()
        retriever.load()
        ipc_results    = retriever.retrieve_ipc_sections(query_vector, k=5)
        cases_results  = retriever.retrieve_similar_cases(query_vector, k=5)
    """

    def __init__(self):
        self._ipc_index    = None
        self._cases_index  = None
        self._ipc_meta:    List[Dict] = []
        self._cases_meta:  List[Dict] = []
        self._ipc_vecs:    np.ndarray = None   # fallback
        self._cases_vecs:  np.ndarray = None   # fallback

    # ── Index loading ──────────────────────────────────────────────────

    def load(self):
        """Load FAISS indexes and metadata from disk. Builds them if missing."""
        if not FAISS_IPC_INDEX.exists():
            logger.info("FAISS index not found — building now...")
            self._build_indexes()

        self._ipc_meta   = self._load_json(FAISS_IPC_META)
        self._cases_meta = self._load_json(FAISS_CASES_META)

        if FAISS_AVAILABLE:
            self._ipc_index   = faiss.read_index(str(FAISS_IPC_INDEX))
            self._cases_index = faiss.read_index(str(FAISS_CASES_INDEX))
            logger.info(f"FAISS indexes loaded: "
                        f"IPC={self._ipc_index.ntotal}, "
                        f"Cases={self._cases_index.ntotal}")
        else:
            # Load raw vectors for numpy fallback
            ipc_path   = FAISS_IPC_INDEX.with_suffix(".npy")
            cases_path = FAISS_CASES_INDEX.with_suffix(".npy")
            if ipc_path.exists():
                self._ipc_vecs   = np.load(str(ipc_path))
                self._cases_vecs = np.load(str(cases_path))

    def _build_indexes(self):
        """Trigger the index builder (used on first run)."""
        import subprocess, sys
        builder = Path(__file__).parent.parent / "data" / "build_index.py"
        result = subprocess.run([sys.executable, str(builder)], capture_output=True)
        if result.returncode != 0:
            logger.error(f"Index build failed: {result.stderr.decode()}")
        else:
            logger.info("Indexes built successfully.")

    @staticmethod
    def _load_json(path: Path) -> List[Dict]:
        if path.exists():
            with open(path) as f:
                return json.load(f)
        return []

    # ── Retrieval ──────────────────────────────────────────────────────

    def retrieve_ipc_sections(
        self, query_vec: np.ndarray, k: int = TOP_K_RETRIEVAL
    ) -> List[Dict[str, Any]]:
        """
        Find the top-k most relevant IPC sections for the query vector.
        Returns list of {section, title, description, similarity_score, ...}
        """
        if not self._ipc_meta:
            return []

        k = min(k, len(self._ipc_meta))
        scores, indices = self._search(query_vec, "ipc", k)

        results = []
        for score, idx in zip(scores, indices):
            if idx < 0 or idx >= len(self._ipc_meta):
                continue
            entry = dict(self._ipc_meta[idx])
            entry["similarity_score"] = float(round(score, 4))
            results.append(entry)
        return results

    def retrieve_similar_cases(
        self, query_vec: np.ndarray, k: int = TOP_K_RETRIEVAL
    ) -> List[Dict[str, Any]]:
        """
        Find the top-k most similar FIR cases for the query vector.
        Returns list of case dicts with similarity scores.
        """
        if not self._cases_meta:
            return []

        k = min(k, len(self._cases_meta))
        scores, indices = self._search(query_vec, "cases", k)

        results = []
        for score, idx in zip(scores, indices):
            if idx < 0 or idx >= len(self._cases_meta):
                continue
            entry = dict(self._cases_meta[idx])
            entry["similarity_score"] = float(round(score, 4))
            # Truncate narrative for snippet
            entry["narrative_snippet"] = entry.get("narrative", "")[:120] + "..."
            results.append(entry)
        return results

    def _search(
        self, query_vec: np.ndarray, index_name: str, k: int
    ) -> Tuple[List[float], List[int]]:
        """Inner search — uses FAISS if available, else numpy cosine."""
        q = query_vec.reshape(1, -1).astype(np.float32)

        if FAISS_AVAILABLE:
            index = self._ipc_index if index_name == "ipc" else self._cases_index
            if index is None:
                return [], []
            distances, indices = index.search(q, k)
            return distances[0].tolist(), indices[0].tolist()
        else:
            vecs = self._ipc_vecs if index_name == "ipc" else self._cases_vecs
            if vecs is None:
                return [], []
            # Cosine similarity (vectors are L2-normalized)
            sims = (vecs @ q.T).flatten()
            top_idx = np.argsort(sims)[::-1][:k]
            return sims[top_idx].tolist(), top_idx.tolist()