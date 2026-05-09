"""
build_index.py — Builds FAISS vector indexes from IPC and FIR data.

Run once before starting the API:
    python backend/data/build_index.py
    or
    python -m backend.data.build_index

Creates:
    faiss_ipc.index / faiss_ipc_meta.json
    faiss_cases.index / faiss_cases_meta.json
    (+ .npy fallback files if faiss is unavailable)
"""

import json
import sys
import numpy as np
from pathlib import Path

# Add parent to path (for direct script execution)
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    # Try relative import (when run as module)
    from ..services.embedder import Embedder
except (ImportError, ValueError):
    # Fallback to absolute import (when run as script)
    from backend.services.embedder import Embedder

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("faiss-cpu not found — saving .npy fallback vectors instead.")

DATA_DIR = Path(__file__).parent


def build_ipc_index(embedder: Embedder):
    """Build index from ipc_sections.json."""
    print("Building IPC sections index...")

    with open(DATA_DIR / "ipc_sections.json") as f:
        sections = json.load(f)

    # Build rich text for each section (section + title + description + keywords)
    texts = []
    for s in sections:
        combined = (
            f"IPC {s['section']} {s['title']}. "
            f"{s['description']} "
            f"Keywords: {', '.join(s['keywords'])}"
        )
        texts.append(combined)

    print(f"  Embedding {len(texts)} IPC sections...")
    vectors = embedder.embed_batch(texts)

    if FAISS_AVAILABLE:
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)   # Inner product (cosine on normalized vecs)
        index.add(vectors)
        faiss.write_index(index, str(DATA_DIR / "faiss_ipc.index"))
        print(f"  Saved faiss_ipc.index ({index.ntotal} vectors, dim={dim})")
    else:
        np.save(str(DATA_DIR / "faiss_ipc.npy"), vectors)
        print(f"  Saved faiss_ipc.npy ({vectors.shape})")

    with open(DATA_DIR / "faiss_ipc_meta.json", "w") as f:
        json.dump(sections, f, indent=2)

    print("  IPC index done.")


def build_cases_index(embedder: Embedder):
    """Build index from sample_firs.json."""
    print("Building FIR cases index...")

    with open(DATA_DIR / "sample_firs.json") as f:
        cases = json.load(f)

    texts = [c["narrative"] for c in cases]

    print(f"  Embedding {len(texts)} FIR cases...")
    vectors = embedder.embed_batch(texts)

    if FAISS_AVAILABLE:
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)
        faiss.write_index(index, str(DATA_DIR / "faiss_cases.index"))
        print(f"  Saved faiss_cases.index ({index.ntotal} vectors, dim={dim})")
    else:
        np.save(str(DATA_DIR / "faiss_cases.npy"), vectors)
        print(f"  Saved faiss_cases.npy ({vectors.shape})")

    with open(DATA_DIR / "faiss_cases_meta.json", "w") as f:
        json.dump(cases, f, indent=2)

    print("  Cases index done.")


if __name__ == "__main__":
    print("=" * 50)
    print("Building FAISS indexes for IPC Predictor")
    print("=" * 50)

    embedder = Embedder()
    build_ipc_index(embedder)
    build_cases_index(embedder)

    print("\nAll indexes built successfully!")
    print("You can now start the API: uvicorn main:app --reload")