"""
embedder.py — Generates dense vector embeddings using Sentence-BERT.

Model options (set EMBEDDING_MODEL in .env):
  - all-MiniLM-L6-v2          Fast, 384-dim, general purpose
  - all-mpnet-base-v2          Better quality, 768-dim
  - nlpaueb/legal-bert-base-uncased   Legal domain, 768-dim (recommended)
  - ai4bharat/indic-bert        For Hindi/regional language FIRs

Falls back to TF-IDF if sentence-transformers is not installed.
"""

import numpy as np
from typing import List, Union
from loguru import logger

try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False
    logger.warning("sentence-transformers not found. Using TF-IDF fallback.")

from ..config import EMBEDDING_MODEL, EMBEDDING_DIM


class Embedder:
    """
    Wraps Sentence-BERT for generating text embeddings.

    Usage:
        embedder = Embedder()
        vector = embedder.embed("FIR text here")          # shape: (384,)
        vectors = embedder.embed_batch(["text1", "text2"])# shape: (N, 384)
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.model_name = model_name
        self._model = None
        self._tfidf_fallback = None

    def _load(self):
        """Lazy-load model on first use (avoids slow startup)."""
        if self._model is not None:
            return
        if ST_AVAILABLE:
            logger.info(f"Loading Sentence-BERT: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
            logger.info("Sentence-BERT loaded.")
        else:
            logger.info("Loading TF-IDF fallback embedder.")
            self._load_tfidf_fallback()

    def _load_tfidf_fallback(self):
        """
        Fallback: TF-IDF + SVD to simulate embeddings when
        sentence-transformers is not available.
        Embeddings won't be semantic, but the pipeline runs.
        """
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        import json, pathlib

        # Load sample FIRs to fit the vectorizer
        path = pathlib.Path(__file__).parent.parent / "data" / "sample_firs.json"
        with open(path) as f:
            firs = json.load(f)
        texts = [d["narrative"] for d in firs]

        self._tfidf = TfidfVectorizer(max_features=5000)
        tfidf_matrix = self._tfidf.fit_transform(texts)
        
        # Ensure n_components doesn't exceed n_features
        n_features = tfidf_matrix.shape[1]
        n_components = min(EMBEDDING_DIM, max(1, n_features - 1))
        
        self._svd   = TruncatedSVD(n_components=n_components)
        self._svd.fit(tfidf_matrix)
        self._tfidf_fallback = True
        logger.info(f"TF-IDF fallback embedder ready ({n_components}-dim).")

    def embed(self, text: str) -> np.ndarray:
        """Embed a single text. Returns shape (dim,)."""
        self._load()
        if ST_AVAILABLE and self._model:
            vec = self._model.encode(text, convert_to_numpy=True,
                                     normalize_embeddings=True)
            return vec.astype(np.float32)
        else:
            tfidf_vec = self._tfidf.transform([text])
            vec = self._svd.transform(tfidf_vec)[0]
            norm = np.linalg.norm(vec)
            vec = (vec / norm if norm > 0 else vec).astype(np.float32)
            
            # Pad to EMBEDDING_DIM if needed
            if len(vec) < EMBEDDING_DIM:
                vec = np.pad(vec, (0, EMBEDDING_DIM - len(vec)), mode='constant')
            
            return vec

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Embed a list of texts. Returns shape (N, dim)."""
        self._load()
        if ST_AVAILABLE and self._model:
            vecs = self._model.encode(texts, convert_to_numpy=True,
                                      normalize_embeddings=True,
                                      batch_size=32, show_progress_bar=False)
            return vecs.astype(np.float32)
        else:
            tfidf_vecs = self._tfidf.transform(texts)
            vecs = self._svd.transform(tfidf_vecs)
            
            # Normalize
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = vecs / np.where(norms > 0, norms, 1)
            
            # Pad to EMBEDDING_DIM if needed
            if vecs.shape[1] < EMBEDDING_DIM:
                pad_width = ((0, 0), (0, EMBEDDING_DIM - vecs.shape[1]))
                vecs = np.pad(vecs, pad_width, mode='constant')
            
            return vecs.astype(np.float32)

    @property
    def dimension(self) -> int:
        self._load()
        if ST_AVAILABLE and self._model:
            return self._model.get_sentence_embedding_dimension()
        return EMBEDDING_DIM