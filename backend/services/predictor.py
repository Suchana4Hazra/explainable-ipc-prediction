"""
predictor.py — Multi-label IPC section classifier.

Two modes (set CLASSIFIER_MODEL in .env):
─────────────────────────────────────────
1. "tfidf-lr"   → TF-IDF + Logistic Regression (One-vs-Rest)
                  Fast to train, good baseline.
                  Train with: python data/build_index.py (auto-trains)

2. "legal-bert" → Fine-tuned Legal-BERT with sigmoid output head
                  Better quality; requires GPU for training.
                  Set after fine-tuning on LeSICiN dataset.

3. "keyword"    → Zero-shot keyword matching fallback (always available)
                  No training needed; used when no model is trained yet.

All modes produce the same output: List[IPCPrediction] with confidence scores.
"""

import json
import re
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple
from loguru import logger

from ..config import (
    CLASSIFIER_MODEL, PREDICTION_THRESHOLD,
    CLASSIFIER_PATH, LABEL_ENCODER_PATH, VECTORIZER_PATH,
    DATA_DIR
)


class KeywordPredictor:
    """
    Zero-shot IPC predictor using keyword matching.
    Works immediately with no training data.
    Confidence is based on keyword overlap ratio.
    """

    def __init__(self):
        with open(DATA_DIR / "ipc_sections.json") as f:
            self.sections = json.load(f)

    def predict(
        self, text: str, threshold: float = PREDICTION_THRESHOLD
    ) -> List[Dict[str, Any]]:
        text_lower = text.lower()
        results = []

        for sec in self.sections:
            keywords = sec["keywords"]
            if not keywords:
                continue

            # Count how many keywords appear in the text
            hits = [kw for kw in keywords if kw in text_lower]
            if not hits:
                continue

            # Confidence = hits / total keywords, scaled 0.4–0.95
            raw_score = len(hits) / len(keywords)
            confidence = 0.40 + raw_score * 0.55
            confidence = min(0.95, round(confidence, 3))

            results.append({
                "section":    sec["section"],
                "title":      sec["title"],
                "confidence": confidence,
                "predicted":  confidence >= threshold,
                "severity":   sec.get("severity", "medium"),
                "bailable":   sec.get("bailable", True),
                "cognizable": sec.get("cognizable", True),
                "keywords_hit": hits,
            })

        # Sort by confidence descending
        results.sort(key=lambda x: x["confidence"], reverse=True)

        # Return top predictions above threshold + a few below
        predicted = [r for r in results if r["predicted"]]
        below     = [r for r in results if not r["predicted"]][:3]
        return predicted + below


class TFIDFLogisticPredictor:
    """
    TF-IDF + One-vs-Rest Logistic Regression multi-label classifier.

    Train on LeSICiN dataset:
      from services.predictor import TFIDFLogisticPredictor
      predictor = TFIDFLogisticPredictor()
      predictor.train(fir_texts, ipc_label_lists)
      predictor.save()

    Then load at runtime:
      predictor.load()
    """

    def __init__(self):
        self._vectorizer = None
        self._classifier = None
        self._label_classes: List[str] = []
        self._trained = False

    def train(self, texts: List[str], labels: List[List[str]]):
        """
        Train the classifier.

        Args:
            texts:  List of FIR narrative strings
            labels: List of IPC section lists, e.g. [["379","506"], ["392"]]
        """
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.multiclass import OneVsRestClassifier
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import MultiLabelBinarizer
        except ImportError:
            raise RuntimeError("scikit-learn required. Run: pip install scikit-learn")

        logger.info(f"Training TF-IDF LR on {len(texts)} samples...")

        # Encode labels
        self._mlb = MultiLabelBinarizer()
        y = self._mlb.fit_transform(labels)
        self._label_classes = list(self._mlb.classes_)

        # Vectorize
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=20000,
            sublinear_tf=True,
            min_df=2
        )
        X = self._vectorizer.fit_transform(texts)

        # Train
        self._classifier = OneVsRestClassifier(
            LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs"),
            n_jobs=-1
        )
        self._classifier.fit(X, y)
        self._trained = True
        logger.info("Training complete.")

    def save(self):
        """Persist the trained model to disk."""
        import joblib
        joblib.dump(self._vectorizer, VECTORIZER_PATH)
        joblib.dump(self._classifier, CLASSIFIER_PATH)
        joblib.dump({"classes": self._label_classes,
                     "mlb": self._mlb}, LABEL_ENCODER_PATH)
        logger.info(f"Model saved to {DATA_DIR}")

    def load(self) -> bool:
        """Load a trained model. Returns False if no model exists."""
        import joblib
        if not CLASSIFIER_PATH.exists():
            return False
        self._vectorizer  = joblib.load(VECTORIZER_PATH)
        self._classifier  = joblib.load(CLASSIFIER_PATH)
        encoder           = joblib.load(LABEL_ENCODER_PATH)
        self._label_classes = encoder["classes"]
        self._mlb         = encoder["mlb"]
        self._trained     = True
        logger.info("Trained TF-IDF model loaded.")
        return True

    def predict(
        self, text: str, threshold: float = PREDICTION_THRESHOLD
    ) -> List[Dict[str, Any]]:
        if not self._trained:
            raise RuntimeError("Model not trained. Call .train() or .load() first.")

        X = self._vectorizer.transform([text])
        # Get probability for each label
        proba_matrix = np.array([
            estimator.predict_proba(X)[0][1]
            for estimator in self._classifier.estimators_
        ])

        # Load section metadata for enrichment
        with open(DATA_DIR / "ipc_sections.json") as f:
            meta = {s["section"]: s for s in json.load(f)}

        results = []
        for label, prob in zip(self._label_classes, proba_matrix):
            sec_meta = meta.get(label, {})
            results.append({
                "section":    label,
                "title":      sec_meta.get("title", ""),
                "confidence": round(float(prob), 3),
                "predicted":  float(prob) >= threshold,
                "severity":   sec_meta.get("severity", "medium"),
                "bailable":   sec_meta.get("bailable", True),
                "cognizable": sec_meta.get("cognizable", True),
            })

        results.sort(key=lambda x: x["confidence"], reverse=True)
        return results


class LegalBERTPredictor:
    """
    Fine-tuned Legal-BERT with sigmoid multi-label head.

    After fine-tuning (see notebooks/02_train_classifier.ipynb):
        predictor = LegalBERTPredictor()
        predictor.load("path/to/fine-tuned-model")

    Architecture:
        Legal-BERT encoder → mean pooling → Linear(768, num_labels) → Sigmoid
    """

    def __init__(self, model_path: str = "nlpaueb/legal-bert-base-uncased"):
        self._model_path = model_path
        self._model      = None
        self._tokenizer  = None
        self._label_classes: List[str] = []

    def load(self, checkpoint_path: str):
        """Load fine-tuned model from a saved checkpoint."""
        try:
            import torch
            from transformers import AutoTokenizer, AutoModel
        except ImportError:
            raise RuntimeError("transformers and torch required.")

        logger.info(f"Loading Legal-BERT from: {checkpoint_path}")
        self._tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
        self._model     = LegalBERTClassifier.from_pretrained(checkpoint_path)
        self._model.eval()

        meta_path = Path(checkpoint_path) / "label_classes.json"
        if meta_path.exists():
            with open(meta_path) as f:
                self._label_classes = json.load(f)

    def predict(
        self, text: str, threshold: float = PREDICTION_THRESHOLD
    ) -> List[Dict[str, Any]]:
        import torch
        if self._model is None:
            raise RuntimeError("Model not loaded. Call .load() first.")

        inputs = self._tokenizer(
            text, return_tensors="pt",
            truncation=True, max_length=512, padding=True
        )
        with torch.no_grad():
            logits = self._model(**inputs).logits
            probs  = torch.sigmoid(logits)[0].numpy()

        with open(DATA_DIR / "ipc_sections.json") as f:
            meta = {s["section"]: s for s in json.load(f)}

        results = []
        for label, prob in zip(self._label_classes, probs):
            sec_meta = meta.get(label, {})
            results.append({
                "section":    label,
                "title":      sec_meta.get("title", ""),
                "confidence": round(float(prob), 3),
                "predicted":  float(prob) >= threshold,
                "severity":   sec_meta.get("severity", "medium"),
                "bailable":   sec_meta.get("bailable", True),
                "cognizable": sec_meta.get("cognizable", True),
            })

        results.sort(key=lambda x: x["confidence"], reverse=True)
        return results


# ── Factory function ───────────────────────────────────────────────────

def get_predictor():
    """
    Returns the right predictor based on CLASSIFIER_MODEL env var.
    Falls back gracefully:
      legal-bert → tfidf-lr (if not trained) → keyword
    """
    mode = CLASSIFIER_MODEL.lower()

    if mode == "legal-bert":
        p = LegalBERTPredictor()
        try:
            p.load(str(DATA_DIR / "legal_bert_finetuned"))
            return p
        except Exception as e:
            logger.warning(f"Legal-BERT load failed ({e}), trying TF-IDF.")

    if mode in ("legal-bert", "tfidf-lr"):
        p = TFIDFLogisticPredictor()
        if p.load():
            return p
        logger.warning("No trained TF-IDF model found, using keyword predictor.")

    logger.info("Using keyword-based predictor (zero-shot).")
    return KeywordPredictor()