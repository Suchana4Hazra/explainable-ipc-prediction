"""
train_classifier.py — Train TF-IDF + Logistic Regression multi-label classifier

Run with:
    python -m backend.train_classifier
"""

import json
import sys
from pathlib import Path
from loguru import logger

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.services.predictor import TFIDFLogisticPredictor
from backend.config import SAMPLE_FIRS_PATH

def main():
    logger.info("=" * 60)
    logger.info("Training IPC Classifier")
    logger.info("=" * 60)
    
    # Load training data
    logger.info(f"Loading FIRs from {SAMPLE_FIRS_PATH}...")
    with open(SAMPLE_FIRS_PATH) as f:
        cases = json.load(f)
    
    fir_texts = [c["narrative"] for c in cases]
    ipc_labels = [c["ipc_sections"] for c in cases]
    
    logger.info(f"Loaded {len(cases)} FIRs")
    logger.info(f"Sample FIR: {fir_texts[0][:100]}...")
    logger.info(f"Labels: {ipc_labels[0]}")
    
    # Train classifier
    logger.info("\nTraining classifier...")
    predictor = TFIDFLogisticPredictor()
    predictor.train(fir_texts, ipc_labels)
    
    # Save
    logger.info("Saving trained classifier...")
    predictor.save()
    
    logger.info("=" * 60)
    logger.info("✓ Classifier trained successfully!")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()
