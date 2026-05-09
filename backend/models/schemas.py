"""
schemas.py — Pydantic models for all API request/response types.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any


# ── Request Models ─────────────────────────────────────────────────────

class FIRRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=5000,
                      description="FIR narrative or complaint text")
    top_k: Optional[int] = Field(5, ge=1, le=20,
                                 description="Number of similar cases to retrieve")
    threshold: Optional[float] = Field(None, ge=0.1, le=0.99,
                                       description="Prediction confidence threshold")
    include_explanation: Optional[bool] = Field(True,
                                                 description="Whether to generate LLM explanation")

    class Config:
        json_schema_extra = {
            "example": {
                "text": "A man forcefully snatched a gold chain from a woman and threatened her with a knife.",
                "top_k": 5,
                "threshold": 0.4,
                "include_explanation": True
            }
        }


class ExplainRequest(BaseModel):
    fir_text: str
    predicted_sections: List[str]
    retrieved_sections: List[Dict[str, Any]]
    similar_cases: List[Dict[str, Any]]


# ── Response Models ────────────────────────────────────────────────────

class TokenInfo(BaseModel):
    original_length: int
    cleaned_length: int
    tokens: List[str]
    keywords_found: List[str]


class EmbeddingInfo(BaseModel):
    model: str
    dimension: int
    preview: List[float]   # first 8 values for display


class RetrievedSection(BaseModel):
    section: str
    title: str
    description: str
    similarity_score: float
    keywords: List[str]
    bailable: bool
    cognizable: bool


class SimilarCase(BaseModel):
    case_id: str
    narrative_snippet: str
    ipc_sections: List[str]
    court: str
    year: int
    similarity_score: float
    outcome: str


class IPCPrediction(BaseModel):
    section: str
    title: str
    confidence: float
    predicted: bool          # True if confidence > threshold
    severity: str            # low | medium | high | extreme
    bailable: bool
    cognizable: bool


class PunishmentEntry(BaseModel):
    section: str
    title: str
    punishment: str
    severity: str
    bns_equivalent: str


class ExplanationOutput(BaseModel):
    full_text: str
    per_section: Dict[str, str]   # section → reasoning
    keywords_highlighted: List[str]
    supporting_cases: List[str]
    llm_model_used: str


class EvaluationMetrics(BaseModel):
    precision: float
    recall: float
    f1_score: float
    hamming_loss: float
    note: str = "Estimated from knowledge-base similarity; train on LeSICiN for real metrics"


class PredictResponse(BaseModel):
    # Pipeline steps (in order)
    preprocessing:   TokenInfo
    embedding:       EmbeddingInfo
    retrieved_sections: List[RetrievedSection]
    similar_cases:   List[SimilarCase]
    predictions:     List[IPCPrediction]
    explanation:     Optional[ExplanationOutput]
    punishments:     List[PunishmentEntry]
    metrics:         EvaluationMetrics

    # Summary
    top_sections:    List[str]
    confidence_summary: str


class HealthResponse(BaseModel):
    status: str
    services: Dict[str, str]
    models_loaded: Dict[str, bool]