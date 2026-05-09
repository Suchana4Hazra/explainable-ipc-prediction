"""
explainer.py — Generates legal reasoning using an LLM (RAG-grounded).

Supports four providers (set LLM_PROVIDER in .env):
  1. "anthropic"  → Claude (recommended for quality)
  2. "ollama"     → Local Mistral/Llama (free, private)
  3. "huggingface"→ Hosted Hugging Face Inference API
  4. "mock"       → Rule-based explanation (no API key needed)

The explanation is RAG-grounded — the LLM only reasons about sections
that were retrieved + predicted, reducing hallucination risk.
"""

import re
from typing import List, Dict, Any
from loguru import logger

from ..config import (
    LLM_PROVIDER, LLM_MODEL,
    ANTHROPIC_API_KEY,
    HUGGINGFACE_API_KEY,
    HUGGINGFACE_PROVIDER,
    OLLAMA_BASE_URL, OLLAMA_MODEL, LLM_MAX_TOKENS, LLM_TIMEOUT_SECONDS
)


# ── Prompt builder ─────────────────────────────────────────────────────

def build_prompt(
    fir_text: str,
    retrieved_sections: List[Dict],
    similar_cases: List[Dict],
    predicted_sections: List[str],
) -> str:
    """
    Builds the RAG prompt sent to the LLM.
    Keeps it focused to prevent hallucination.
    """
    sections_text = "\n".join([
        f"- IPC {s['section']} ({s.get('title','')}: {s.get('description','')[:120]})"
        for s in retrieved_sections[:5]
    ])

    cases_text = "\n".join([
        f"- {c.get('court','Court')}, {c.get('year','')}: "
        f"{c.get('narrative_snippet', c.get('narrative',''))[:100]} "
        f"[Sections: {', '.join(c.get('ipc_sections', []))}]"
        for c in similar_cases[:3]
    ])

    predicted_text = ", ".join([f"IPC {s}" for s in predicted_sections])

    return f"""You are an expert Indian criminal law assistant helping understand FIR cases.

FIR NARRATIVE:
\"\"\"{fir_text}\"\"\"

RETRIEVED IPC SECTIONS (from legal knowledge base):
{sections_text}

SIMILAR PRECEDENT CASES:
{cases_text}

PREDICTED SECTIONS: {predicted_text}

TASK: Explain in clear, simple language why each predicted IPC section applies to this FIR.
For each section:
1. State which facts from the FIR satisfy the legal ingredients
2. Reference any similar precedent case if relevant
3. Note if the section may or may not apply with a brief reason

Write in 3-4 short paragraphs. Be factual and grounded — only reference what is in the FIR.
Do NOT invent facts. If a section may not clearly apply, say so honestly.

IMPORTANT: End with a brief note on what evidence would strengthen the case.
"""


def build_chat_messages(prompt: str) -> List[Dict[str, str]]:
    """
    Converts the prompt into chat-style messages for API providers that
    support chat completions.
    """
    return [
        {
            "role": "system",
            "content": (
                "You are an expert Indian criminal law assistant. "
                "Stay grounded in the FIR and retrieved legal context. "
                "Do not invent facts."
            ),
        },
        {"role": "user", "content": prompt},
    ]


# ── Provider classes ───────────────────────────────────────────────────

class AnthropicExplainer:
    """Uses Claude API."""

    def __init__(self):
        if not ANTHROPIC_API_KEY:
            raise ValueError("ANTHROPIC_API_KEY not set in .env")
        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        except ImportError:
            raise RuntimeError("anthropic package not installed.")

    def explain(self, prompt: str) -> str:
        message = self._client.messages.create(
            model=LLM_MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}]
        )
        return message.content[0].text


class OllamaExplainer:
    """Uses local Ollama (Mistral / Llama)."""

    def __init__(self):
        try:
            import ollama
            self._client = ollama.Client(host=OLLAMA_BASE_URL)
        except ImportError:
            raise RuntimeError("ollama package not installed. Run: pip install ollama")

    def explain(self, prompt: str) -> str:
        response = self._client.generate(model=OLLAMA_MODEL, prompt=prompt)
        return response["response"]


class HuggingFaceExplainer:
    """Uses the hosted Hugging Face Inference API."""

    def __init__(self):
        if not HUGGINGFACE_API_KEY:
            raise ValueError("HUGGINGFACE_API_KEY not set in .env")
        try:
            from huggingface_hub import InferenceClient
            from huggingface_hub.errors import HfHubHTTPError

            self._http_error_cls = HfHubHTTPError
            self._client = InferenceClient(
                api_key=HUGGINGFACE_API_KEY,
                provider=HUGGINGFACE_PROVIDER,
                timeout=LLM_TIMEOUT_SECONDS,
            )
        except ImportError:
            raise RuntimeError(
                "huggingface_hub package not installed. Run: pip install huggingface_hub"
            )

    def explain(self, prompt: str) -> str:
        try:
            response = self._client.chat_completion(
                model=LLM_MODEL,
                messages=build_chat_messages(prompt),
                max_tokens=LLM_MAX_TOKENS,
                temperature=0.2,
            )
            return response.choices[0].message.content.strip()
        except self._http_error_cls as exc:
            message = str(exc)
            if "403 Forbidden" in message and "Inference Providers" in message:
                raise RuntimeError(
                    "Hugging Face token lacks Inference Providers permission for the "
                    f"selected model/provider ({LLM_MODEL} via {HUGGINGFACE_PROVIDER}). "
                    "Update the token scopes, use a supported serverless model, "
                    "or switch LLM_PROVIDER to mock/ollama."
                ) from exc
            raise


class MockExplainer:
    """
    Rule-based explanation generator.
    No API key needed. Good for development/demo.
    Generates plausible explanations from retrieved section descriptions.
    """

    def explain(self, prompt: str) -> str:
        # Extract FIR text from prompt
        fir_match = re.search(r'"""(.*?)"""', prompt, re.DOTALL)
        fir_text  = fir_match.group(1).strip() if fir_match else ""

        # Extract predicted sections
        pred_match = re.search(r"PREDICTED SECTIONS: (.+)", prompt)
        predicted  = pred_match.group(1).strip() if pred_match else ""

        # Extract section names from the retrieved sections part
        sections_part = re.findall(r"IPC (\w+) \(([^:]+): ([^)]+)\)", prompt)

        explanation_parts = []
        for sec, title, desc in sections_part[:3]:
            explanation_parts.append(
                f"**IPC {sec} ({title.strip()})** is attracted in this case because the "
                f"narrative describes conduct that directly satisfies its essential ingredients. "
                f"{desc.strip()[:150]}. "
                f"The facts stated in the FIR — particularly the manner of the offense — "
                f"align with how courts have interpreted this provision."
            )

        if not explanation_parts:
            explanation_parts = [
                f"The FIR narrative contains facts that potentially attract {predicted}. "
                f"The circumstances described match the legal ingredients of the predicted sections."
            ]

        explanation_parts.append(
            "**Note on evidence:** To strengthen this case, it would be important to "
            "collect witness statements, medical reports (if any injuries), CCTV footage "
            "from the scene, and any documentary evidence such as property records or "
            "communication records. The investigating officer should record these at the earliest."
        )

        return "\n\n".join(explanation_parts)


# ── Per-section parser ─────────────────────────────────────────────────

def parse_per_section(full_text: str, predicted_sections: List[str]) -> Dict[str, str]:
    """
    Attempt to split the explanation into per-section paragraphs.
    Falls back to assigning the full text to all sections.
    """
    per_section: Dict[str, str] = {}
    paragraphs = [p.strip() for p in full_text.split("\n\n") if p.strip()]

    for sec in predicted_sections:
        # Find a paragraph that mentions this section
        for para in paragraphs:
            if sec in para or f"IPC {sec}" in para:
                per_section[sec] = para
                break
        if sec not in per_section and paragraphs:
            per_section[sec] = paragraphs[0]  # fallback

    return per_section


# ── Main explainer service ─────────────────────────────────────────────

class ExplainerService:
    """
    Orchestrates prompt building, LLM call, and response parsing.

    Usage:
        explainer = ExplainerService()
        result = explainer.explain(fir_text, retrieved_sections, similar_cases, predicted)
    """

    def __init__(self):
        self._provider = None
        self._model_name = LLM_PROVIDER
        self._fallback = MockExplainer()

        if LLM_PROVIDER == "anthropic":
            try:
                self._provider = AnthropicExplainer()
                self._model_name = LLM_MODEL
                logger.info("Using Anthropic Claude for explanations.")
            except Exception as e:
                logger.warning(f"Anthropic init failed ({e}), falling back to mock.")
        elif LLM_PROVIDER == "ollama":
            try:
                self._provider = OllamaExplainer()
                self._model_name = f"ollama:{OLLAMA_MODEL}"
                logger.info(f"Using Ollama ({OLLAMA_MODEL}) for explanations.")
            except Exception as e:
                logger.warning(f"Ollama init failed ({e}), falling back to mock.")
        elif LLM_PROVIDER == "huggingface":
            try:
                self._provider = HuggingFaceExplainer()
                self._model_name = f"huggingface:{LLM_MODEL}@{HUGGINGFACE_PROVIDER}"
                logger.info(
                    "Using Hugging Face Inference API "
                    f"({LLM_MODEL} via {HUGGINGFACE_PROVIDER}) for explanations."
                )
            except Exception as e:
                logger.warning(f"Hugging Face init failed ({e}), falling back to mock.")

        if self._provider is None:
            self._provider = self._fallback
            self._model_name = "mock"
            logger.info("Using mock (rule-based) explainer.")

    def explain(
        self,
        fir_text: str,
        retrieved_sections: List[Dict],
        similar_cases: List[Dict],
        predicted_sections: List[str],
    ) -> Dict[str, Any]:
        """
        Generate explanation and return structured result.

        Returns:
            {
              full_text: str,
              per_section: {section: explanation},
              keywords_highlighted: List[str],
              supporting_cases: List[str],
              llm_model_used: str
            }
        """
        if not predicted_sections:
            return {
                "full_text": "No IPC sections were predicted above the threshold.",
                "per_section": {},
                "keywords_highlighted": [],
                "supporting_cases": [],
                "llm_model_used": self._model_name,
            }

        prompt = build_prompt(
            fir_text, retrieved_sections, similar_cases, predicted_sections
        )

        model_used = self._model_name
        try:
            full_text = self._provider.explain(prompt)
        except Exception as exc:
            logger.warning(
                "Explanation provider failed; falling back to mock. "
                f"provider={self._model_name} error={exc}"
            )
            full_text = self._fallback.explain(prompt)
            model_used = "mock-fallback"

        per_section = parse_per_section(full_text, predicted_sections)

        # Extract keywords highlighted (words from fir that appear in the explanation)
        fir_words = set(fir_text.lower().split())
        explanation_words = set(full_text.lower().split())
        keywords = [w for w in fir_words & explanation_words if len(w) > 4][:10]

        # Extract supporting case references
        supporting = [
            f"{c.get('court','')}, {c.get('year','')}"
            for c in similar_cases[:3]
            if c.get("similarity_score", 0) > 0.5
        ]

        return {
            "full_text":            full_text,
            "per_section":          per_section,
            "keywords_highlighted": keywords,
            "supporting_cases":     supporting,
            "llm_model_used":       model_used,
        }
