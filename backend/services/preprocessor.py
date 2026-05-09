"""
preprocessor.py — Text cleaning, normalization, and keyword extraction.

Steps:
1. Lowercase + strip
2. Remove special characters (keep Indian legal terms)
3. Expand common abbreviations
4. Extract crime-relevant keywords
5. Return cleaned text + token info
"""

import re
from typing import List, Tuple


# ── Abbreviation expansion map ─────────────────────────────────────────
ABBREVIATIONS = {
    r"\bipc\b": "indian penal code",
    r"\bfir\b": "first information report",
    r"\bss\b": "section",
    r"\bsec\b": "section",
    r"\bpw\b": "prosecution witness",
    r"\bdw\b": "defence witness",
    r"\bhc\b": "high court",
    r"\bsc\b": "supreme court",
}

# ── Legal keyword lexicon ──────────────────────────────────────────────
# Used for keyword attribution / explainability
CRIME_KEYWORDS = {
    # Violence
    "murder", "kill", "killed", "stab", "stabbed", "shoot", "shot",
    "attack", "attacked", "assault", "beat", "beaten", "punch", "kick",
    "hurt", "injury", "wound", "fracture", "blood", "weapon", "knife",
    "rod", "iron rod", "gun", "firearm", "hit", "strike",
    # Property crimes
    "steal", "stolen", "theft", "rob", "robbery", "snatch", "snatched",
    "burglary", "break", "broke", "loot", "looted", "dacoity", "pickpocket",
    "chain snatch", "jewellery", "cash", "valuables", "money",
    # Sexual crimes
    "rape", "assault", "molest", "harass", "touch", "obscene", "lewd",
    "stalking", "follow", "followed", "consent", "without consent",
    # Intimidation
    "threaten", "threatened", "threat", "intimidate", "warn", "coerce",
    "blackmail", "ransom", "demand",
    # Confinement / Kidnap
    "kidnap", "kidnapped", "abduct", "abducted", "confine", "confined",
    "restrain", "locked", "captive", "held",
    # Fraud
    "cheat", "fraud", "deceive", "deceived", "false", "impersonate",
    "fake", "scam", "misrepresent",
    # Domestic
    "dowry", "cruelty", "domestic", "wife", "husband", "in-laws",
    "torture",
    # Trespass
    "trespass", "break in", "unauthorized", "enter", "entered",
}

# Noise words to remove
STOPWORDS = {
    "the", "a", "an", "is", "was", "were", "are", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can",
    "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "and", "or", "but", "not", "this", "that", "his", "her",
    "their", "its", "our", "your", "my", "he", "she", "they",
    "it", "we", "who", "which", "when", "where", "how", "what",
    "as", "if", "then", "so", "while", "after", "before",
}


class TextPreprocessor:
    """
    Cleans FIR text and extracts crime-relevant features.
    Usage:
        preprocessor = TextPreprocessor()
        result = preprocessor.process("FIR text here")
    """

    def clean(self, text: str) -> str:
        """Full cleaning pipeline."""
        # 1. Lowercase
        text = text.lower().strip()
        # 2. Expand abbreviations
        for pattern, replacement in ABBREVIATIONS.items():
            text = re.sub(pattern, replacement, text)
        # 3. Remove URLs and email addresses
        text = re.sub(r"http\S+|www\.\S+|\S+@\S+", " ", text)
        # 4. Remove excessive punctuation but keep sentence boundaries
        text = re.sub(r"[^\w\s\.\,\!\?]", " ", text)
        # 5. Collapse multiple spaces/newlines
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def tokenize(self, text: str) -> List[str]:
        """Simple whitespace tokenizer; removes stop words and short tokens."""
        tokens = text.split()
        tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
        return tokens

    def extract_keywords(self, text: str) -> List[str]:
        """
        Find crime-relevant keywords present in the text.
        Returns matched keywords sorted by length (longer = more specific).
        """
        text_lower = text.lower()
        found = []
        # Check multi-word phrases first (longer = more specific)
        sorted_keywords = sorted(CRIME_KEYWORDS, key=len, reverse=True)
        for kw in sorted_keywords:
            if kw in text_lower and kw not in found:
                found.append(kw)
        return found[:15]  # cap at 15

    def process(self, raw_text: str) -> Tuple[str, List[str], List[str]]:
        """
        Main entry point.
        Returns: (cleaned_text, tokens, keywords_found)
        """
        cleaned = self.clean(raw_text)
        tokens  = self.tokenize(cleaned)
        keywords = self.extract_keywords(cleaned)
        return cleaned, tokens, keywords