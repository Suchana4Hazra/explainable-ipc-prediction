"""
punishment.py — Retrieves punishments from the IPC knowledge base.

Punishments are NEVER predicted by ML — always retrieved from the
static legal database. This is safer and legally accurate.
"""

import json
from pathlib import Path
from typing import List, Dict, Any

DATA_DIR = Path(__file__).parent.parent / "data"


class PunishmentRetriever:
    """
    Looks up punishment for a list of IPC sections from the knowledge base.

    Usage:
        retriever = PunishmentRetriever()
        punishments = retriever.get_punishments(["392", "506"])
    """

    def __init__(self):
        with open(DATA_DIR / "ipc_sections.json") as f:
            sections = json.load(f)
        self._db: Dict[str, Dict] = {s["section"]: s for s in sections}

    def get_punishments(self, sections: List[str]) -> List[Dict[str, Any]]:
        """
        Returns punishment info for each section.
        Sections not in the DB are skipped with a note.
        """
        results = []
        for sec in sections:
            if sec in self._db:
                s = self._db[sec]
                results.append({
                    "section":       sec,
                    "title":         s["title"],
                    "punishment":    s["punishment"],
                    "severity":      s.get("severity", "medium"),
                    "bailable":      s.get("bailable", True),
                    "cognizable":    s.get("cognizable", True),
                    "bns_equivalent": s.get("bns_equivalent", ""),
                })
            else:
                results.append({
                    "section":    sec,
                    "title":      "Section details unavailable",
                    "punishment": "Please refer to the official IPC/BNS text.",
                    "severity":   "unknown",
                    "bailable":   None,
                    "cognizable": None,
                    "bns_equivalent": "",
                })
        return results

    def get_section_info(self, section: str) -> Dict[str, Any]:
        """Return full info for a single IPC section."""
        return self._db.get(section, {})

    def get_all_sections(self) -> List[str]:
        """Return all section numbers in the knowledge base."""
        return list(self._db.keys())