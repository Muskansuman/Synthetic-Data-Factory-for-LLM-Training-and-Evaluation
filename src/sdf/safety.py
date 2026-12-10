"""PII / secret detection and redaction.

Findings record only the *type* of match, never the matched content, so logs and
reports do not copy sensitive strings.
"""
from __future__ import annotations

import re

PATTERNS: dict[str, re.Pattern] = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "phone": re.compile(r"(?<![\w$,])(?:\+?\d{1,2}[\s.-])?(?:\(\d{3}\)\s?|\d{3}[\s.-])?\d{3}[\s.-]\d{4}\b"),
    "us_ssn_like": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "card_number_like": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "api_key_like": re.compile(r"\b(?:sk|pk|rk)[-_](?:test|live)?[-_]?[A-Za-z0-9]{16,}\b|\bAKIA[0-9A-Z]{16}\b"),
}


def scan(text: str) -> list[str]:
    return sorted({name for name, p in PATTERNS.items() if p.search(text)})


def redact(text: str) -> tuple[str, list[str]]:
    found = []
    for name, p in PATTERNS.items():
        if p.search(text):
            found.append(name)
            text = p.sub(f"[REDACTED_{name.upper()}]", text)
    return text, sorted(found)
