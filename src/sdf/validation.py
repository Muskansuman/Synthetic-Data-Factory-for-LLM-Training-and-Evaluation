"""Schema, structural, grounding and relevance checks.

None of these checks read the generator's ground-truth fault labels.
"""
from __future__ import annotations

import re

from pydantic import ValidationError
from sklearn.feature_extraction.text import TfidfVectorizer

from .planning import title_tokens
from .schemas import Example
from .sources import INSUFFICIENT, SourceDocument

MAX_INPUT_CHARS = 400
MAX_OUTPUT_CHARS = 600
_NUM = re.compile(r"\$?\d[\d,]*")
_WORD = re.compile(r"[A-Za-z][A-Za-z\-']*")


def schema_check(raw: dict) -> tuple[Example | None, str | None]:
    try:
        return Example.model_validate(raw), None
    except ValidationError as e:
        first = e.errors()[0]
        return None, f"{'.'.join(map(str, first['loc']))}: {first['type']}"


def structural_check(ex: Example, docs: dict[str, SourceDocument]) -> list[str]:
    errs = []
    if not ex.output.strip():
        errs.append("empty_output")
    elif not ex.output.rstrip().endswith((".", "?", "!")):
        errs.append("truncated_output")
    if len(ex.input) > MAX_INPUT_CHARS:
        errs.append("input_too_long")
    if len(ex.output) > MAX_OUTPUT_CHARS:
        errs.append("output_too_long")
    for sid in ex.source_ids:
        d = docs.get(sid)
        if d is None:
            errs.append(f"unknown_source:{sid}")
        elif ex.source_versions.get(sid) != d.version:
            errs.append(f"source_version_mismatch:{sid}")
    for eid in ex.evidence_ids:
        if not any(docs[s].sentence(eid) for s in ex.source_ids if s in docs):
            errs.append(f"unknown_evidence:{eid}")
    if ex.answerable and not ex.evidence_ids:
        errs.append("answerable_without_evidence")
    return errs


def salient_spans(text: str, exclude: set[str]) -> set[str]:
    """Numbers/amounts and capitalised words that are not sentence-initial or in the title."""
    spans = {m.group().rstrip(",") for m in _NUM.finditer(text)}
    words = _WORD.findall(text)
    for i, w in enumerate(words):
        if i == 0 or w in ("According",):
            continue
        if w[0].isupper() and w.lower() not in exclude:
            spans.add(w)
    return spans


def grounding_check(ex: Example, docs: dict[str, SourceDocument]) -> tuple[str, list[str]]:
    if not ex.answerable:
        ok = ex.output.strip() == INSUFFICIENT and not ex.evidence_ids
        return ("not_applicable" if ok else "fail"), ([] if ok else ["unanswerable_contract"])
    d = docs[ex.source_ids[0]]
    ev_text = " ".join(d.sentence(e).text for e in ex.evidence_ids if d.sentence(e))
    ev_tokens = set(_NUM.findall(ev_text)) | {t.rstrip(",") for t in _NUM.findall(ev_text)} | set(_WORD.findall(ev_text))
    unsupported = sorted(s for s in salient_spans(ex.output, title_tokens(d)) if s not in ev_tokens)
    return ("fail" if unsupported else "pass"), unsupported


class RelevanceChecker:
    """Lexical question->evidence relevance: is the cited sentence the best match in its document?

    A cheap stand-in for a model-assisted relevance judge; calibrated against
    (simulated) human review in the quality report.
    """

    def __init__(self, docs: dict[str, SourceDocument], margin: float = 0.0):
        self.docs, self.margin = docs, margin
        corpus = [s.text for d in docs.values() for s in d.sentences]
        self.vec = TfidfVectorizer(sublinear_tf=True, stop_words="english").fit(corpus)

    def check(self, ex: Example) -> tuple[str, float | None]:
        if not ex.answerable or not ex.evidence_ids:
            return "not_applicable", None
        d = self.docs[ex.source_ids[0]]
        sents = d.sentences
        q = re.sub(re.escape(d.title), " ", ex.input, flags=re.I)   # title is context, not content
        m = self.vec.transform([q] + [s.text for s in sents])
        sims = (m[1:] @ m[0].T).toarray().ravel()
        ev_idx = [i for i, s in enumerate(sents) if s.evidence_id in ex.evidence_ids]
        best_ev = max(sims[i] for i in ev_idx)
        others = [sims[i] for i in range(len(sents)) if i not in ev_idx]
        margin = float(best_ev - (max(others) if others else 0.0))
        return ("pass" if margin > self.margin else "uncertain"), round(margin, 4)
