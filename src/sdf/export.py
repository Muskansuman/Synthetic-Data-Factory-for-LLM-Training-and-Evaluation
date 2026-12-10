"""Exports: SFT chat format, preference pairs, hard negatives, Parquet."""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

from .schemas import Example, PreferencePair
from .sources import ATTRIBUTES, SourceDocument, doc_text

SYSTEM = "Answer the question using only the supplied policy document. If the document does not contain the answer, say so."


def to_sft(ex: Example, docs: dict[str, SourceDocument]) -> dict:
    d = docs[ex.source_ids[0]]
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Document: {d.title}\n{doc_text(d)}\n\nQuestion: {ex.input}"},
            {"role": "assistant", "content": ex.output},
        ],
        "metadata": {"example_id": ex.example_id, "source_ids": ex.source_ids,
                     "evidence_ids": ex.evidence_ids, "difficulty": ex.difficulty,
                     "capability": ex.capability, "dataset_version": ex.dataset_version},
    }


def preference_pairs(examples: list[Example], docs: dict[str, SourceDocument], seed: int) -> list[PreferencePair]:
    """Build contrastive pairs from accepted answerable examples, with an explicit reason."""
    rng = random.Random(seed)
    pairs = []
    for ex in examples:
        if not ex.answerable:
            continue
        d = docs[ex.source_ids[0]]
        a = ex.capability
        fact = d.facts()[a]
        old = d.superseded().get(a)
        prefix = f"According to the {d.title}, "
        if old is not None:
            rejected = prefix + ATTRIBUTES[a]["answer"].format(v=old.value) + "."
            kind, why = "superseded_fact", "The rejected answer uses a superseded value that the document says no longer applies."
        elif rng.random() < 0.7:
            present = {s.value for s in d.sentences if s.value}
            v = rng.choice([x for x in ATTRIBUTES[a]["values"] if x not in present])
            rejected = prefix + ATTRIBUTES[a]["answer"].format(v=v) + "."
            kind, why = "unsupported_claim", "The rejected answer states a value not supported by the document."
        else:
            rejected = ATTRIBUTES[a]["answer"].format(v=fact.value).capitalize() + "."
            kind, why = "missing_constraint", "The rejected answer omits the required attribution to the source document."
        pairs.append(PreferencePair(pair_id=f"pref_{len(pairs):06d}", prompt=ex.input, chosen=ex.output,
                                    rejected=rejected, preference_reason=why, rejection_type=kind,
                                    source_ids=ex.source_ids, evidence_ids=ex.evidence_ids,
                                    derived_from=ex.example_id))
    return pairs


def hard_negatives(examples: list[Example], docs: dict[str, SourceDocument]) -> list[dict]:
    """Retrieval hard negatives: same-document passages that do not answer the question."""
    out = []
    for ex in examples:
        if not ex.answerable:
            continue
        d = docs[ex.source_ids[0]]
        a = ex.capability
        negs = []
        old = d.superseded().get(a)
        if old:
            negs.append({"evidence_id": old.evidence_id, "reason": "superseded value for the same attribute"})
        for s in d.sentences:
            if s.attribute and s.attribute != a and s.current:
                negs.append({"evidence_id": s.evidence_id, "reason": f"related policy fact ({s.attribute}) that does not answer the question"})
        out.append({"example_id": ex.example_id, "query": ex.input, "positive": ex.evidence_ids,
                    "hard_negatives": negs[:3]})
    return out


def to_parquet(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.json_normalize(rows).to_parquet(path, index=False)
