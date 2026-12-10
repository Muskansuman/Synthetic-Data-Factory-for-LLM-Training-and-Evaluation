"""Task and coverage planning with explicit, deterministic difficulty definitions.

Difficulty is *not* self-assigned by the generator:

* hard   - the document also contains a superseded value for the same attribute
           (a same-type distractor the answer must avoid);
* easy   - no distractor, and the question shares >= 2 content words with the
           evidence sentence;
* medium - no distractor, and lexical overlap < 2 (paraphrased question).
"""
from __future__ import annotations

import random
import re

from .sources import SourceDocument

STOP = set("""a an the of to in for on by and or is are be must under per with from this that
what who whom whose which how when where why do does did can i we our my it its any all
according each into about at as was were has have had there their if""".split())

_TOKEN = re.compile(r"[A-Za-z0-9$][A-Za-z0-9$,']*")


def content_tokens(text: str, exclude: set[str] | None = None) -> set[str]:
    toks = {t.lower().strip(",'") for t in _TOKEN.findall(text)}
    toks = {t for t in toks if t and t not in STOP}
    return toks - (exclude or set())


def title_tokens(doc: SourceDocument) -> set[str]:
    return content_tokens(doc.title)


def difficulty_of(doc: SourceDocument, attribute: str, question: str) -> str:
    if attribute in doc.superseded():
        return "hard"
    ev = doc.facts()[attribute].text
    overlap = content_tokens(question, title_tokens(doc)) & content_tokens(ev)
    return "easy" if len(overlap) >= 2 else "medium"


def build_plan(docs: list[SourceDocument], templates: dict[str, list[str]], target: int,
               distribution: dict[str, float], unanswerable_rate: float, seed: int) -> list[dict]:
    """Sample (doc, attribute, template) slots to hit a difficulty distribution.

    Sampling is without replacement inside each difficulty bucket. If a bucket
    has fewer unique slots than requested, the plan is capped and the shortfall
    is recorded in ``build_plan.last_shortfall`` (surfaced in the coverage report)
    rather than padded with repeats.
    """
    rng = random.Random(seed)
    buckets: dict[str, list[dict]] = {"easy": [], "medium": [], "hard": []}
    for d in docs:
        for a in d.facts():
            for ti, tpl in enumerate(templates[a]):
                q = tpl.format(t=f"the {d.title}")
                buckets[difficulty_of(d, a, q)].append(
                    {"doc_id": d.doc_id, "attribute": a, "template_idx": ti, "answerable": True})
    n_unans = round(target * unanswerable_rate)
    plan = []
    shortfall = {}
    for level, frac in distribution.items():
        k = round((target - n_unans) * frac)
        take = min(k, len(buckets[level]))
        shortfall[level] = {"requested": k, "available_unique": len(buckets[level]), "planned": take}
        plan += [dict(s, difficulty=level) for s in rng.sample(buckets[level], take)]
    build_plan.last_shortfall = shortfall
    all_attrs = sorted(templates)
    for _ in range(n_unans):
        d = rng.choice(docs)
        missing = [a for a in all_attrs if a not in d.facts()]
        a = rng.choice(missing)
        plan.append({"doc_id": d.doc_id, "attribute": a, "answerable": False, "difficulty": "medium",
                     "template_idx": rng.randrange(len(templates[a]))})
    rng.shuffle(plan)
    return plan


def bucket_sizes(docs: list[SourceDocument], templates: dict[str, list[str]]) -> dict[str, int]:
    out = {"easy": 0, "medium": 0, "hard": 0}
    for d in docs:
        for a in d.facts():
            for tpl in templates[a]:
                out[difficulty_of(d, a, tpl.format(t=f"the {d.title}"))] += 1
    return out
