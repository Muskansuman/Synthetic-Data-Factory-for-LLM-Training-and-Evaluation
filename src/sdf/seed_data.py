"""Stand-ins for *real* data in the controlled experiment.

No human-annotated dataset exists for the fictional corpus, so two separately
authored question pools play the roles of:

* ``REAL_TEMPLATES``  - a small "human-written" seed training set (phrased
  differently from the generator's templates);
* ``GOLDEN_TEMPLATES`` - a held-out golden test set with a third, disjoint set
  of phrasings, never shown to the generator or to training.

Both are authored by hand and are disjoint from configs/prompts/grounded-qa-v1.yaml.
They are a simulation of real data, and results must be read with that in mind.
"""
from __future__ import annotations

import random

from .planning import difficulty_of
from .sources import ATTRIBUTES, SourceDocument

REAL_TEMPLATES = {
    "retention": ["How many years do we have to keep records for the {t}?",
                  "When can we delete files covered by the {t}?",
                  "What's the record retention rule in the {t}?"],
    "approver": ["Who signs off on requests for the {t}?",
                 "Who do I need approval from under the {t}?",
                 "Which person approves things under the {t}?"],
    "review_cycle": ["How regularly does the {t} get reviewed?",
                     "When is the {t} looked at again?",
                     "What's the review frequency for the {t}?"],
    "notice_deadline": ["How fast do I need to report a problem under the {t}?",
                        "What's the deadline to escalate a breach of the {t}?",
                        "By when must incidents be flagged per the {t}?"],
    "owner": ["Which group is in charge of the {t}?",
              "Who should I contact with questions on the {t}?",
              "Which department looks after the {t}?"],
    "storage": ["Where do I save paperwork for the {t}?",
                "Where should evidence go for the {t}?",
                "Which repository is used for the {t} documents?"],
    "limit": ["How much can I spend before needing more approval under the {t}?",
              "What's the dollar limit in the {t}?",
              "Is there a maximum amount in the {t}?"],
    "exceptions": ["Who can make an exception to the {t}?",
                   "If I need to deviate from the {t}, who approves it?",
                   "Who okays exceptions to the {t}?"],
}

GOLDEN_TEMPLATES = {
    "retention": ["What is the required record-keeping duration in the {t}?",
                  "How long must documentation be preserved under the {t}?",
                  "After how much time may records under the {t} be destroyed?"],
    "approver": ["Which role has authority to approve requests per the {t}?",
                 "Who authorizes requests made under the {t}?",
                 "Who is responsible for approving submissions under the {t}?"],
    "review_cycle": ["On what schedule is the {t} re-examined?",
                     "How many months pass between reviews of the {t}?",
                     "How periodically is the {t} updated or reviewed?"],
    "notice_deadline": ["What notification timeframe applies to incidents under the {t}?",
                        "How long do staff have to report a violation of the {t}?",
                        "What is the time limit for reporting breaches of the {t}?"],
    "owner": ["Which team is accountable for the {t}?",
              "Who maintains and owns the {t}?",
              "What team has ownership of the {t}?"],
    "storage": ["In which location must supporting files for the {t} be stored?",
                "Where is evidence filed under the {t}?",
                "Which platform houses documentation required by the {t}?"],
    "limit": ["What is the upper monetary threshold defined in the {t}?",
              "What amount triggers additional approval under the {t}?",
              "What is the most that can be spent per transaction under the {t}?"],
    "exceptions": ["Which role must authorize departures from the {t} in writing?",
                   "Who has power to waive requirements of the {t}?",
                   "Who approves non-standard cases under the {t}?"],
}


def _item(doc: SourceDocument, attr: str, q: str, prefix: str) -> dict:
    fact = doc.facts()[attr]
    q = q.format(t=f"the {doc.title}")
    return {
        "input": q,
        "output": f"According to the {doc.title}, " + ATTRIBUTES[attr]["answer"].format(v=fact.value) + ".",
        "source_ids": [doc.doc_id],
        "evidence_ids": [fact.evidence_id],
        "attribute": attr,
        "difficulty": difficulty_of(doc, attr, q),
        "origin": prefix,
    }


def real_seed_set(docs: list[SourceDocument], n: int = 60, seed: int = 11) -> list[dict]:
    rng = random.Random(seed)
    pool = [(d, a, q) for d in docs for a in d.facts() for q in REAL_TEMPLATES[a]]
    picks = rng.sample(pool, min(n, len(pool)))
    out = []
    for i, (d, a, q) in enumerate(picks):
        it = _item(d, a, q, "real_seed")
        it["example_id"] = f"real_{i:05d}"
        out.append(it)
    return out


def golden_test_set(docs: list[SourceDocument], seen_doc_ids: set[str]) -> list[dict]:
    out = []
    for d in docs:
        for a in sorted(d.facts()):
            for q in GOLDEN_TEMPLATES[a]:
                it = _item(d, a, q, "golden")
                it["example_id"] = f"golden_{len(out):05d}"
                it["doc_seen_in_training"] = d.doc_id in seen_doc_ids
                out.append(it)
    return out
