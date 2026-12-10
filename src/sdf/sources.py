"""Approved source corpus: building, loading and validating source documents.

The corpus is a set of *fictional* internal policy documents for an invented
company ("Northwind Fictional Co."). Every fact sentence states exactly one
attribute value, which makes grounding checkable. Some documents also contain a
*superseded* sentence (an old value for the same attribute), which acts as a
built-in distractor for hard questions.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

COMPANY = "Northwind Fictional Co."

TOPICS = [
    "Data Retention Policy", "Travel Expense Policy", "Procurement Policy",
    "Information Security Policy", "Remote Work Policy", "Vendor Onboarding Policy",
    "Gift and Hospitality Policy", "Incident Response Policy", "Asset Disposal Policy",
    "Petty Cash Policy", "Customer Data Policy", "Training Records Policy",
    "Contract Management Policy", "Equipment Loan Policy", "Payroll Adjustments Policy",
    "Health and Safety Policy", "Records Archiving Policy", "Software Licensing Policy",
    "Corporate Card Policy", "Visitor Access Policy", "Overtime Policy",
    "Charitable Donations Policy", "Fleet Vehicle Policy", "Conflict of Interest Policy",
]

# attribute -> (value pool, current-fact templates, superseded template, answer frame)
ATTRIBUTES: dict[str, dict] = {
    "retention": {
        "values": ["3 years", "5 years", "7 years", "10 years", "2 years", "6 years"],
        "templates": ["Records covered by this policy are retained for {v}.",
                      "All related files must be kept for {v} before secure deletion."],
        "superseded": "Before the 2024 revision, records were retained for {v}.",
        "answer": "records are retained for {v}",
    },
    "approver": {
        "values": ["Finance Director", "Head of Operations", "Chief Risk Officer",
                   "Regional Manager", "Legal Counsel", "IT Security Lead"],
        "templates": ["Requests under this policy must be approved by the {v}.",
                      "Final sign-off on each request rests with the {v}."],
        "superseded": "Previously, approvals were handled by the {v}.",
        "answer": "requests must be approved by the {v}",
    },
    "review_cycle": {
        "values": ["6 months", "12 months", "18 months", "24 months", "3 months", "9 months"],
        "templates": ["This policy is reviewed every {v}.",
                      "The policy owner revisits this document every {v}."],
        "superseded": "The original version was reviewed every {v}.",
        "answer": "the policy is reviewed every {v}",
    },
    "notice_deadline": {
        "values": ["24 hours", "48 hours", "72 hours", "5 business days", "96 hours", "10 days"],
        "templates": ["Incidents must be reported within {v} of discovery.",
                      "Any breach of this policy has to be escalated within {v}."],
        "superseded": "Until last year, the reporting window was {v}.",
        "answer": "incidents must be reported within {v}",
    },
    "owner": {
        "values": ["Compliance team", "People Operations team", "Procurement team",
                   "Data Governance team", "Facilities team", "Treasury team"],
        "templates": ["This policy is owned and maintained by the {v}.",
                      "Questions about this policy should go to the {v}, which owns it."],
        "superseded": "The policy was formerly maintained by the {v}.",
        "answer": "the policy is owned by the {v}",
    },
    "storage": {
        "values": ["Archive Vault system", "DocuStore platform", "SharePoint records library",
                   "LedgerBox system", "FileSafe server", "RecordHub portal"],
        "templates": ["Supporting documents are stored in the {v}.",
                      "All evidence must be uploaded to the {v}."],
        "superseded": "Older documents were kept in the {v}.",
        "answer": "supporting documents are stored in the {v}",
    },
    "limit": {
        "values": ["$500", "$1,000", "$2,500", "$5,000", "$250", "$10,000"],
        "templates": ["The maximum amount permitted without additional approval is {v}.",
                      "Individual transactions are capped at {v}."],
        "superseded": "The cap used to be {v}.",
        "answer": "the maximum amount without additional approval is {v}",
    },
    "exceptions": {
        "values": ["General Counsel", "Chief Executive Officer", "Audit Committee",
                   "Chief Financial Officer", "Board Secretary", "Chief Operating Officer"],
        "templates": ["Exceptions require written approval from the {v}.",
                      "Any deviation from this policy must be authorised in writing by the {v}."],
        "superseded": "Exceptions were once granted by the {v}.",
        "answer": "exceptions require written approval from the {v}",
    },
}

BOILERPLATE = [
    f"This document applies to all employees and contractors of {COMPANY}",
    "Managers are responsible for communicating this policy to their teams.",
    "Failure to follow this policy may result in disciplinary action.",
    "This policy should be read alongside the Code of Conduct.",
]

INSUFFICIENT = "The supplied document does not contain this information."


class Sentence(BaseModel):
    evidence_id: str
    text: str
    attribute: str | None = None      # None for boilerplate
    value: str | None = None
    current: bool = True              # False for superseded facts


class SourceDocument(BaseModel):
    doc_id: str
    version: str = "v1"
    title: str
    license: str = "internal-fictional-cc0"
    approved_for: list[str] = Field(default_factory=lambda: ["sft", "eval"])
    sentences: list[Sentence]

    @field_validator("sentences")
    @classmethod
    def _non_empty(cls, v):
        if not v:
            raise ValueError("document has no sentences")
        return v

    def facts(self) -> dict[str, Sentence]:
        return {s.attribute: s for s in self.sentences if s.attribute and s.current}

    def superseded(self) -> dict[str, Sentence]:
        return {s.attribute: s for s in self.sentences if s.attribute and not s.current}

    def sentence(self, evidence_id: str) -> Sentence | None:
        return next((s for s in self.sentences if s.evidence_id == evidence_id), None)


def build_corpus(seed: int = 7, attrs_per_doc: int = 6) -> list[SourceDocument]:
    rng = random.Random(seed)
    docs = []
    for i, topic in enumerate(TOPICS):
        doc_id = f"policy_{i + 1:02d}"
        attrs = rng.sample(sorted(ATTRIBUTES), attrs_per_doc)
        raw: list[tuple[str, str | None, str | None, bool]] = []
        for a in attrs:
            spec = ATTRIBUTES[a]
            v = rng.choice(spec["values"])
            raw.append((rng.choice(spec["templates"]).format(v=v), a, v, True))
        for a in rng.sample(attrs, rng.choice([1, 2])):
            spec = ATTRIBUTES[a]
            cur = next(r[2] for r in raw if r[1] == a)
            old = rng.choice([x for x in spec["values"] if x != cur])
            raw.append((spec["superseded"].format(v=old), a, old, False))
        for b in rng.sample(BOILERPLATE, 2):
            raw.append((b if b.endswith(".") else b + ".", None, None, True))
        rng.shuffle(raw)
        sents = [Sentence(evidence_id=f"{doc_id}_s{j:02d}", text=t, attribute=a, value=v, current=c)
                 for j, (t, a, v, c) in enumerate(raw)]
        docs.append(SourceDocument(doc_id=doc_id, title=topic, sentences=sents))
    return docs


def save_corpus(docs: list[SourceDocument], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(d.model_dump_json() + "\n")


def load_corpus(path: Path) -> dict[str, SourceDocument]:
    docs = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = SourceDocument.model_validate_json(line)
                docs[d.doc_id] = d
    return docs


def validate_sources(path: Path) -> dict:
    """Validate a source JSONL file; returns a report instead of raising."""
    report = {"path": str(path), "documents": 0, "errors": []}
    seen = set()
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                d = SourceDocument.model_validate(json.loads(line))
            except Exception as e:  # noqa: BLE001 - report every bad line
                report["errors"].append({"line": n, "error": str(e)[:300]})
                continue
            if d.doc_id in seen:
                report["errors"].append({"line": n, "error": f"duplicate doc_id {d.doc_id}"})
            seen.add(d.doc_id)
            ids = [s.evidence_id for s in d.sentences]
            if len(ids) != len(set(ids)):
                report["errors"].append({"line": n, "error": "duplicate evidence ids"})
            report["documents"] += 1
    report["valid"] = not report["errors"]
    return report


def doc_text(doc: SourceDocument) -> str:
    return " ".join(s.text for s in doc.sentences)
