"""Record schemas (Pydantic). JSON Schema exports are written to schemas/."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Difficulty = Literal["easy", "medium", "hard"]


class GenerationInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model: str
    model_revision: str
    prompt_version: str
    temperature: float
    seed: int
    timestamp: str
    pipeline_version: str


class QualityInfo(BaseModel):
    schema_valid: bool = True
    structural_status: Literal["pass", "fail", "not_checked"] = "not_checked"
    structural_errors: list[str] = Field(default_factory=list)
    grounding_status: Literal["pass", "fail", "pending", "not_applicable"] = "pending"
    unsupported_spans: list[str] = Field(default_factory=list)
    relevance_status: Literal["pass", "uncertain", "not_applicable", "not_checked"] = "not_checked"
    relevance_margin: float | None = None
    duplicate_status: Literal["unique", "exact_duplicate", "near_duplicate", "not_checked"] = "not_checked"
    duplicate_of: str | None = None
    safety_status: Literal["pass", "redacted", "not_checked"] = "not_checked"
    safety_findings: list[str] = Field(default_factory=list)   # finding *types* only, never content


class ReviewInfo(BaseModel):
    status: Literal["pending", "accepted", "rejected", "edited", "auto_accepted", "auto_rejected"] = "pending"
    route_reasons: list[str] = Field(default_factory=list)
    reviewer_id: str | None = None
    second_reviewer_id: str | None = None
    rubric_version: str | None = None
    decision_reason: str | None = None
    timestamp: str | None = None
    adjudication_status: Literal["not_needed", "agreed", "adjudicated"] = "not_needed"


class Example(BaseModel):
    """One synthetic instruction-response record."""
    example_id: str
    task: Literal["grounded_question_answering"] = "grounded_question_answering"
    capability: str                       # attribute asked about (task label)
    input: str = Field(min_length=1)
    output: str
    answerable: bool
    source_ids: list[str] = Field(min_length=1)
    source_versions: dict[str, str]
    evidence_ids: list[str]
    difficulty: Difficulty
    generation: GenerationInfo
    quality: QualityInfo = Field(default_factory=QualityInfo)
    review: ReviewInfo = Field(default_factory=ReviewInfo)
    dataset_version: str | None = None
    split: Literal["train", "validation", "test"] | None = None


class PreferencePair(BaseModel):
    pair_id: str
    prompt: str
    chosen: str
    rejected: str
    preference_reason: str
    rejection_type: Literal["unsupported_claim", "superseded_fact", "missing_constraint"]
    source_ids: list[str]
    evidence_ids: list[str]
    derived_from: str
    review_status: Literal["pending", "accepted", "rejected"] = "pending"


def write_json_schemas(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, model in {"example": Example, "preference_pair": PreferencePair}.items():
        (out_dir / f"{name}.schema.json").write_text(json.dumps(model.model_json_schema(), indent=2))
