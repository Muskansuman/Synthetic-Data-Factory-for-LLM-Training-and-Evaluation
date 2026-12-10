"""Human-review routing and a *simulated* review panel.

Routing is real pipeline logic. The reviewers are simulated: they judge each
item using the generator's ground-truth fault label and make independent random
errors at a configurable rate. In a real deployment this module would push the
queue to Argilla / Label Studio and read decisions back; the decision record
format (reviewer id, rubric version, decision, reason, timestamp, adjudication)
is the same.
"""
from __future__ import annotations

import random
import re

from .schemas import Example

RUBRIC_VERSION = "grounded-qa-rubric-v1"
BAD_FAULTS = {"hallucinated_value", "wrong_evidence", "superseded_value", "truncated"}
_REDACTED_SENT = re.compile(r"\s*[^.]*\[REDACTED_[A-Z_]+\][^.]*\.?")


def route(ex: Example, sample_rate: float, rng: random.Random) -> list[str]:
    q = ex.quality
    reasons = []
    if q.safety_status == "redacted":
        reasons.append("safety_sensitive")
    if q.relevance_status == "uncertain":
        reasons.append("relevance_uncertain")
    if q.grounding_status == "fail" and q.safety_status == "redacted":
        reasons.append("checks_disagree")
    if ex.difficulty == "hard":
        reasons.append("high_value_hard")
    if not reasons and rng.random() < sample_rate:
        reasons.append("random_qa_sample")
    return reasons


class SimulatedReviewer:
    def __init__(self, reviewer_id: str, error_rate: float, seed: int):
        self.reviewer_id, self.error_rate = reviewer_id, error_rate
        self.rng = random.Random(seed)

    def decide(self, ex: Example, fault: str) -> tuple[str, str]:
        if fault in BAD_FAULTS:
            correct = ("rejected", f"rubric:{fault}")
        elif fault == "pii_leak":
            correct = ("edited", "rubric:remove_sensitive_content")
        else:
            correct = ("accepted", "rubric:meets_all_criteria")
        if self.rng.random() < self.error_rate:
            flip = "accepted" if correct[0] in ("rejected", "edited") else "rejected"
            return flip, "reviewer_error_simulated"
        return correct


def apply_edit(ex: Example) -> Example:
    """Reviewer 'edit' outcome: drop sentences containing redacted content."""
    ex.output = _REDACTED_SENT.sub("", ex.output).strip()
    return ex


def run_review(examples: list[Example], truth: dict[str, str], cfg: dict, timestamp: str) -> dict:
    rng = random.Random(cfg.get("seed", 0))
    r1 = SimulatedReviewer("sim-reviewer-1", cfg["reviewer_error_rate"], cfg.get("seed", 0) + 1)
    r2 = SimulatedReviewer("sim-reviewer-2", cfg["reviewer_error_rate"], cfg.get("seed", 0) + 2)
    adj = SimulatedReviewer("sim-adjudicator", cfg["adjudicator_error_rate"], cfg.get("seed", 0) + 3)
    stats = {"routed": 0, "double_reviewed": 0, "disagreements": 0, "by_reason": {}, "decisions": {}}
    for ex in examples:
        if ex.review.status != "pending":
            continue
        reasons = route(ex, cfg["human_review_sample_rate"], rng)
        if not reasons:
            ex.review.status = "auto_accepted"
            ex.review.decision_reason = "passed_all_automated_checks"
            continue
        stats["routed"] += 1
        for r in reasons:
            stats["by_reason"][r] = stats["by_reason"].get(r, 0) + 1
        fault = truth.get(ex.example_id, "none")
        d1, why = r1.decide(ex, fault)
        ex.review.route_reasons = reasons
        ex.review.reviewer_id = r1.reviewer_id
        ex.review.rubric_version = RUBRIC_VERSION
        ex.review.timestamp = timestamp
        final, final_why = d1, why
        if rng.random() < cfg["double_review_rate"]:
            stats["double_reviewed"] += 1
            d2, why2 = r2.decide(ex, fault)
            ex.review.second_reviewer_id = r2.reviewer_id
            if d2 != d1:
                stats["disagreements"] += 1
                final, final_why = adj.decide(ex, fault)
                ex.review.adjudication_status = "adjudicated"
            else:
                ex.review.adjudication_status = "agreed"
        ex.review.status = final
        ex.review.decision_reason = final_why
        if final == "edited":
            apply_edit(ex)
        stats["decisions"][final] = stats["decisions"].get(final, 0) + 1
    return stats
