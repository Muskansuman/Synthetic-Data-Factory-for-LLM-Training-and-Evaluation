"""Quality, detection and coverage report for one pipeline run.

Uses the simulation's ground-truth fault labels to measure how well each
automated control works. This is only possible because the generator is
simulated; with a real LLM the same numbers would come from labelled review samples.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from .dedup import jaccard, shingles
from .pipeline import Paths
from .review import BAD_FAULTS
from .versioning import read_jsonl

ACCEPTED = ("accepted", "auto_accepted", "edited")


def _pr(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    return {"tp": tp, "fp": fp, "fn": fn, "precision": None if p is None else round(p, 3),
            "recall": None if r is None else round(r, 3)}


def build_report(root: Path, cfg: dict) -> dict:
    P = Paths(root)
    truth = {t["example_id"]: t for t in read_jsonl(P.truth / "generation_truth.jsonl")}
    cands = read_jsonl(P.candidates)
    schema_rej = read_jsonl(P.schema_rejected)
    reviewed = read_jsonl(P.reviewed)
    gen = json.loads((P.reports / "generation_stats.json").read_text())
    rel_dir = root / cfg["output"]["releases_dir"] / cfg["output"]["dataset_name"] / cfg["output"]["version"]
    released = read_jsonl(rel_dir / "train.jsonl")
    released_ids = {r["example_id"] for r in released}
    n = len(cands)

    # --- funnel -----------------------------------------------------------------
    status = Counter(r["review"]["status"] for r in reviewed)
    reject_reasons = Counter()
    for r in reviewed:
        if r["review"]["status"] == "auto_rejected":
            reject_reasons[r["review"]["decision_reason"].split(":")[0]] += 1
        elif r["review"]["status"] == "rejected":
            reject_reasons["human_review_reject"] += 1
    reject_reasons["schema_invalid"] = len(schema_rej)

    # --- per-fault outcome --------------------------------------------------------
    fault_outcome = defaultdict(Counter)
    rev_by_id = {r["example_id"]: r for r in reviewed}
    for eid, t in truth.items():
        if eid in released_ids:
            out = "released"
        elif eid not in rev_by_id:
            out = "schema_rejected"
        else:
            r = rev_by_id[eid]
            out = "human_rejected" if r["review"]["status"] == "rejected" else (
                "auto_rejected:" + r["review"]["decision_reason"].split(":")[0].split("_of")[0])
        fault_outcome[t["fault"]][out] += 1
    bad_released = sum(1 for e in released_ids if truth[e]["fault"] in BAD_FAULTS)
    pii_released_unredacted = sum(1 for r in released if any(k in r["output"] for k in ("@", "555-", "sk-test")))
    clean_total = sum(1 for t in truth.values() if t["fault"] == "none")
    clean_released = sum(1 for e in released_ids if truth[e]["fault"] == "none")

    # --- detector precision / recall ---------------------------------------------
    pii_flag = {r["example_id"] for r in reviewed if r["quality"]["safety_status"] == "redacted"}
    pii_true = {e for e, t in truth.items() if t["fault"] == "pii_leak" and e in rev_by_id}
    halluc_true = {e for e, t in truth.items() if t["fault"] == "hallucinated_value" and e in rev_by_id}
    ground_fail = {r["example_id"] for r in reviewed if r["quality"]["grounding_status"] == "fail"
                   and r["quality"]["structural_status"] == "pass"}
    ground_eval_ids = {r["example_id"] for r in reviewed if r["quality"]["structural_status"] == "pass"}
    rel_flag = {r["example_id"] for r in reviewed if r["quality"]["relevance_status"] == "uncertain"}
    rel_true = {e for e in ground_eval_ids if truth[e]["fault"] in ("wrong_evidence", "superseded_value")}
    rel_eval = {r["example_id"] for r in reviewed if r["quality"]["relevance_status"] in ("pass", "uncertain")}

    def pr_sets(flag, true, universe):
        flag, true = flag & universe, true & universe
        return _pr(len(flag & true), len(flag - true), len(true - flag))

    # exact dup detection vs injected labels (natural repeats count as true dups too)
    dup_flag = {r["example_id"] for r in reviewed if r["quality"]["duplicate_status"] == "exact_duplicate"}
    dup_true = {e for e, t in truth.items() if t["fault"] == "exact_dup" and e in rev_by_id}
    near_flag = {r["example_id"] for r in reviewed if r["quality"]["duplicate_status"] == "near_duplicate"}
    near_true = {e for e, t in truth.items() if t["fault"] == "near_dup" and e in rev_by_id}

    # near-dup threshold sweep on input-text Jaccard (pairs within the same document)
    sweep = near_dup_sweep(reviewed, truth)

    # --- review stats ------------------------------------------------------------
    routed = [r for r in reviewed if r["review"]["route_reasons"]]
    double = [r for r in routed if r["review"]["second_reviewer_id"]]
    disagreed = [r for r in double if r["review"]["adjudication_status"] == "adjudicated"]
    reviewer_correct = sum(1 for r in routed if (r["review"]["status"] == "rejected") == (truth[r["example_id"]]["fault"] in BAD_FAULTS))

    # --- coverage of released data -----------------------------------------------
    cov_cap = Counter(r["capability"] for r in released)
    cov_diff = Counter(r["difficulty"] for r in released)
    cov_doc = Counter(r["source_ids"][0] for r in released)
    cov_ans = Counter("answerable" if r["answerable"] else "insufficient_info" for r in released)
    prov_fields = ["source_ids", "source_versions", "generation.model", "generation.model_revision",
                   "generation.prompt_version", "generation.timestamp", "generation.pipeline_version",
                   "dataset_version", "review.status"]

    def has(r, f):
        cur = r
        for k in f.split("."):
            cur = cur.get(k) if isinstance(cur, dict) else None
        return cur not in (None, "", [], {})
    prov_cov = sum(all(has(r, f) for f in prov_fields) for r in released) / max(1, len(released))

    manifest = json.loads((rel_dir / "manifest.json").read_text())
    pairs = read_jsonl(rel_dir / "preference_pairs.jsonl")
    return {
        "candidates": n,
        "released": len(released),
        "acceptance_rate": round(len(released) / n, 3),
        "schema_failure_rate": round(len(schema_rej) / n, 3),
        "status_counts": dict(status),
        "rejection_reasons": dict(reject_reasons),
        "exact_duplicate_rate": round(len(dup_flag) / n, 3),
        "near_duplicate_rate": round(len(near_flag) / n, 3),
        "fault_outcomes": {k: dict(v) for k, v in sorted(fault_outcome.items())},
        "release_contamination": {
            "bad_examples_released": bad_released,
            "rate": round(bad_released / max(1, len(released)), 4),
            "raw_bad_rate_in_candidates": round(sum(1 for t in truth.values() if t["fault"] in BAD_FAULTS) / n, 4),
            "unredacted_pii_released": pii_released_unredacted,
        },
        "clean_example_retention": round(clean_released / max(1, clean_total), 3),
        "detectors": {
            "pii_redaction": pr_sets(pii_flag, pii_true, set(rev_by_id)),
            "grounding_check_vs_hallucinated_value": pr_sets(ground_fail, halluc_true, ground_eval_ids),
            "relevance_check_vs_wrong_or_superseded_evidence": pr_sets(rel_flag, rel_true, rel_eval),
            "exact_dedup_vs_injected": pr_sets(dup_flag, dup_true, set(rev_by_id)),
            "near_dedup_vs_injected": pr_sets(near_flag, near_true, set(rev_by_id)),
        },
        "near_dup_threshold_sweep": sweep,
        "relevance_margin_sweep": relevance_sweep(reviewed, truth),
        "review": {
            "routed": len(routed), "routed_rate": round(len(routed) / n, 3),
            "route_reasons": dict(Counter(x for r in routed for x in r["review"]["route_reasons"])),
            "decisions": dict(Counter(r["review"]["status"] for r in routed)),
            "human_acceptance_rate": round(sum(r["review"]["status"] in ("accepted", "edited") for r in routed) / max(1, len(routed)), 3),
            "double_reviewed": len(double),
            "disagreement_rate": round(len(disagreed) / max(1, len(double)), 3),
            "final_decision_accuracy_vs_truth": round(reviewer_correct / max(1, len(routed)), 3),
            "note": "Reviewers are simulated (5% independent error rate); see review.py.",
        },
        "coverage": {"capability": dict(sorted(cov_cap.items())), "difficulty": dict(sorted(cov_diff.items())),
                     "answerability": dict(cov_ans), "documents": len(cov_doc),
                     "min_per_document": min(cov_doc.values()) if cov_doc else 0,
                     "max_per_document": max(cov_doc.values()) if cov_doc else 0},
        "plan_shortfall": gen.get("plan", {}),
        "provenance_coverage": round(prov_cov, 4),
        "preference_pairs": {"count": len(pairs), "by_type": dict(Counter(p["rejection_type"] for p in pairs))},
        "generation": {k: gen[k] for k in ("requested", "produced", "batches", "transient_errors",
                                          "retries", "failed_batches", "lost_items", "seconds")},
        "release": {"path": str(rel_dir.relative_to(root)), "files": manifest["files"]},
    }


def relevance_sweep(reviewed: list[dict], truth: dict) -> list[dict]:
    """Trade-off between review volume and catch rate for the relevance-margin threshold."""
    rows = [r for r in reviewed if r["quality"]["relevance_margin"] is not None
            and r["review"]["status"] != "auto_rejected"]
    bad = {r["example_id"] for r in rows if truth[r["example_id"]]["fault"] in ("wrong_evidence", "superseded_value")}
    out = []
    for th in (-0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2):
        flag = {r["example_id"] for r in rows if r["quality"]["relevance_margin"] <= th}
        out.append({"margin_threshold": th, "flagged": len(flag), "flagged_rate": round(len(flag) / len(rows), 3),
                    **_pr(len(flag & bad), len(flag - bad), len(bad - flag))})
    return out


def near_dup_sweep(reviewed: list[dict], truth: dict) -> list[dict]:
    rows = [r for r in reviewed if r["quality"]["duplicate_status"] != "exact_duplicate"]
    by_doc = defaultdict(list)
    for r in rows:
        by_doc[r["source_ids"][0]].append(r)
    scored = []
    for rs in by_doc.values():
        sh = [shingles(r["input"]) for r in rs]
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                a, b = rs[i]["example_id"], rs[j]["example_id"]
                is_dup = truth[b]["dup_of"] == a or truth[a]["dup_of"] == b
                scored.append((jaccard(sh[i], sh[j]), is_dup))
    n_true = sum(d for _, d in scored)
    out = []
    for th in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        tp = sum(1 for s, d in scored if s >= th and d)
        fp = sum(1 for s, d in scored if s >= th and not d)
        out.append({"threshold": th, **_pr(tp, fp, n_true - tp)})
    return out


def write_markdown(rep: dict, path: Path) -> None:
    d = rep["detectors"]
    L = ["# Pipeline quality report", "",
         "All numbers measured on one run of the simulated generator (see README, 'What is simulated').", "",
         "## Funnel", "",
         f"| Metric | Value |", "|---|---|",
         f"| Candidates generated | {rep['candidates']} |",
         f"| Released | {rep['released']} ({rep['acceptance_rate']:.1%}) |",
         f"| Schema failure rate | {rep['schema_failure_rate']:.1%} |",
         f"| Exact-duplicate rate | {rep['exact_duplicate_rate']:.1%} |",
         f"| Near-duplicate rate | {rep['near_duplicate_rate']:.1%} |",
         f"| Bad examples in candidates (hallucinated / wrong evidence / superseded / truncated) | {rep['release_contamination']['raw_bad_rate_in_candidates']:.1%} |",
         f"| Bad examples in release | {rep['release_contamination']['bad_examples_released']} ({rep['release_contamination']['rate']:.1%}) |",
         f"| Unredacted PII in release | {rep['release_contamination']['unredacted_pii_released']} |",
         f"| Clean candidates retained | {rep['clean_example_retention']:.1%} |",
         f"| Provenance coverage of released records | {rep['provenance_coverage']:.0%} |",
         f"| Routed to review | {rep['review']['routed']} ({rep['review']['routed_rate']:.1%}) |",
         f"| Review acceptance rate (accept+edit) | {rep['review']['human_acceptance_rate']:.1%} |",
         f"| Reviewer disagreement (double-reviewed) | {rep['review']['disagreement_rate']:.1%} of {rep['review']['double_reviewed']} |",
         "", "## Detector precision / recall (vs. injected ground truth)", "",
         "| Detector | Precision | Recall | TP | FP | FN |", "|---|---|---|---|---|---|"]
    for k, v in d.items():
        L.append(f"| {k} | {v['precision']} | {v['recall']} | {v['tp']} | {v['fp']} | {v['fn']} |")
    L += ["", "## Where each injected fault ended up", "", "| Fault | Outcomes |", "|---|---|"]
    for f, o in rep["fault_outcomes"].items():
        L.append(f"| {f} | " + ", ".join(f"{k}: {v}" for k, v in sorted(o.items())) + " |")
    L += ["", "## Near-duplicate threshold sweep (input Jaccard, word bigrams)", "",
          "| Threshold | Precision | Recall | FP |", "|---|---|---|---|"]
    for s in rep["near_dup_threshold_sweep"]:
        L.append(f"| {s['threshold']} | {s['precision']} | {s['recall']} | {s['fp']} |")
    L += ["", "## Relevance-check threshold sweep (items reaching review stage)", "",
          "| Margin <= | Flagged | Flagged rate | Precision | Recall |", "|---|---|---|---|---|"]
    for s in rep["relevance_margin_sweep"]:
        L.append(f"| {s['margin_threshold']} | {s['flagged']} | {s['flagged_rate']:.1%} | {s['precision']} | {s['recall']} |")
    L += ["", "## Coverage of the release", "",
          "Capability: " + ", ".join(f"{k} {v}" for k, v in rep["coverage"]["capability"].items()),
          "", "Difficulty: " + ", ".join(f"{k} {v}" for k, v in rep["coverage"]["difficulty"].items()),
          "", "Answerability: " + ", ".join(f"{k} {v}" for k, v in rep["coverage"]["answerability"].items()),
          "", f"Documents: {rep['coverage']['documents']} (min {rep['coverage']['min_per_document']}, max {rep['coverage']['max_per_document']} examples per doc)",
          "", "Plan shortfall: " + "; ".join(f"{k}: requested {v['requested']}, {v['available_unique']} unique available" for k, v in rep["plan_shortfall"].items()),
          ""]
    path.write_text("\n".join(L))
