"""Pipeline stages. Each stage reads/writes JSONL in data/staging so it can run from the CLI."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml

from .dedup import find_duplicates
from .export import hard_negatives, preference_pairs, to_parquet, to_sft
from .generation import run_generation
from .review import run_review
from .safety import redact
from .schemas import Example, write_json_schemas
from .sources import build_corpus, load_corpus, save_corpus
from .validation import RelevanceChecker, grounding_check, schema_check, structural_check
from .versioning import create_release, read_jsonl, write_jsonl


class Paths:
    def __init__(self, root: Path):
        self.root = root
        self.staging = root / "data" / "staging"
        self.truth = root / "data" / "staging" / "_ground_truth"   # simulation labels, never released
        self.reports = root / "reports"

    def __getattr__(self, name):  # convenience: p.candidates -> staging/candidates.jsonl
        return self.staging / f"{name}.jsonl"


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text())
    cfg["_config_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return cfg


def stage_corpus(cfg: dict, root: Path) -> Path:
    p = root / cfg["sources"]["path"]
    save_corpus(build_corpus(cfg["sources"]["corpus_seed"]), p)
    return p


def stage_generate(cfg: dict, root: Path) -> dict:
    P = Paths(root)
    docs = load_corpus(root / cfg["sources"]["path"])
    recs, truth, stats = run_generation(docs, cfg["generation"], root / cfg["generation"]["prompt"]["template"],
                                        cfg["build_timestamp"])
    write_jsonl(P.candidates, recs)
    write_jsonl(P.truth / "generation_truth.jsonl", truth)
    s = dataclasses.asdict(stats)
    P.reports.mkdir(exist_ok=True)
    (P.reports / "generation_stats.json").write_text(json.dumps(s, indent=2))
    return s


def stage_validate(cfg: dict, root: Path) -> dict:
    P = Paths(root)
    docs = load_corpus(root / cfg["sources"]["path"])
    rel = RelevanceChecker(docs, cfg["quality"]["relevance_margin"])
    valid, schema_rej = [], []
    for raw in read_jsonl(P.candidates):
        ex, err = schema_check(raw)
        if ex is None:
            schema_rej.append({"example_id": raw.get("example_id"), "error": err})
            continue
        q = ex.quality
        q.structural_errors = structural_check(ex, docs)
        q.structural_status = "fail" if q.structural_errors else "pass"
        red, found = redact(ex.output)
        if found:
            ex.output, q.safety_status, q.safety_findings = red, "redacted", found
        else:
            q.safety_status = "pass"
        if q.structural_status == "pass":
            q.grounding_status, q.unsupported_spans = grounding_check(ex, docs)
            q.relevance_status, q.relevance_margin = rel.check(ex)
        else:
            q.grounding_status, q.relevance_status = "fail", "not_checked"
        valid.append(ex.model_dump())
    write_jsonl(P.validated, valid)
    write_jsonl(P.schema_rejected, schema_rej)
    return {"schema_valid": len(valid), "schema_rejected": len(schema_rej)}


def stage_deduplicate(cfg: dict, root: Path) -> dict:
    P = Paths(root)
    rows = read_jsonl(P.validated)
    status, pairs = find_duplicates(rows, cfg["quality"]["near_duplicate_jaccard"])
    for r in rows:
        r["quality"]["duplicate_status"], r["quality"]["duplicate_of"] = status[r["example_id"]]
    write_jsonl(P.deduplicated, rows)
    write_jsonl(P.truth.parent / "near_dup_pairs.jsonl", pairs)
    return dict(Counter(s for s, _ in status.values()))


def _auto_reject(ex: Example) -> str | None:
    q = ex.quality
    if q.structural_status == "fail":
        return "structural:" + ",".join(q.structural_errors)
    if q.duplicate_status != "unique":
        return f"{q.duplicate_status}_of:{q.duplicate_of}"
    if q.grounding_status == "fail" and q.safety_status != "redacted":
        return "ungrounded:" + ",".join(q.unsupported_spans)
    return None


def stage_review(cfg: dict, root: Path) -> dict:
    P = Paths(root)
    docs = load_corpus(root / cfg["sources"]["path"])
    truth = {t["example_id"]: t["fault"] for t in read_jsonl(P.truth / "generation_truth.jsonl")}
    exs = [Example.model_validate(r) for r in read_jsonl(P.deduplicated)]
    for ex in exs:
        why = _auto_reject(ex)
        if why:
            ex.review.status, ex.review.decision_reason = "auto_rejected", why
    stats = run_review(exs, truth, cfg["review"], cfg["build_timestamp"])
    # re-check grounding on reviewer-edited items
    for ex in exs:
        if ex.review.status == "edited":
            ex.quality.grounding_status, ex.quality.unsupported_spans = grounding_check(ex, docs)
            if ex.quality.grounding_status == "fail":
                ex.review.status, ex.review.decision_reason = "rejected", "ungrounded_after_edit"
    write_jsonl(P.reviewed, [e.model_dump() for e in exs])
    return stats


def stage_export(cfg: dict, root: Path) -> Path:
    P = Paths(root)
    docs = load_corpus(root / cfg["sources"]["path"])
    out = cfg["output"]
    exs = [Example.model_validate(r) for r in read_jsonl(P.reviewed)]
    accepted = [e for e in exs if e.review.status in ("accepted", "auto_accepted", "edited")]
    for e in accepted:
        e.dataset_version, e.split = f"{out['dataset_name']}-v{out['version']}", "train"
    rejected_log = [{"example_id": e.example_id, "status": e.review.status, "reason": e.review.decision_reason}
                    for e in exs if e.example_id not in {a.example_id for a in accepted}]
    rows = [e.model_dump() for e in accepted]
    pq = P.staging / "train.parquet"
    to_parquet(rows, pq)
    schema_dir = root / "schemas"
    write_json_schemas(schema_dir)
    gen_stats = json.loads((P.reports / "generation_stats.json").read_text())
    meta = {
        "created_at": cfg["build_timestamp"],
        "config_sha256": cfg["_config_sha256"],
        "generator": rows[0]["generation"] if rows else None,
        "source_corpus_sha256": hashlib.sha256((root / cfg["sources"]["path"]).read_bytes()).hexdigest(),
        "source_doc_ids": cfg["generation"]["source_doc_ids"],
        "counts": {"candidates": gen_stats["produced"], "accepted": len(accepted),
                   "rejected_or_removed": gen_stats["produced"] - len(accepted)},
        "transformations": ["generate", "schema_validate", "structural_check", "safety_redact",
                            "grounding_check", "relevance_check", "exact_dedup", "near_dedup",
                            "auto_reject", "human_review(simulated)", "export"],
        "labels": {"synthetic": True, "generator_is_simulated": True, "reviewers_are_simulated": True},
    }
    return create_release(
        root / out["releases_dir"], out["dataset_name"], out["version"],
        files={"train.jsonl": rows,
               "sft.jsonl": [to_sft(e, docs) for e in accepted],
               "preference_pairs.jsonl": [p.model_dump() for p in preference_pairs(accepted, docs, 5)],
               "hard_negatives.jsonl": hard_negatives(accepted, docs),
               "rejection_log.jsonl": rejected_log},
        metadata=meta,
        extra_files={"train.parquet": pq, "example.schema.json": schema_dir / "example.schema.json"})


def run_all(config_path: Path, root: Path) -> dict:
    cfg = load_config(config_path)
    out = {"corpus": str(stage_corpus(cfg, root))}
    out["generate"] = stage_generate(cfg, root)
    out["validate"] = stage_validate(cfg, root)
    out["deduplicate"] = stage_deduplicate(cfg, root)
    out["review"] = stage_review(cfg, root)
    out["release"] = str(stage_export(cfg, root))
    return out
