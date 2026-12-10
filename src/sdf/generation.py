"""Synthetic generation.

The default backend is a deterministic *template engine* with configurable fault
injection. It stands in for an LLM generator so the whole pipeline can run
offline and so every failure mode has a known ground-truth label. The faults
mimic common LLM generator failures:

* hallucinated_value - answer states a value that is not in the source
* wrong_evidence     - answer + evidence are internally consistent but answer a
                       different question (cites the wrong fact)
* superseded_value   - answer uses the outdated (superseded) value, cites it
* truncated          - output cut off mid-sentence
* malformed          - record missing fields or with wrong types
* exact_dup / near_dup - repeated or lightly reworded earlier example
* pii_leak           - output contains a (fake) email / phone / API-key-like string

Ground-truth fault labels go to a *separate* sidecar file and are only used to
measure the detectors and to drive the simulated reviewer. Pipeline checks never
read them.
"""
from __future__ import annotations

import copy
import hashlib
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import PIPELINE_VERSION
from .planning import build_plan
from .sources import ATTRIBUTES, INSUFFICIENT, SourceDocument

FAULTS = ["hallucinated_value", "wrong_evidence", "superseded_value", "truncated",
          "malformed", "exact_dup", "near_dup", "pii_leak"]

FAKE_PII = [
    "Contact jordan.sample@example.com for help.",
    "Call 555-0142 for details.",
    "Use key sk-test-4f9a8b7c6d5e4f3a2b1c0d9e to access the system.",
    "Questions go to casey.demo@example.org or 555-0199.",
]


class TransientGeneratorError(RuntimeError):
    """Simulated rate-limit / timeout from a generator backend."""


@dataclass
class GenerationStats:
    requested: int = 0
    produced: int = 0
    batches: int = 0
    transient_errors: int = 0
    retries: int = 0
    failed_batches: int = 0
    lost_items: int = 0
    seconds: float = 0.0
    fault_counts: dict = field(default_factory=dict)
    plan: dict = field(default_factory=dict)


def load_templates(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    return yaml.safe_load(raw), hashlib.sha256(raw).hexdigest()[:16]


def _answer(doc: SourceDocument, attr: str, value: str) -> str:
    return f"According to the {doc.title}, " + ATTRIBUTES[attr]["answer"].format(v=value) + "."


class TemplateGenerator:
    name = "sdf-template-generator"

    def __init__(self, docs: dict[str, SourceDocument], prompt_cfg: dict, revision: str,
                 fault_rates: dict[str, float], seed: int, temperature: float,
                 timestamp: str, transient_failure_rate: float = 0.0, max_retries: int = 3):
        self.docs, self.cfg, self.revision = docs, prompt_cfg, revision
        self.fault_rates = {k: v for k, v in fault_rates.items() if v > 0}
        self.rng = random.Random(seed)
        self.seed, self.temperature, self.timestamp = seed, temperature, timestamp
        self.transient_failure_rate, self.max_retries = transient_failure_rate, max_retries

    # -- backend call (simulated) -------------------------------------------------
    def _call_backend(self, batch: list[dict]) -> list[dict]:
        if self.rng.random() < self.transient_failure_rate:
            raise TransientGeneratorError("simulated rate limit / timeout")
        return [self._render(slot) for slot in batch]

    def _gen_meta(self) -> dict:
        return {"model": self.name, "model_revision": self.revision,
                "prompt_version": self.cfg["prompt_version"], "temperature": self.temperature,
                "seed": self.seed, "timestamp": self.timestamp, "pipeline_version": PIPELINE_VERSION}

    def _render(self, slot: dict) -> dict:
        d = self.docs[slot["doc_id"]]
        a = slot["attribute"]
        q = self.cfg["questions"][a][slot["template_idx"]].format(t=f"the {d.title}")
        if slot["answerable"]:
            fact = d.facts()[a]
            out, ev = _answer(d, a, fact.value), [fact.evidence_id]
        else:
            out, ev = INSUFFICIENT, []
        return {"capability": a, "input": q, "output": out, "answerable": slot["answerable"],
                "source_ids": [d.doc_id], "source_versions": {d.doc_id: d.version},
                "evidence_ids": ev, "difficulty": slot["difficulty"], "generation": self._gen_meta()}

    # -- fault injection ----------------------------------------------------------
    def _pick_fault(self) -> str:
        r, acc = self.rng.random(), 0.0
        for f, p in self.fault_rates.items():
            acc += p
            if r < acc:
                return f
        return "none"

    def _inject(self, rec: dict, fault: str, history: list[dict]) -> tuple[dict, str, str | None]:
        d = self.docs[rec["source_ids"][0]]
        a = rec["capability"]
        if fault in ("hallucinated_value", "wrong_evidence", "superseded_value", "truncated") and not rec["answerable"]:
            fault = "none"
        if fault == "hallucinated_value":
            cur = d.facts()[a].value
            present = {s.value for s in d.sentences if s.value}
            rec["output"] = _answer(d, a, self.rng.choice([v for v in ATTRIBUTES[a]["values"]
                                                           if v != cur and v not in present]))
        elif fault == "wrong_evidence":
            other = self.rng.choice([s for k, s in d.facts().items() if k != a])
            rec["output"] = _answer(d, other.attribute, other.value)
            rec["evidence_ids"] = [other.evidence_id]
        elif fault == "superseded_value":
            old = d.superseded().get(a)
            if old is None:
                fault = "none"
            else:
                rec["output"] = _answer(d, a, old.value)
                rec["evidence_ids"] = [old.evidence_id]
        elif fault == "truncated":
            cut = self.rng.randint(8, max(9, len(rec["output"]) // 2))
            rec["output"] = rec["output"][:cut].rstrip()
        elif fault == "malformed":
            kind = self.rng.choice(["drop_output", "bad_difficulty", "string_sources"])
            if kind == "drop_output":
                rec.pop("output")
            elif kind == "bad_difficulty":
                rec["difficulty"] = "extreme"
            else:
                rec["source_ids"] = rec["source_ids"][0]
        elif fault == "pii_leak":
            rec["output"] = rec["output"] + " " + self.rng.choice(FAKE_PII)
        elif fault in ("exact_dup", "near_dup"):
            clean = [h for h in history if h["_fault"] == "none"]
            if not clean:
                return rec, "none", None
            src = self.rng.choice(clean)
            rec = copy.deepcopy({k: v for k, v in src.items() if k != "_fault"})
            if fault == "near_dup":
                tpl = self.rng.choice(self.cfg["near_duplicate_rewrites"])
                rec["input"] = tpl.format(q=rec["input"])
            return rec, fault, src["example_id"]
        return rec, fault, None

    # -- main loop ----------------------------------------------------------------
    def generate(self, plan: list[dict], batch_size: int = 50) -> tuple[list[dict], list[dict], GenerationStats]:
        stats = GenerationStats(requested=len(plan))
        t0 = time.perf_counter()
        records, truth, history = [], [], []
        for b in range(0, len(plan), batch_size):
            batch = plan[b:b + batch_size]
            stats.batches += 1
            rendered = None
            for attempt in range(self.max_retries + 1):
                try:
                    rendered = self._call_backend(batch)
                    break
                except TransientGeneratorError:
                    stats.transient_errors += 1
                    if attempt < self.max_retries:
                        stats.retries += 1   # real backend: exponential backoff sleep here
            if rendered is None:
                stats.failed_batches += 1
                stats.lost_items += len(batch)
                continue
            for rec in rendered:
                eid = f"synthetic_{len(records) + 1:06d}"
                fault = self._pick_fault()
                rec, fault, dup_of = self._inject(rec, fault, history)
                rec["example_id"] = eid
                records.append(rec)
                history.append(dict(rec, _fault=fault))
                truth.append({"example_id": eid, "fault": fault, "dup_of": dup_of})
                stats.fault_counts[fault] = stats.fault_counts.get(fault, 0) + 1
        stats.produced = len(records)
        stats.seconds = round(time.perf_counter() - t0, 4)
        return records, truth, stats


def run_generation(docs: dict[str, SourceDocument], gen_cfg: dict, prompt_path: Path,
                   timestamp: str) -> tuple[list[dict], list[dict], GenerationStats]:
    prompt_cfg, revision = load_templates(prompt_path)
    approved = [d for d in docs.values() if d.doc_id in set(gen_cfg["source_doc_ids"])]
    plan = build_plan(approved, prompt_cfg["questions"], gen_cfg["target_count"],
                      gen_cfg["difficulty_distribution"], gen_cfg.get("unanswerable_rate", 0.05),
                      gen_cfg["seed"])
    g = TemplateGenerator(docs, prompt_cfg, revision, gen_cfg.get("fault_injection", {}),
                          gen_cfg["seed"], gen_cfg["parameters"]["temperature"], timestamp,
                          gen_cfg.get("transient_failure_rate", 0.0), gen_cfg.get("max_retries", 3))
    recs, truth, stats = g.generate(plan, gen_cfg.get("batch_size", 50))
    stats.plan = getattr(build_plan, "last_shortfall", {})
    return recs, truth, stats
