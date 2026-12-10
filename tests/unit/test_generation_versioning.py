import os

import pytest

from sdf.generation import TemplateGenerator
from sdf.planning import build_plan
from sdf.versioning import ReleaseExistsError, create_release, verify_release


def _gen(docs, prompt_cfg, **kw):
    cfg, rev = prompt_cfg
    args = dict(fault_rates={}, seed=3, temperature=0.2, timestamp="t")
    args.update(kw)
    return TemplateGenerator(docs, cfg, rev, **args)


def _plan(docs, prompt_cfg, n=60):
    return build_plan(list(docs.values())[:6], prompt_cfg[0]["questions"], n,
                      {"easy": 0.2, "medium": 0.6, "hard": 0.2}, 0.1, 5)


def test_clean_generation_is_deterministic_and_carries_provenance(docs, prompt_cfg):
    plan = _plan(docs, prompt_cfg)
    a, ta, _ = _gen(docs, prompt_cfg).generate(plan)
    b, tb, _ = _gen(docs, prompt_cfg).generate(plan)
    assert a == b and all(t["fault"] == "none" for t in ta)
    for r in a:
        assert r["generation"]["model_revision"] == prompt_cfg[1]
        assert r["source_versions"] and r["generation"]["prompt_version"] == "grounded-qa-v1"
        if r["answerable"]:
            d = docs[r["source_ids"][0]]
            assert d.sentence(r["evidence_ids"][0]).value in r["output"]


def test_transient_failures_are_retried(docs, prompt_cfg):
    g = _gen(docs, prompt_cfg, transient_failure_rate=0.5, max_retries=10)
    recs, _, st = g.generate(_plan(docs, prompt_cfg), batch_size=10)
    assert st.transient_errors > 0 and st.retries == st.transient_errors
    assert st.failed_batches == 0 and len(recs) == st.requested


def test_partial_batch_failure_is_reported_not_silent(docs, prompt_cfg):
    g = _gen(docs, prompt_cfg, transient_failure_rate=1.0, max_retries=1)
    recs, _, st = g.generate(_plan(docs, prompt_cfg), batch_size=10)
    assert recs == [] and st.failed_batches == st.batches and st.lost_items == st.requested


def test_fault_injection_labels_match_content(docs, prompt_cfg):
    g = _gen(docs, prompt_cfg, fault_rates={"hallucinated_value": 0.5, "exact_dup": 0.2})
    recs, truth, _ = g.generate(_plan(docs, prompt_cfg, 120))
    by_id = {r["example_id"]: r for r in recs}
    for t in truth:
        r = by_id[t["example_id"]]
        if t["fault"] == "hallucinated_value":
            d = docs[r["source_ids"][0]]
            assert d.facts()[r["capability"]].value not in r["output"]
        if t["fault"] == "exact_dup":
            src = by_id[t["dup_of"]]
            assert (src["input"], src["output"]) == (r["input"], r["output"])


def test_release_is_immutable_and_verifiable(tmp_path):
    rel = create_release(tmp_path, "ds", "0.1.0", {"train.jsonl": [{"a": 1}, {"a": 2}]}, {"created_at": "t"})
    assert verify_release(rel)["ok"]
    with pytest.raises(ReleaseExistsError):
        create_release(tmp_path, "ds", "0.1.0", {"train.jsonl": []}, {})
    assert not os.access(rel / "train.jsonl", os.W_OK) or os.geteuid() == 0
    # tampering is detected (root can bypass file modes, so tamper explicitly)
    os.chmod(rel, 0o755)
    os.chmod(rel / "train.jsonl", 0o644)
    (rel / "train.jsonl").write_text('{"a": 3}\n')
    assert verify_release(rel)["problems"] == ["checksum_mismatch:train.jsonl"]
