from sdf.dedup import exact_key, find_duplicates, jaccard, normalize, shingles
from sdf.planning import build_plan, difficulty_of
from sdf.safety import redact, scan
from sdf.sources import validate_sources, save_corpus


def _rec(i, q, out="A.", src="policy_01"):
    return {"example_id": f"e{i}", "input": q, "output": out, "source_ids": [src]}


# --- dedup ---------------------------------------------------------------------
def test_normalization_makes_case_and_punctuation_equal():
    assert normalize("Who OWNS the policy?!") == normalize("who owns the policy")
    assert exact_key(_rec(1, "Who owns it?")) == exact_key(_rec(2, "who owns it"))


def test_exact_duplicates_keep_first():
    recs = [_rec(1, "Who owns the Data Retention Policy?"), _rec(2, "who owns the data retention policy"),
            _rec(3, "How often is it reviewed?")]
    status, _ = find_duplicates(recs)
    assert status["e1"] == ("unique", None)
    assert status["e2"] == ("exact_duplicate", "e1")
    assert status["e3"][0] == "unique"


def test_near_duplicate_detected_and_different_docs_ignored():
    q = "How long are records retained under the Data Retention Policy?"
    recs = [_rec(1, q), _rec(2, "Quick question: " + q), _rec(3, "Quick question: " + q, src="policy_02")]
    status, _ = find_duplicates(recs, near_threshold=0.6)
    assert status["e2"] == ("near_duplicate", "e1")
    assert status["e3"][0] == "unique"


def test_distinct_questions_not_merged():
    recs = [_rec(1, "Who owns the Travel Expense Policy?"),
            _rec(2, "What is the transaction cap in the Travel Expense Policy?")]
    status, _ = find_duplicates(recs, near_threshold=0.6)
    assert all(s == "unique" for s, _ in status.values())


def test_jaccard_bounds():
    a = shingles("one two three four")
    assert jaccard(a, a) == 1.0 and jaccard(a, shingles("x y z")) == 0.0


# --- safety --------------------------------------------------------------------
def test_pii_patterns_detected_and_redacted():
    text = "Mail jordan.sample@example.com or call 555-0142. Key sk-test-4f9a8b7c6d5e4f3a2b1c0d9e."
    assert set(scan(text)) >= {"email", "phone", "api_key_like"}
    red, found = redact(text)
    assert "example.com" not in red and "555-0142" not in red and "sk-test" not in red
    assert "[REDACTED_EMAIL]" in red and found


def test_policy_amounts_are_not_pii():
    for t in ["Individual transactions are capped at $10,000.", "Records are retained for 7 years.",
              "Incidents must be reported within 72 hours of discovery."]:
        assert scan(t) == []


# --- planning / sources --------------------------------------------------------
def test_difficulty_hard_when_superseded_distractor(docs):
    d = next(d for d in docs.values() if d.superseded())
    a = next(iter(d.superseded()))
    assert difficulty_of(d, a, "anything") == "hard"


def test_plan_has_no_repeats_and_reports_shortfall(docs, prompt_cfg):
    tpl = prompt_cfg[0]["questions"]
    plan = build_plan(list(docs.values())[:4], tpl, 500, {"easy": 0.5, "medium": 0.3, "hard": 0.2}, 0.0, 1)
    keys = [(p["doc_id"], p["attribute"], p["template_idx"]) for p in plan]
    assert len(keys) == len(set(keys))
    sf = build_plan.last_shortfall
    assert sf["easy"]["planned"] <= sf["easy"]["available_unique"] < sf["easy"]["requested"]


def test_source_validation_reports_errors(tmp_path, docs):
    p = tmp_path / "src.jsonl"
    save_corpus(list(docs.values())[:3], p)
    assert validate_sources(p)["valid"]
    with p.open("a") as f:
        f.write('{"doc_id": "bad", "title": "x", "sentences": []}\n')
        f.write((p.read_text().splitlines()[0]) + "\n")
    rep = validate_sources(p)
    assert not rep["valid"] and len(rep["errors"]) == 2
