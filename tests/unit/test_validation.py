from conftest import make_raw

from sdf.sources import INSUFFICIENT
from sdf.validation import RelevanceChecker, grounding_check, schema_check, structural_check


def _doc_with(docs, attr):
    return next(d for d in docs.values() if attr in d.facts())


def test_valid_record_passes_schema(docs):
    ex, err = schema_check(make_raw(_doc_with(docs, "retention")))
    assert ex is not None and err is None


def test_missing_output_fails_schema(docs):
    raw = make_raw(_doc_with(docs, "retention"))
    raw.pop("output")
    ex, err = schema_check(raw)
    assert ex is None and "output" in err


def test_bad_difficulty_and_string_sources_fail_schema(docs):
    d = _doc_with(docs, "retention")
    assert schema_check(make_raw(d, difficulty="extreme"))[0] is None
    assert schema_check(make_raw(d, source_ids=d.doc_id))[0] is None


def test_unicode_input_is_accepted(docs):
    ex, _ = schema_check(make_raw(_doc_with(docs, "retention"), input="Combien de temps — 保存期間は？"))
    assert ex is not None


def test_truncated_and_unknown_evidence_are_structural_errors(docs):
    d = _doc_with(docs, "retention")
    ex, _ = schema_check(make_raw(d, output="According to the Data Ret"))
    assert "truncated_output" in structural_check(ex, docs)
    ex, _ = schema_check(make_raw(d, evidence_ids=["nope_s99"]))
    assert any(e.startswith("unknown_evidence") for e in structural_check(ex, docs))
    ex, _ = schema_check(make_raw(d, source_versions={d.doc_id: "v0"}))
    assert any(e.startswith("source_version_mismatch") for e in structural_check(ex, docs))


def test_grounding_rejects_value_not_in_evidence(docs):
    d = _doc_with(docs, "retention")
    wrong = "99 years"
    ex, _ = schema_check(make_raw(d, output=f"According to the {d.title}, records are retained for {wrong}."))
    status, spans = grounding_check(ex, docs)
    assert status == "fail" and "99" in spans


def test_grounding_accepts_supported_answer(docs):
    ex, _ = schema_check(make_raw(_doc_with(docs, "approver"), "approver"))
    assert grounding_check(ex, docs)[0] == "pass"


def test_insufficient_information_contract(docs):
    d = _doc_with(docs, "retention")
    ex, _ = schema_check(make_raw(d, answerable=False, output=INSUFFICIENT, evidence_ids=[]))
    assert grounding_check(ex, docs)[0] == "not_applicable"
    ex, _ = schema_check(make_raw(d, answerable=False, output="Seven years."))
    assert grounding_check(ex, docs)[0] == "fail"


def test_relevance_flags_wrong_evidence(docs):
    d = next(d for d in docs.values() if {"retention", "owner"} <= set(d.facts())
             and "retention" not in d.superseded() and "retained" in d.facts()["retention"].text)
    good, _ = schema_check(make_raw(d))
    bad, _ = schema_check(make_raw(d, evidence_ids=[d.facts()["owner"].evidence_id]))
    rc = RelevanceChecker(docs)
    assert rc.check(good) [0] == "pass" and rc.check(bad)[0] == "uncertain"
