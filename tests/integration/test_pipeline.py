import json
from pathlib import Path

import yaml

from sdf.pipeline import run_all
from sdf.review import BAD_FAULTS
from sdf.versioning import read_jsonl, verify_release


def _small_config(project: Path) -> Path:
    p = project / "configs" / "generation" / "grounded-qa.yaml"
    cfg = yaml.safe_load(p.read_text())
    cfg["generation"]["target_count"] = 200
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_end_to_end_release(project):
    cfg_path = _small_config(project)
    out = run_all(cfg_path, project)
    rel = Path(out["release"])
    assert verify_release(rel)["ok"]
    manifest = json.loads((rel / "manifest.json").read_text())
    train = read_jsonl(rel / "train.jsonl")
    truth = {t["example_id"]: t["fault"] for t in read_jsonl(project / "data/staging/_ground_truth/generation_truth.jsonl")}

    # nothing invalid, duplicate or rejected silently enters the release
    assert train and manifest["files"]["train.jsonl"]["rows"] == len(train)
    for r in train:
        assert r["quality"]["schema_valid"] and r["quality"]["structural_status"] == "pass"
        assert r["quality"]["duplicate_status"] == "unique"
        assert r["review"]["status"] in ("accepted", "auto_accepted", "edited")
        assert r["source_ids"] and r["generation"]["model_revision"] and r["dataset_version"]
        assert "@" not in r["output"] and "555-" not in r["output"]
    # every hallucinated / truncated / malformed / duplicate candidate is removed
    released = {r["example_id"] for r in train}
    for eid, f in truth.items():
        if f in ("hallucinated_value", "truncated", "malformed", "exact_dup", "near_dup"):
            assert eid not in released, (eid, f)
    bad = sum(truth[e] in BAD_FAULTS for e in released)
    assert bad / len(released) < 0.05
    # simulation labels never ship
    assert not any("_ground_truth" in f or "fault" in f for f in manifest["files"])
    assert all("fault" not in r for r in train)


def test_rebuild_is_byte_identical(project, tmp_path):
    cfg_path = _small_config(project)
    rel1 = Path(run_all(cfg_path, project)["release"])
    other = tmp_path / "other"
    other.mkdir()
    import shutil
    shutil.copytree(project / "configs", other / "configs")
    rel2 = Path(run_all(other / "configs/generation/grounded-qa.yaml", other)["release"])
    m1 = json.loads((rel1 / "manifest.json").read_text())["files"]
    m2 = json.loads((rel2 / "manifest.json").read_text())["files"]
    for f in ("train.jsonl", "sft.jsonl", "preference_pairs.jsonl"):
        assert m1[f]["sha256"] == m2[f]["sha256"], f


def test_sft_export_matches_trainer_chat_format(project):
    rel = Path(run_all(_small_config(project), project)["release"])
    for row in read_jsonl(rel / "sft.jsonl")[:20]:
        roles = [m["role"] for m in row["messages"]]
        assert roles == ["system", "user", "assistant"]
        assert all(isinstance(m["content"], str) and m["content"] for m in row["messages"])
        assert row["metadata"]["source_ids"]
