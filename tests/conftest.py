import shutil
from pathlib import Path

import pytest

from sdf.generation import load_templates
from sdf.sources import build_corpus

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def docs():
    return {d.doc_id: d for d in build_corpus(7)}


@pytest.fixture(scope="session")
def prompt_cfg():
    return load_templates(ROOT / "configs" / "prompts" / "grounded-qa-v1.yaml")


@pytest.fixture()
def project(tmp_path):
    """A throwaway copy of the project config tree for integration tests."""
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    return tmp_path


def make_raw(doc, attr="retention", **over):
    fact = doc.facts()[attr]
    rec = {
        "example_id": "synthetic_000001", "capability": attr,
        "input": f"How long are records retained under the {doc.title}?",
        "output": f"According to the {doc.title}, records are retained for {fact.value}.",
        "answerable": True, "source_ids": [doc.doc_id], "source_versions": {doc.doc_id: doc.version},
        "evidence_ids": [fact.evidence_id], "difficulty": "medium",
        "generation": {"model": "m", "model_revision": "r", "prompt_version": "p", "temperature": 0.2,
                       "seed": 1, "timestamp": "t", "pipeline_version": "v"},
    }
    rec.update(over)
    return rec
