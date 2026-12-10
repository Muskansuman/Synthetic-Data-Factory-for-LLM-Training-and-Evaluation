"""synthetic-factory command-line interface."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import (load_config, run_all, stage_corpus, stage_deduplicate, stage_export, stage_generate,
                       stage_review, stage_validate)
from .sources import validate_sources
from .versioning import verify_release

DEFAULT_CFG = "configs/generation/grounded-qa.yaml"


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="synthetic-factory")
    ap.add_argument("--root", default=".", help="project root (default: cwd)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    src = sub.add_parser("source", help="source corpus commands")
    ssub = src.add_subparsers(dest="action", required=True)
    b = ssub.add_parser("build", help="build the fictional policy corpus")
    b.add_argument("--config", default=DEFAULT_CFG)
    v = ssub.add_parser("validate", help="validate a source JSONL file")
    v.add_argument("--path", required=True)

    for name, help_ in [("generate", "generate candidate examples"),
                        ("validate", "schema, structural, safety, grounding and relevance checks"),
                        ("deduplicate", "exact and near-duplicate detection"),
                        ("review", "route to (simulated) human review and apply decisions"),
                        ("export", "write an immutable dataset release"),
                        ("run-all", "run every stage in order"),
                        ("report", "write the quality report for the last run")]:
        p = sub.add_parser(name, help=help_)
        p.add_argument("--config", default=DEFAULT_CFG)

    vr = sub.add_parser("verify-release", help="recompute checksums of a release")
    vr.add_argument("--path", required=True)

    am = sub.add_parser("analyze-mixture", help="run the real-vs-synthetic experiment")
    am.add_argument("--config", default=DEFAULT_CFG)
    am.add_argument("--seeds", type=int, default=10)
    am.add_argument("--results", default="reports/mixture-experiments")

    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.cmd == "source":
        if a.action == "build":
            print(stage_corpus(load_config(Path(a.config)), root))
        else:
            rep = validate_sources(Path(a.path))
            _print(rep)
            return 0 if rep["valid"] else 1
        return 0
    if a.cmd == "verify-release":
        rep = verify_release(Path(a.path))
        _print(rep)
        return 0 if rep["ok"] else 1
    cfg = load_config(Path(a.config))
    if a.cmd == "analyze-mixture":
        from .experiment_runner import run_and_report
        _print(run_and_report(cfg, root, Path(a.results), a.seeds)["comparisons"])
        return 0
    if a.cmd == "report":
        from .quality_report import build_report, write_markdown
        rep = build_report(root, cfg)
        (root / "reports" / "quality_report.json").write_text(json.dumps(rep, indent=2))
        write_markdown(rep, root / "reports" / "quality_report.md")
        print(root / "reports" / "quality_report.md")
        return 0
    fn = {"generate": stage_generate, "validate": stage_validate, "deduplicate": stage_deduplicate,
          "review": stage_review, "export": stage_export}.get(a.cmd)
    _print(fn(cfg, root) if fn else run_all(Path(a.config), root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
