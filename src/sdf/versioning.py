"""Immutable dataset releases with manifests and checksums."""
from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

from . import PIPELINE_VERSION


class ReleaseExistsError(FileExistsError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def create_release(root: Path, name: str, version: str, files: dict[str, list[dict]],
                   metadata: dict, extra_files: dict[str, Path] | None = None) -> Path:
    """Write a release directory once. Refuses to overwrite an existing version."""
    rel = root / name / version
    if rel.exists():
        raise ReleaseExistsError(f"release {name}=={version} already exists at {rel}; bump the version")
    rel.mkdir(parents=True)
    entries = {}
    for fname, rows in files.items():
        p = rel / fname
        write_jsonl(p, rows)
        entries[fname] = {"sha256": sha256_file(p), "rows": len(rows), "bytes": p.stat().st_size}
    for fname, src in (extra_files or {}).items():
        p = rel / fname
        p.write_bytes(src.read_bytes())
        entries[fname] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    manifest = {"dataset": name, "version": version, "pipeline_version": PIPELINE_VERSION,
                "files": entries, **metadata}
    (rel / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    for p in rel.iterdir():
        os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    os.chmod(rel, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    return rel


def verify_release(rel: Path) -> dict:
    manifest = json.loads((rel / "manifest.json").read_text())
    problems = []
    for fname, meta in manifest["files"].items():
        p = rel / fname
        if not p.exists():
            problems.append(f"missing:{fname}")
        elif sha256_file(p) != meta["sha256"]:
            problems.append(f"checksum_mismatch:{fname}")
    return {"release": str(rel), "ok": not problems, "problems": problems}
