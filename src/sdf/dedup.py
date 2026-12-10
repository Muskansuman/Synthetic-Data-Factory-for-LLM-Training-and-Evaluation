"""Exact (normalised hash) and near-duplicate (MinHash LSH + Jaccard) detection."""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict

import numpy as np

_PUNCT = re.compile(r"[^\w\s$]")
_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _WS.sub(" ", _PUNCT.sub(" ", text.lower())).strip()


def exact_key(rec: dict) -> str:
    payload = "\x1f".join([normalize(rec["input"]), normalize(rec["output"]), ",".join(rec["source_ids"])])
    return hashlib.sha256(payload.encode()).hexdigest()


def shingles(text: str, k: int = 2) -> set[str]:
    toks = normalize(text).split()
    return {" ".join(toks[i:i + k]) for i in range(max(1, len(toks) - k + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


class MinHashLSH:
    def __init__(self, num_perm: int = 128, bands: int = 32, seed: int = 1):
        assert num_perm % bands == 0
        self.num_perm, self.bands, self.rows = num_perm, bands, num_perm // bands
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, 2**31 - 1, num_perm, dtype=np.int64)
        self.b = rng.integers(0, 2**31 - 1, num_perm, dtype=np.int64)
        self.p = np.int64(2**31 - 1)

    def signature(self, sh: set[str]) -> np.ndarray:
        h = np.array([int.from_bytes(hashlib.blake2b(s.encode(), digest_size=4).digest(), "little")
                      for s in sh], dtype=np.int64)
        return ((np.outer(h, self.a) + self.b) % self.p).min(axis=0)

    def candidate_pairs(self, sigs: list[np.ndarray]) -> set[tuple[int, int]]:
        pairs = set()
        for band in range(self.bands):
            buckets = defaultdict(list)
            for i, s in enumerate(sigs):
                buckets[s[band * self.rows:(band + 1) * self.rows].tobytes()].append(i)
            for idx in buckets.values():
                for x in range(len(idx)):
                    for y in range(x + 1, len(idx)):
                        pairs.add((idx[x], idx[y]))
        return pairs


def find_duplicates(records: list[dict], near_threshold: float = 0.7) -> tuple[dict, list[dict]]:
    """Return {example_id: (status, duplicate_of)} and the scored near-dup pairs.

    Records are processed in order; the earliest record of a group is kept.
    Near-duplicates are only compared within the same source document set.
    """
    status: dict[str, tuple[str, str | None]] = {}
    first_by_key: dict[str, str] = {}
    survivors = []
    for r in records:
        k = exact_key(r)
        if k in first_by_key:
            status[r["example_id"]] = ("exact_duplicate", first_by_key[k])
        else:
            first_by_key[k] = r["example_id"]
            survivors.append(r)
    lsh = MinHashLSH()
    texts = [r["input"] for r in survivors]   # paraphrased questions share outputs, so compare inputs
    sh = [shingles(t) for t in texts]
    sigs = [lsh.signature(s) for s in sh]
    scored = []
    for i, j in sorted(lsh.candidate_pairs(sigs)):
        if survivors[i]["source_ids"] != survivors[j]["source_ids"]:
            continue
        scored.append({"a": survivors[i]["example_id"], "b": survivors[j]["example_id"],
                       "jaccard": round(jaccard(sh[i], sh[j]), 4)})
    removed = set()
    for p in sorted(scored, key=lambda p: p["b"]):
        if p["jaccard"] >= near_threshold and p["a"] not in removed and p["b"] not in removed:
            status[p["b"]] = ("near_duplicate", p["a"])
            removed.add(p["b"])
    for r in survivors:
        status.setdefault(r["example_id"], ("unique", None))
    return status, scored
