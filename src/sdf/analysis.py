"""Controlled real-vs-synthetic experiment.

Downstream task: grounded answer-evidence selection. Given a question and its
policy document, pick the sentence that answers it. A linear ranker (hashed
question x sentence token-pair features + sentence-only features, logistic
loss) is trained on each data mixture and evaluated on the held-out golden set.

Training labels are derived from each example's *output text* (the sentence
that contains the stated answer value is the positive), the same supervision
an SFT model would get. A hallucinated answer therefore produces an example
whose true evidence is labelled negative, so bad synthetic data can hurt.

Everything except the training data is held constant across groups: model,
features, hyper-parameters, epochs and evaluation protocol.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

from .planning import content_tokens, title_tokens
from .seed_data import golden_test_set, real_seed_set
from .sources import SourceDocument
from .validation import salient_spans

N_FEATURES = 2 ** 18


class Ranker:
    def __init__(self, docs: dict[str, SourceDocument], seed: int, epochs: int = 15):
        self.docs, self.seed, self.epochs = docs, seed, epochs
        self.hasher = FeatureHasher(n_features=N_FEATURES, input_type="string", alternate_sign=False)
        self.clf = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=epochs, tol=None,
                                 random_state=seed, class_weight="balanced")

    def _feats(self, q: str, doc: SourceDocument, sent: str) -> list[str]:
        qt = content_tokens(q, title_tokens(doc))
        st = content_tokens(sent)
        f = [f"x:{a}|{b}" for a in qt for b in st]
        f += [f"s:{b}" for b in st]
        f += [f"m:{a}" for a in qt & st]
        return f or ["bias"]

    def _rows(self, ex: dict):
        doc = self.docs[ex["source_ids"][0]]
        spans = salient_spans(ex["output"], title_tokens(doc)) if ex.get("output") else set()
        X, y = [], []
        for s in doc.sentences:
            toks = set(s.text.replace(",", " ").replace(".", " ").split()) | set(s.text.split())
            pos = bool(spans) and all(sp in toks or sp in s.text for sp in spans)
            X.append(self._feats(ex["input"], doc, s.text))
            y.append(int(pos))
        return X, y

    def fit(self, examples: list[dict]) -> "Ranker":
        X, y = [], []
        for ex in examples:
            a, b = self._rows(ex)
            X += a
            y += b
        idx = list(range(len(X)))
        random.Random(self.seed).shuffle(idx)
        self.clf.fit(self.hasher.transform([X[i] for i in idx]), np.array([y[i] for i in idx]))
        return self

    def predict(self, ex: dict) -> str:
        doc = self.docs[ex["source_ids"][0]]
        M = self.hasher.transform([self._feats(ex["input"], doc, s.text) for s in doc.sentences])
        return doc.sentences[int(np.argmax(self.clf.decision_function(M)))].evidence_id


def tfidf_baseline(docs, test) -> list[int]:
    vec = TfidfVectorizer(sublinear_tf=True, stop_words="english").fit(
        [s.text for d in docs.values() for s in d.sentences])
    out = []
    for ex in test:
        d = docs[ex["source_ids"][0]]
        m = vec.transform([ex["input"]] + [s.text for s in d.sentences])
        sims = (m[1:] @ m[0].T).toarray().ravel()
        out.append(int(d.sentences[int(np.argmax(sims))].evidence_id in ex["evidence_ids"]))
    return out


def evaluate(correct: list[int], test: list[dict]) -> dict:
    c = np.array(correct)
    def sub(mask):
        m = np.array(mask)
        return round(float(c[m].mean()), 4) if m.any() else None
    return {
        "top1": round(float(c.mean()), 4),
        "seen_docs": sub([t["doc_seen_in_training"] for t in test]),
        "unseen_docs": sub([not t["doc_seen_in_training"] for t in test]),
        **{f"diff_{lv}": sub([t["difficulty"] == lv for t in test]) for lv in ("easy", "medium", "hard")},
    }


def _bootstrap_diff(a: np.ndarray, b: np.ndarray, n: int = 5000, seed: int = 0) -> dict:
    """Paired bootstrap over test questions of mean(b) - mean(a); inputs are per-question seed-averaged accuracy."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = (b[idx] - a[idx]).mean(axis=1)
    return {"diff": round(float((b - a).mean()), 4), "ci95": [round(float(np.percentile(d, 2.5)), 4),
                                                                round(float(np.percentile(d, 97.5)), 4)]}


def run_experiment(docs: dict[str, SourceDocument], train_doc_ids: list[str], unfiltered: list[dict],
                   filtered: list[dict], seeds: int = 10, n_real: int = 60) -> dict:
    train_docs = [docs[i] for i in train_doc_ids]
    real = real_seed_set(train_docs, n=n_real)
    test = golden_test_set(list(docs.values()), set(train_doc_ids))
    train_inputs = {e["input"] for e in real + unfiltered}
    leaked = [t["input"] for t in test if t["input"] in train_inputs]
    assert not leaked, f"golden questions leaked into training: {leaked[:3]}"

    unf = [{k: r.get(k) for k in ("input", "output", "source_ids")} for r in unfiltered]
    fil = [{k: r[k] for k in ("input", "output", "source_ids")} for r in filtered]
    k = len(fil)

    def groups(rng: random.Random) -> dict[str, list[dict]]:
        reps = max(1, round((n_real + k) / n_real))
        g = {
            "A_real_only": real,
            "A2_real_upsampled_count_matched": real * reps,
            "B_real_plus_unfiltered_all": real + unf,
            "B2_real_plus_unfiltered_size_matched": real + rng.sample(unf, k),
            "C_real_plus_filtered": real + fil,
            "D_filtered_synthetic_only": fil,
        }
        for m in (40, 80, 160, 240):
            g[f"sweep_filtered_{m}"] = real + rng.sample(fil, m)
            g[f"sweep_unfiltered_{m}"] = real + rng.sample(unf, m)
        return g

    per_q: dict[str, list[np.ndarray]] = {}
    runs: dict[str, list[dict]] = {}
    for seed in range(seeds):
        rng = random.Random(1000 + seed)
        for name, data in groups(rng).items():
            r = Ranker(docs, seed).fit(data)
            correct = [int(r.predict(t) in t["evidence_ids"]) for t in test]
            per_q.setdefault(name, []).append(np.array(correct))
            runs.setdefault(name, []).append({**evaluate(correct, test), "train_examples": len(data)})

    summary = {}
    for name, rs in runs.items():
        summary[name] = {"train_examples": rs[0]["train_examples"]}
        for key in ("top1", "seen_docs", "unseen_docs", "diff_easy", "diff_medium", "diff_hard"):
            vals = [r[key] for r in rs if r[key] is not None]
            summary[name][key] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)} if vals else None
    avg = {n: np.mean(v, axis=0) for n, v in per_q.items()}
    comparisons = {
        "C_vs_A": _bootstrap_diff(avg["A_real_only"], avg["C_real_plus_filtered"]),
        "C_vs_A2_count_matched": _bootstrap_diff(avg["A2_real_upsampled_count_matched"], avg["C_real_plus_filtered"]),
        "C_vs_B2_size_matched_unfiltered": _bootstrap_diff(avg["B2_real_plus_unfiltered_size_matched"], avg["C_real_plus_filtered"]),
        "B_all_vs_A": _bootstrap_diff(avg["A_real_only"], avg["B_real_plus_unfiltered_all"]),
        "D_vs_A": _bootstrap_diff(avg["A_real_only"], avg["D_filtered_synthetic_only"]),
    }
    base = tfidf_baseline(docs, test)
    return {
        "setup": {"seeds": seeds, "real_seed_examples": len(real), "filtered_synthetic": len(fil),
                  "unfiltered_synthetic": len(unf), "golden_test_questions": len(test),
                  "golden_seen_docs": sum(t["doc_seen_in_training"] for t in test),
                  "golden_unseen_docs": sum(not t["doc_seen_in_training"] for t in test),
                  "golden_difficulty": {lv: sum(t["difficulty"] == lv for t in test) for lv in ("easy", "medium", "hard")},
                  "model": "SGD logistic ranker, hashed token-pair features, 15 epochs, alpha=1e-5, balanced classes",
                  "untrained_tfidf_baseline_top1": round(float(np.mean(base)), 4)},
        "groups": summary,
        "comparisons": comparisons,
    }


def save(result: dict, path: Path) -> None:
    path.write_text(json.dumps(result, indent=2))
