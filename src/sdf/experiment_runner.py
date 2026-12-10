"""Run the mixture experiment and write JSON, Markdown and charts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .analysis import run_experiment  # noqa: E402
from .sources import load_corpus  # noqa: E402
from .versioning import read_jsonl  # noqa: E402

LABELS = {
    "A_real_only": "A  Real only",
    "A2_real_upsampled_count_matched": "A2 Real, upsampled (count-matched)",
    "B_real_plus_unfiltered_all": "B  Real + all unfiltered synthetic",
    "B2_real_plus_unfiltered_size_matched": "B2 Real + unfiltered (size-matched)",
    "C_real_plus_filtered": "C  Real + filtered synthetic",
    "D_filtered_synthetic_only": "D  Filtered synthetic only",
}

INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
C_REAL, C_UNF, C_FIL = "#9aa4b2", "#d97a3a", "#2f6fb0"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x" if ax.get_ylabel() == "" else "y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def charts(res: dict, out: Path) -> list[Path]:
    g = res["groups"]
    paths = []
    names = list(LABELS)
    means = [g[n]["top1"]["mean"] for n in names]
    stds = [g[n]["top1"]["std"] for n in names]
    colors = [C_REAL, C_REAL, C_UNF, C_UNF, C_FIL, C_FIL]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    y = range(len(names))[::-1]
    ax.barh(list(y), means, xerr=stds, color=colors, height=0.6, error_kw={"ecolor": INK, "lw": 0.8, "capsize": 2})
    ax.set_yticks(list(y), [LABELS[n] for n in names], color=INK, fontsize=9)
    for yi, m, sd in zip(y, means, stds):
        ax.text(m + sd + 0.015, yi, f"{m:.1%}", va="center", fontsize=9, color=INK)
    base = res["setup"]["untrained_tfidf_baseline_top1"]
    ax.axvline(base, color=MUTED, ls="--", lw=0.8)
    ax.text(base + 0.008, -0.62, f"untrained TF-IDF baseline {base:.0%}", fontsize=8, color=MUTED, ha="left")
    ax.set_ylim(-0.8, len(names) - 0.5)
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("Top-1 evidence accuracy on golden test set (mean ± sd over seeds)", color=MUTED, fontsize=9)
    ax.set_title("Filtered synthetic data improves the downstream ranker", loc="left", color=INK, fontsize=11)
    ax.set_ylabel("")
    _style(ax)
    fig.tight_layout()
    p = out / "groups_top1.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=150)
    xs = [0, 40, 80, 160, 240]
    a = g["A_real_only"]["top1"]["mean"]
    for kind, col, lab in (("filtered", C_FIL, "Filtered synthetic"), ("unfiltered", C_UNF, "Unfiltered synthetic")):
        ys = [a] + [g[f"sweep_{kind}_{m}"]["top1"]["mean"] for m in xs[1:]]
        es = [g["A_real_only"]["top1"]["std"]] + [g[f"sweep_{kind}_{m}"]["top1"]["std"] for m in xs[1:]]
        ax.errorbar(xs, ys, yerr=es, color=col, marker="o", ms=4, lw=1.8, capsize=2, label=lab)
        ax.text(xs[-1] + 6, ys[-1], lab, color=col, fontsize=9, va="center")
    ax.set_xlim(-10, 310)
    ax.set_ylim(0.3, 0.7)
    ax.set_xlabel("Synthetic examples added to 60 real examples", color=MUTED, fontsize=9)
    ax.set_ylabel("Top-1 accuracy", color=MUTED, fontsize=9)
    ax.set_title("Same amount of data, cleaner data wins", loc="left", color=INK, fontsize=11)
    _style(ax)
    ax.grid(axis="y", color=GRID, lw=0.8)
    fig.tight_layout()
    p = out / "mixture_sweep.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)
    return paths


def markdown(res: dict) -> str:
    g, s, c = res["groups"], res["setup"], res["comparisons"]
    pct = lambda x: f"{x['mean']:.1%} ± {x['std']:.1%}" if x else "n/a"  # noqa: E731
    L = ["# Real vs. synthetic mixture experiment", "",
         f"Seeds: {s['seeds']}. Real seed examples: {s['real_seed_examples']}. Filtered synthetic: {s['filtered_synthetic']}. "
         f"Unfiltered (schema-valid) synthetic: {s['unfiltered_synthetic']}. Golden test questions: {s['golden_test_questions']} "
         f"({s['golden_seen_docs']} on documents used for generation, {s['golden_unseen_docs']} on 8 held-out documents).", "",
         f"Model: {s['model']}. Untrained TF-IDF baseline: {s['untrained_tfidf_baseline_top1']:.1%}.", "",
         "| Group | Train examples | Top-1 | Seen docs | Unseen docs | Hard |", "|---|---|---|---|---|---|"]
    for n in list(LABELS) + [k for k in g if k.startswith("sweep")]:
        x = g[n]
        L.append(f"| {LABELS.get(n, n)} | {x['train_examples']} | {pct(x['top1'])} | {pct(x['seen_docs'])} | "
                 f"{pct(x['unseen_docs'])} | {pct(x['diff_hard'])} |")
    L += ["", "## Paired comparisons (bootstrap over test questions, 95% CI)", "",
          "| Comparison | Difference (pts) | 95% CI |", "|---|---|---|"]
    for k, v in c.items():
        L.append(f"| {k} | {v['diff'] * 100:+.1f} | [{v['ci95'][0] * 100:+.1f}, {v['ci95'][1] * 100:+.1f}] |")
    return "\n".join(L) + "\n"


def run_and_report(cfg: dict, root: Path, out: Path, seeds: int) -> dict:
    out = root / out if not out.is_absolute() else out
    out.mkdir(parents=True, exist_ok=True)
    docs = load_corpus(root / cfg["sources"]["path"])
    o = cfg["output"]
    unf = read_jsonl(root / "data" / "staging" / "validated.jsonl")
    fil = read_jsonl(root / o["releases_dir"] / o["dataset_name"] / o["version"] / "train.jsonl")
    res = run_experiment(docs, cfg["generation"]["source_doc_ids"], unf, fil, seeds=seeds)
    (out / "results.json").write_text(json.dumps(res, indent=2))
    (out / "results.md").write_text(markdown(res))
    charts(res, out)
    return res
