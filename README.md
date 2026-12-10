# Synthetic Data Factory for LLM Training and Evaluation

A controlled pipeline for generating, validating, reviewing, and versioning synthetic text data for supervised fine-tuning (SFT), preference training, and evaluation. The goal is to improve data coverage and training utility without allowing low-quality, repetitive, misleading, or unsafe synthetic examples to contaminate a dataset.

> **Project status:** Implemented as an offline reference pipeline (v0.1.0). Every stage below runs, is tested (27 tests), and has measured results in [Section 17](#17-measured-results-v010). The generator, the "real" data and the human reviewers are **simulated** (see [What is simulated](#what-is-simulated)), so the numbers show that the controls work and how big their effects are in this setup. They are not claims about any production LLM.

## Quickstart

```bash
pip install -e ".[dev]"
bash scripts/run_all.sh        # builds the corpus, runs every stage, the report, the experiment and the tests (~40 s on 2 CPUs)
```

Outputs: `data/releases/support-synthetic/0.1.0/` (immutable release + manifest), `reports/quality_report.md`, `reports/mixture-experiments/results.md` and its charts.

## What is simulated

| Component | In this implementation | Swap-in for real use |
|---|---|---|
| Source documents | 24 fictional policy documents for an invented company (`src/sdf/sources.py`), one fact per sentence, some with a superseded (outdated) value as a built-in distractor | Approved internal documents |
| Generator | Deterministic template engine (`sdf-template-generator`) with **fault injection** that mimics LLM failure modes: hallucinated values, wrong evidence, superseded values, truncation, malformed records, exact/near duplicates, PII leaks, rate-limit errors | Approved LLM API or Transformers model behind the same `_call_backend` interface |
| Ground truth | Each injected fault is logged to a sidecar file (`data/staging/_ground_truth/`) that the pipeline checks never read. It is used only to *measure* the detectors and to drive the simulated reviewers. It is never released | Labelled review samples |
| Human reviewers | Simulated panel: 2 reviewers + adjudicator who judge from ground truth and make independent random errors (5% / 2%) | Argilla / Label Studio queue |
| "Real" data | 60 examples from a separately authored question pool, phrased differently from the generator's templates | Human-annotated data |
| Golden test set | 432 questions from a third, disjoint pool of phrasings, covering 16 generation documents + 8 held-out documents | Held-out benchmark |
| Downstream model | Linear ranker that picks the answer-bearing sentence (hashed token-pair features, SGD logistic loss) | SFT of an LLM on `sft.jsonl` |

## 1. Objectives

Build a synthetic data pipeline that can:

- Generate instruction-response examples from approved source material or task specifications.
- Create examples across difficulty levels, domains, and capability categories.
- Generate hard negatives and contrastive examples where appropriate.
- Validate structure, relevance, correctness, diversity, and safety.
- Detect duplicates and near-duplicates.
- Route uncertain or high-impact examples to human review.
- Preserve source provenance, generation prompts, model versions, and validation outcomes.
- Export curated datasets for SFT, preference optimization, or evaluation.
- Compare real-only training data with real-plus-synthetic mixtures.

Synthetic data should supplement trustworthy real data, not automatically replace it. A generated answer is not correct merely because another model produced it.

## 2. High-level workflow

```text
Approved sources / task specifications
              |
              v
      Source preparation
              |
              v
  Task and coverage planning
              |
              v
   Prompt/template selection
              |
              v
       Synthetic generation
              |
              v
     Schema and format checks
              |
              v
  Quality, safety, and relevance checks
       |              |
       v              v
  Duplicate checks   Risk / uncertainty
       |              |
       +-------+------+
               |
               v
        Human review queue
               |
               v
       Curated dataset release
               |
       +-------+---------+
       |                 |
       v                 v
   SFT dataset      Preference/eval data
       |                 |
       v                 v
   Fine-tuning       Benchmarking
       |                 |
       +--------+--------+
                |
                v
      Real-vs-synthetic analysis
```

## 3. Data generation modes

### 3.1 Source-grounded instruction generation

Generate questions and answers from approved documents or structured knowledge.

Recommended controls:

- Attach source IDs and relevant evidence spans to every generated item.
- Require answers to be supported by the supplied source.
- Allow an explicit “insufficient information” outcome.
- Reject examples that introduce facts not present in the source.
- Keep source text and generated output access-controlled.

### 3.2 Capability-focused generation

Generate examples for a defined capability, such as:

- Instruction following.
- Information extraction.
- Summarization.
- Multi-step question answering.
- Structured JSON generation.
- Classification and routing.
- Code explanation or transformation, if within project scope.

Each example should carry a task label and an expected output contract.

### 3.3 Difficulty-controlled generation

Use explicit difficulty definitions rather than relying only on a model's self-assigned label.

| Level | Example characteristics |
|---|---|
| Easy | Direct, single-step, explicit information |
| Medium | Paraphrased input, multiple relevant details, simple reasoning |
| Hard | Multi-hop evidence, distractors, constraints, or ambiguity handling |

Validate difficulty with test cases or reviewer judgments. Do not assume that longer prompts are inherently harder.

### 3.4 Hard negatives and contrastive examples

Generate plausible but incorrect alternatives for tasks where negative examples are useful.

Examples include:

- Incorrect extraction values.
- Answers contradicted by source evidence.
- Responses that miss one required constraint.
- Retrieval passages that are topically related but do not answer the question.

Store the reason an item is negative. Avoid teaching the model that arbitrary or subtly false answers are acceptable.

### 3.5 Preference pairs

For preference optimization, create candidate responses to the same prompt and record a justified preference.

```json
{
  "prompt": "Explain the policy using only the supplied context.",
  "chosen": "The policy states that ...",
  "rejected": "The policy also allows ...",
  "preference_reason": "The rejected answer adds a claim not supported by the context.",
  "source_ids": ["policy_17"],
  "review_status": "pending"
}
```

Preference labels should be supported by a rubric and, for important data, human review. Do not use model-generated preference labels as unquestioned ground truth.

## 4. Quality control pipeline

### 4.1 Structural validation

Check:

- Required fields and data types.
- Empty or truncated inputs and outputs.
- Maximum length and token constraints.
- Valid JSON or other required output formats.
- Consistent task labels and metadata.
- Valid source references and generation records.

Use Pydantic or JSON Schema for record validation.

### 4.2 Relevance and answer quality

Evaluate whether:

- The response answers the instruction.
- The answer is supported by source evidence when grounding is required.
- Required constraints and output formats are satisfied.
- The example is useful for the intended training objective.
- The answer does not add unsupported details.

Combine deterministic checks, task-specific validators, model-assisted review, and human sampling.

### 4.3 Exact and semantic deduplication

Use two stages:

1. **Exact deduplication:** Normalize text and compare hashes.
2. **Near-duplicate detection:** Use embeddings or similarity methods to find paraphrased duplicates.

Keep a record of which examples were grouped or removed. Similarity thresholds must be tested on representative data; a high similarity score does not always mean two examples are redundant.

### 4.4 Safety and privacy checks

For approved datasets, define checks appropriate to the data and application:

- Detect likely personal or sensitive information.
- Apply approved redaction or exclusion policies.
- Flag unsafe instructions or responses for review.
- Prevent secrets and credentials from entering generated records.
- Restrict source and output access.
- Record validation outcomes without unnecessarily copying sensitive content into logs.

A detector can miss sensitive data and can also flag harmless text. Treat automated detection as a control that requires validation, not a guarantee.

### 4.5 Diversity and coverage

Measure coverage across:

- Task categories.
- Domains and source groups.
- Difficulty levels.
- Languages, if supported.
- Input lengths and output formats.
- Common and rare task patterns.

Use coverage reports to identify gaps. Do not optimize diversity metrics in a way that rewards irrelevant or low-quality examples.

### 4.6 Human review

Send examples to review when:

- Automated checks disagree.
- Source grounding is uncertain.
- The example is safety-sensitive.
- A preference label is ambiguous.
- The example is unusually difficult or high value.

Capture reviewer ID, rubric version, decision, reason, timestamp, and adjudication status. Support accept, reject, and edit outcomes.

## 5. Provenance and versioning

Every generated record should be traceable to:

- Source dataset/document IDs and versions.
- Source excerpt or evidence references, where permitted.
- Generation model and immutable revision.
- Prompt/template version.
- Generation parameters.
- Timestamp and pipeline version.
- Validation checks and results.
- Human review outcome.
- Final dataset release and split assignment.

Do not overwrite released datasets. Publish immutable versions with manifests and checksums. Record transformations so a dataset can be rebuilt or audited.

## 6. Suggested record schema

```json
{
  "example_id": "synthetic_000001",
  "task": "grounded_question_answering",
  "input": "What does the supplied document say about retention?",
  "output": "The retention period is defined in section 4.",
  "source_ids": ["policy_doc_17"],
  "evidence_ids": ["policy_doc_17_section_4"],
  "difficulty": "medium",
  "generation": {
    "model": "approved-generator-model",
    "model_revision": "immutable-revision",
    "prompt_version": "grounded-qa-v1",
    "temperature": 0.2
  },
  "quality": {
    "schema_valid": true,
    "grounding_status": "pending",
    "duplicate_status": "not_checked",
    "safety_status": "not_checked"
  },
  "review": {
    "status": "pending",
    "reviewer_id": null
  },
  "dataset_version": "synthetic-sft-v0.1"
}
```

This schema is illustrative. Adapt fields and privacy controls to the task and storage environment.

## 7. Suggested architecture

```text
synthetic-data-factory/
├── configs/
│   ├── generation/
│   ├── prompts/
│   ├── quality/
│   └── exports/
├── schemas/
├── src/
│   ├── sources/
│   ├── planning/
│   ├── generation/
│   ├── validation/
│   ├── deduplication/
│   ├── safety/
│   ├── review/
│   ├── versioning/
│   ├── export/
│   └── analysis/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
├── data/
│   ├── raw/
│   ├── staging/
│   └── releases/
├── reports/
├── scripts/
├── pyproject.toml
└── README.md
```

Do not commit proprietary source data, generated sensitive data, credentials, or model access tokens.

## 8. Suggested technology stack

| Layer | Suggested tools |
|---|---|
| Pipeline | Python, Pydantic |
| Data processing | Pandas, Hugging Face Datasets, PyArrow |
| Storage | JSONL, Parquet, PostgreSQL, object storage |
| Generation | Approved LLM API or Transformers-based model |
| Embeddings | Sentence Transformers or an approved embedding endpoint |
| Deduplication | Hashing, MinHash/LSH or embedding similarity |
| Review | Argilla or Label Studio |
| Experiment tracking | ClearML or MLflow |
| API | FastAPI |
| Testing | Pytest |
| Packaging | Docker |

Start with a local, reproducible pipeline. Add Spark or Ray only when dataset size and throughput justify distributed processing.

## 9. Example generation configuration

```yaml
generation:
  task: grounded_question_answering
  target_count: 1000
  difficulty_distribution:
    easy: 0.40
    medium: 0.40
    hard: 0.20
  model:
    name: "<approved-generator-model>"
    revision: "<immutable-revision>"
  prompt:
    template: grounded-qa-v1
  parameters:
    temperature: 0.2
    max_new_tokens: 512

quality:
  require_source_evidence: true
  exact_deduplication: true
  semantic_deduplication: true
  human_review_sample_rate: 0.10

output:
  format: jsonl
  dataset_name: support-synthetic
  version: "0.1.0"
```

The values are examples, not universal defaults. Validate the configuration and tune it for the generator, domain, and task.

## 10. Example CLI design

Implemented. `synthetic-factory` is installed by `pip install -e .`; `python -m sdf.cli` works without installing. Every stage reads and writes JSONL in `data/staging/`.

```bash
# Build and validate the source corpus
synthetic-factory source build
synthetic-factory source validate --path data/raw/corpus.jsonl

# Generate candidate examples
synthetic-factory generate --config configs/generation/grounded-qa.yaml

# Run quality checks
synthetic-factory validate --config configs/generation/grounded-qa.yaml

# Find exact and near duplicates
synthetic-factory deduplicate --config configs/generation/grounded-qa.yaml

# Route to review and apply decisions, then write an immutable release (JSONL + Parquet + manifest)
synthetic-factory review --config configs/generation/grounded-qa.yaml
synthetic-factory export --config configs/generation/grounded-qa.yaml
synthetic-factory verify-release --path data/releases/support-synthetic/0.1.0

# Quality report and the real-vs-synthetic experiment
synthetic-factory report
synthetic-factory analyze-mixture --seeds 10 --results reports/mixture-experiments
```

Note: stages take `--config` (input and output paths come from the config) rather than the `--input` flags in the original design.

## 11. Testing strategy

- Test schema validation, missing fields, malformed records, and Unicode.
- Test exact deduplication with known duplicate fixtures.
- Evaluate semantic deduplication against a manually labeled similarity sample.
- Test that source IDs and evidence references survive every transformation.
- Test generator timeouts, rate limits, retries, and partial batch failures.
- Test that failed quality checks prevent release when configured as blocking.
- Test deterministic transformations and immutable release manifests.
- Test privacy filters using approved synthetic test cases.
- Test export compatibility with the intended SFT/evaluation trainer.

## 12. Experiment: does synthetic data help?

The most important portfolio experiment is a controlled comparison.

### Experimental groups

| Group | Training data |
|---|---|
| A — Baseline | Real data only |
| B — Mixed | Same real data plus a controlled synthetic-data fraction |
| C — Filtered mixed | Real data plus synthetic data after stricter quality/review filtering |

Keep the base model, training steps, optimizer, learning rate, token budget, and evaluation protocol as consistent as possible. If the total number of training tokens differs, document it and consider a token-matched control.

### Evaluate

- Held-out golden-set quality.
- Seen versus unseen performance.
- Per-task and per-domain performance.
- Factuality and source-grounding quality.
- Instruction and format adherence.
- Safety and privacy test outcomes.
- Training time, tokens, and compute cost.

### Analyze

- Does synthetic data improve the target capability?
- Does it harm generalization or increase repetitive behavior?
- Which synthetic categories contribute value?
- Does human filtering improve results?
- What synthetic-data ratio works best for this dataset and task?

Do not claim synthetic data improves a model unless the controlled evaluation supports that conclusion.

## 13. Recommended implementation roadmap

### Phase 1 — Minimal reliable generator
- Define source and output schemas.
- Build one source-grounded generation task.
- Store prompt/model metadata.
- Add schema validation and JSONL export.

### Phase 2 — Quality and deduplication
- Add deterministic checks and source-grounding validation.
- Implement exact deduplication.
- Add semantic similarity analysis and inspect false positives.
- Produce quality and rejection reports.

### Phase 3 — Review and governance
- Add a human review workflow.
- Track reviewer decisions and rubric versions.
- Add provenance manifests and immutable dataset releases.
- Add privacy and safety checks appropriate to the domain.

### Phase 4 — Coverage and advanced data
- Add difficulty-controlled generation.
- Add hard negatives and preference-pair generation.
- Add coverage and diversity reports.
- Calibrate model-assisted quality checks against human judgments.

### Phase 5 — Training experiments
- Export SFT-compatible data.
- Train a real-only baseline and synthetic-mixed variants.
- Evaluate with a separate held-out benchmark.
- Publish experiment results and limitations.

## 14. Success criteria

A credible implementation should demonstrate:

- Every output can be traced to its source, generator, prompt, and pipeline version.
- Invalid, duplicate, or rejected examples do not silently enter released datasets.
- Human reviewers can inspect and override uncertain automated decisions.
- Dataset releases are immutable and reproducible.
- Synthetic examples are evaluated on quality and coverage, not just generated volume.
- A controlled experiment measures whether synthetic data improves downstream performance.

## 15. Resume evidence to collect

Only include results actually measured:

- Number of candidate and accepted examples.
- Schema failure and rejection rates.
- Exact and near-duplicate rates.
- Grounding acceptance rate from reviewed samples.
- Human review acceptance and disagreement rates.
- Coverage by task and difficulty.
- Generation throughput, latency, and cost.
- Dataset lineage/provenance coverage.
- Real-only versus synthetic-mixed model performance.

## 16. Responsible use

Use only sources approved for the intended purpose and respect licensing and usage restrictions. Do not use synthetic generation to disguise restricted source material or fabricate provenance. Keep generated data clearly labeled, protect personal information, and retain enough metadata to audit the pipeline. Review high-impact or safety-sensitive examples with humans.

## 17. Measured results (v0.1.0)

All figures come from `bash scripts/run_all.sh` (config `configs/generation/grounded-qa.yaml`, generator seed 2026). Full tables: [`reports/quality_report.md`](reports/quality_report.md) and [`reports/mixture-experiments/results.md`](reports/mixture-experiments/results.md). Read them with [What is simulated](#what-is-simulated) in mind.

### 17.1 Pipeline funnel

| Metric | Value |
|---|---|
| Candidates generated | 496 (plan requested 500, see the coverage gap below) |
| Released | 320 (64.5%) |
| Schema failures | 10 (2.0%) |
| Exact / near duplicates removed | 33 (6.7%) / 29 (5.8%) |
| Auto-rejected as ungrounded / truncated | 30 / 13 |
| Routed to review | 274 (55.2%): accepted 206, edited 7, rejected 61 |
| Bad examples* in candidates → in release | 18.4% → **0.6%** (2 of 320, both wrong-evidence) |
| Unredacted PII in release | 0 (7 leaks redacted, then fixed by reviewer edit) |
| Clean candidates kept | 95.1% (16 lost: 15 to simulated reviewer error, 1 natural duplicate) |
| Reviewer disagreement on double-reviewed items | 9.4% (5 of 53, adjudicated) |
| Provenance coverage of released records | 100% (source + version, generator + revision, prompt version, timestamps, pipeline version, review outcome, dataset version) |
| Generator transient errors | 3, all recovered by retry; 0 lost items |
| Release integrity | `verify-release` OK; rebuilding from the same config produces byte-identical files (tested) |

*Bad = hallucinated value, wrong evidence, superseded value or truncated.

### 17.2 How well each control works (vs. injected ground truth)

| Control | Precision | Recall | Takeaway |
|---|---|---|---|
| Grounding check (hallucinated values) | 1.00 | 1.00 (30/30) | Very reliable for values that look like numbers or names. It cannot catch an answer that is grounded but answers the wrong question |
| PII redaction | 1.00 | 1.00 (7/7) | Only covers the patterns that were injected. Real PII is more varied |
| Exact dedup | 0.97 | 1.00 | The single "false positive" is a real repeat the generator produced on its own |
| Near dedup (Jaccard ≥ 0.6) | 1.00 | 1.00 | Threshold picked from the sweep on this same data. Below 0.5, distinct questions that share a document title start to merge (FP 35 at 0.5, 300 at 0.4) |
| Lexical relevance judge | 0.16 | 0.96 | **Weakest control.** It catches wrong or superseded evidence but flags about 64% of what reaches it, because paraphrased questions often share no words with their evidence. Most of the review load comes from here |

Wrong-evidence and superseded-value errors pass every automated check. Only review removed them (46 of 48), so the human review stage is essential, not optional, for this failure type.

### 17.3 Does synthetic data help? (10 seeds)

![Group results](reports/mixture-experiments/groups_top1.png)

| Group | Train examples | Top-1 on golden set | Held-out docs | Hard (distractor) |
|---|---|---|---|---|
| A: real only | 60 | 39.1% ± 2.3 | 39.5% | 38.8% |
| A2: real upsampled (count-matched control) | 360 | 39.4% ± 2.0 | 39.0% | 37.9% |
| B: real + all unfiltered synthetic | 546 | 51.3% ± 1.8 | 51.0% | 48.0% |
| B2: real + unfiltered, size-matched to C | 380 | 50.2% ± 2.3 | 49.0% | 48.6% |
| **C: real + filtered synthetic** | 380 | **57.2% ± 1.4** | 56.7% | 56.4% |
| D: filtered synthetic only | 320 | 56.2% ± 1.9 | 54.7% | 53.9% |
| Untrained TF-IDF baseline | 0 | 33.6% | | |

Paired bootstrap over the 432 test questions (95% CI):

- **C vs A: +18.1 pts [+14.0, +22.3].** In this setup, filtered synthetic data clearly improves the target capability.
- **C vs A2: +17.8 pts [+13.5, +22.1].** The gain is not just a result of more training steps on the same data.
- **C vs B2: +7.0 pts [+4.2, +9.8].** With the data volume held equal, filtering and review are worth about 7 points.
- B vs A: +12.2 pts. Unfiltered synthetic data still helps here, but adding 166 more unfiltered examples (B) does not catch up with C.
- D vs A: +17.1 pts. With 320 filtered synthetic examples, the 60 real examples add only about 1 point.

Generalization: the gains hold on the 8 documents that were never used for generation (56.7% vs 39.5%), and on hard questions with a superseded distractor (56.4% vs 38.8%).

![Mixture sweep](reports/mixture-experiments/mixture_sweep.png)

Ratio: filtered data saturates at about 80 to 160 synthetic examples per 60 real ones (56.6–57.1%). Unfiltered data levels off near 48–50% at every amount tested.

### 17.4 Coverage and advanced data

- Released coverage: 8 capabilities (33–50 examples each), easy 35 / medium 209 / hard 76, 21 "insufficient information" examples, all 16 approved documents (14–26 per document).
- **Coverage gap found by the planner:** the approved documents only support 60 unique "easy" slots, so the README's original 40/40/20 easy/medium/hard target could not be met without repeating examples. The config uses 12/62/26 instead, and the plan records any shortfall (hard: 124 requested, 120 available) rather than padding with repeats.
- Release also contains 299 preference pairs (151 unsupported-claim, 76 superseded-fact, 72 missing-attribution), each with a stated reason, plus retrieval hard negatives for every answerable example.

### 17.5 Limitations

- The generator, reviewers and "real" data are simulated, and the downstream model is a linear ranker, not a fine-tuned LLM. Absolute accuracies (about 57% at best) mainly reflect a lexical model facing paraphrased test questions. The relative comparisons are the result.
- Fault rates were chosen by hand. With a real LLM the mix of errors, and therefore the value of each control, will differ. Re-measure on labelled review samples.
- The near-dup threshold was tuned on the same run that it is reported on.
- Not measured: repetitive or degenerate model behavior, safety beyond PII patterns, generation latency and cost (the template engine takes milliseconds and costs nothing, which says nothing about a real API).

### 17.6 Resume evidence (measured)

Built a synthetic-data pipeline with grounding, dedup, PII, relevance and review controls that cut bad examples from 18.4% of candidates to 0.6% of the release while keeping 95% of clean examples, with 100% provenance coverage and byte-reproducible releases. In a controlled 10-seed experiment, filtered synthetic data improved held-out evidence-selection accuracy by 18 points over real-only training, and filtering was worth 7 points at equal data volume. *(Simulated generator and reviewers; see "What is simulated".)*
