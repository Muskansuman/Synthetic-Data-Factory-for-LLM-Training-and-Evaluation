# Synthetic-Data-Factory-for-LLM-Training-and-Evaluation# Synthetic Data Factory for LLM Training and Evaluation

A controlled pipeline for generating, validating, reviewing, and versioning synthetic text data for supervised fine-tuning (SFT), preference training, and evaluation. The goal is to improve data coverage and training utility without allowing low-quality, repetitive, misleading, or unsafe synthetic examples to contaminate a dataset.

> **Project status:** Proposed portfolio project. The workflow, modules, schemas, and commands below are a design blueprint until implemented and validated.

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

These are proposed commands; they do not exist until implemented.

```bash
# Validate source records
synthetic-factory source validate --path data/source.jsonl

# Generate candidate examples
synthetic-factory generate --config configs/generation/grounded-qa.yaml

# Run quality checks
synthetic-factory validate --input data/staging/candidates.jsonl

# Find exact and near duplicates
synthetic-factory deduplicate --input data/staging/validated.jsonl

# Export a reviewed dataset
synthetic-factory export --version 0.1.0 --format parquet

# Compare real-only and mixed-data experiments
synthetic-factory analyze-mixture --results reports/mixture-experiments/
```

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
