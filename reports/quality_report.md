# Pipeline quality report

All numbers measured on one run of the simulated generator (see README, 'What is simulated').

## Funnel

| Metric | Value |
|---|---|
| Candidates generated | 496 |
| Released | 320 (64.5%) |
| Schema failure rate | 2.0% |
| Exact-duplicate rate | 6.7% |
| Near-duplicate rate | 5.8% |
| Bad examples in candidates (hallucinated / wrong evidence / superseded / truncated) | 18.4% |
| Bad examples in release | 2 (0.6%) |
| Unredacted PII in release | 0 |
| Clean candidates retained | 95.1% |
| Provenance coverage of released records | 100% |
| Routed to review | 274 (55.2%) |
| Review acceptance rate (accept+edit) | 77.7% |
| Reviewer disagreement (double-reviewed) | 9.4% of 53 |

## Detector precision / recall (vs. injected ground truth)

| Detector | Precision | Recall | TP | FP | FN |
|---|---|---|---|---|---|
| pii_redaction | 1.0 | 1.0 | 7 | 0 | 0 |
| grounding_check_vs_hallucinated_value | 1.0 | 1.0 | 30 | 0 | 0 |
| relevance_check_vs_wrong_or_superseded_evidence | 0.162 | 0.958 | 46 | 238 | 2 |
| exact_dedup_vs_injected | 0.97 | 1.0 | 32 | 1 | 0 |
| near_dedup_vs_injected | 1.0 | 1.0 | 29 | 0 | 0 |

## Where each injected fault ended up

| Fault | Outcomes |
|---|---|
| exact_dup | auto_rejected:exact_duplicate: 32 |
| hallucinated_value | auto_rejected:ungrounded: 30 |
| malformed | schema_rejected: 10 |
| near_dup | auto_rejected:near_duplicate: 29 |
| none | auto_rejected:exact_duplicate: 1, human_rejected: 15, released: 311 |
| pii_leak | released: 7 |
| superseded_value | human_rejected: 8 |
| truncated | auto_rejected:structural: 13 |
| wrong_evidence | human_rejected: 38, released: 2 |

## Near-duplicate threshold sweep (input Jaccard, word bigrams)

| Threshold | Precision | Recall | FP |
|---|---|---|---|
| 0.3 | 0.017 | 1.0 | 1666 |
| 0.4 | 0.085 | 1.0 | 300 |
| 0.5 | 0.444 | 1.0 | 35 |
| 0.6 | 0.903 | 1.0 | 3 |
| 0.7 | 0.923 | 0.857 | 2 |
| 0.8 | 0.944 | 0.607 | 1 |
| 0.9 | 1.0 | 0.214 | 0 |

## Relevance-check threshold sweep (items reaching review stage)

| Margin <= | Flagged | Flagged rate | Precision | Recall |
|---|---|---|---|---|
| -0.2 | 54 | 15.0% | 0.444 | 0.5 |
| -0.1 | 56 | 15.6% | 0.446 | 0.521 |
| -0.05 | 60 | 16.7% | 0.417 | 0.521 |
| 0.0 | 229 | 63.6% | 0.201 | 0.958 |
| 0.05 | 234 | 65.0% | 0.197 | 0.958 |
| 0.1 | 238 | 66.1% | 0.193 | 0.958 |
| 0.2 | 244 | 67.8% | 0.189 | 0.958 |

## Coverage of the release

Capability: approver 37, exceptions 33, limit 38, notice_deadline 40, owner 44, retention 41, review_cycle 50, storage 37

Difficulty: easy 35, hard 76, medium 209

Answerability: insufficient_info 21, answerable 299

Documents: 16 (min 14, max 26 examples per doc)

Plan shortfall: easy: requested 57, 60 unique available; medium: requested 294, 300 unique available; hard: requested 124, 120 unique available
