# Real vs. synthetic mixture experiment

Seeds: 10. Real seed examples: 60. Filtered synthetic: 320. Unfiltered (schema-valid) synthetic: 486. Golden test questions: 432 (288 on documents used for generation, 144 on 8 held-out documents).

Model: SGD logistic ranker, hashed token-pair features, 15 epochs, alpha=1e-5, balanced classes. Untrained TF-IDF baseline: 33.6%.

| Group | Train examples | Top-1 | Seen docs | Unseen docs | Hard |
|---|---|---|---|---|---|
| A  Real only | 60 | 39.1% ± 2.3% | 38.9% ± 2.5% | 39.5% ± 2.5% | 38.8% ± 5.8% |
| A2 Real, upsampled (count-matched) | 360 | 39.4% ± 2.0% | 39.6% ± 2.1% | 39.0% ± 2.1% | 37.9% ± 6.3% |
| B  Real + all unfiltered synthetic | 546 | 51.3% ± 1.8% | 51.5% ± 2.4% | 51.0% ± 1.4% | 48.0% ± 3.8% |
| B2 Real + unfiltered (size-matched) | 380 | 50.2% ± 2.3% | 50.8% ± 2.6% | 49.0% ± 3.1% | 48.6% ± 3.0% |
| C  Real + filtered synthetic | 380 | 57.2% ± 1.4% | 57.5% ± 1.8% | 56.7% ± 1.8% | 56.4% ± 2.1% |
| D  Filtered synthetic only | 320 | 56.2% ± 1.9% | 57.0% ± 2.3% | 54.7% ± 2.3% | 53.9% ± 2.8% |
| sweep_filtered_40 | 100 | 52.1% ± 2.8% | 53.4% ± 2.7% | 49.5% ± 4.3% | 52.0% ± 3.7% |
| sweep_unfiltered_40 | 100 | 48.0% ± 5.6% | 48.3% ± 6.0% | 47.4% ± 5.4% | 46.8% ± 6.4% |
| sweep_filtered_80 | 140 | 56.6% ± 2.1% | 58.0% ± 2.8% | 53.9% ± 2.7% | 55.8% ± 3.7% |
| sweep_unfiltered_80 | 140 | 48.5% ± 3.9% | 49.0% ± 4.3% | 47.6% ± 3.6% | 50.1% ± 2.9% |
| sweep_filtered_160 | 220 | 57.1% ± 2.3% | 57.7% ± 2.1% | 56.0% ± 3.2% | 58.1% ± 4.1% |
| sweep_unfiltered_160 | 220 | 50.3% ± 3.9% | 50.9% ± 3.6% | 49.3% ± 5.0% | 46.9% ± 6.6% |
| sweep_filtered_240 | 300 | 56.6% ± 2.5% | 57.0% ± 2.9% | 55.8% ± 2.6% | 57.9% ± 3.4% |
| sweep_unfiltered_240 | 300 | 48.8% ± 3.3% | 49.2% ± 3.4% | 47.9% ± 3.4% | 46.9% ± 4.1% |

## Paired comparisons (bootstrap over test questions, 95% CI)

| Comparison | Difference (pts) | 95% CI |
|---|---|---|
| C_vs_A | +18.1 | [+14.0, +22.3] |
| C_vs_A2_count_matched | +17.8 | [+13.5, +22.1] |
| C_vs_B2_size_matched_unfiltered | +7.0 | [+4.2, +9.8] |
| B_all_vs_A | +12.2 | [+8.4, +16.2] |
| D_vs_A | +17.1 | [+12.6, +21.7] |
