# Evaluation results

The historical records answer three different questions. Policy validation compares models and selects a decision rule. The locked holdout measures that rule once. A separate benchmark tests the same frozen model under a different mix of known families. All figures below come from saved aggregates. Percentages are rounded for display.

## Metric definitions

- **Recall** is `TP / (TP + FN)` within the named DGA group.
- **Dictionary micro recall** pools dictionary examples. **Macro recall** averages the individual source-variant recalls with equal weight. Both agree on the policy and locked splits because each of six variants contributes 1,200 names.
- **Proxy false positive rate (FPR)** is `FP / (TN + FP)` among ranked proxy names. It cannot estimate a deployment's alert volume by itself.

The intervals below are nominal two-sided 95% Wilson intervals for proportions, as recorded in the historical summaries. They do not account for all dependencies between generated names. A mean across variants does not receive a binomial interval.

## Policy validation

All three rows use the **same 24,600 names**. Legacy and V2 use fixed thresholds. V3 selected its candidate and threshold on this split, so this comparison has a selection advantage for V3.

![Recall by DGA kind and false positive rate on the same policy-validation cohort](../assets/charts/model-comparison.svg)

| Model | Threshold | Character recall | Dictionary micro recall | Proxy FPR | FP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy | 0.5 | 97.2083% | 12.2917% | 1.7267% | 259 |
| V2 | 0.9293439388275148 | 95.9167% | 86.2500% | 1.3467% | 202 |
| V3 C1 | 0.883524000644684 | 98.3333% | 88.3056% | 0.9867% | 148 |

The [baseline metrics](../research/04_EVALUATION_RESULTS/policy_validation/baseline_metrics.json) and [selection summary](../research/04_EVALUATION_RESULTS/policy_validation/selection_summary.json) use 2,400 character names, 7,200 dictionary names and 15,000 proxies. Among the [three V3 candidates](model-evolution.md), only C1 met all gates. The 1% proxy FPR rule applied to the point estimate.

**Which decisions changed?** On dictionary names, C1 detected 380 cases that V2 missed and missed 232 that V2 detected. That is a net gain of 148 detections. Results varied by source. For Gozi RFC4343, C1 recovered 21 cases and lost 78 relative to V2. The [paired comparisons](../research/04_EVALUATION_RESULTS/policy_validation/paired_comparisons.json) preserve both directions of change.

## Locked holdout

Only frozen C1 was evaluated on these **24,600 names**. The threshold stayed fixed at `0.883524000644684`. Rows represent the actual labels and columns the predictions.

![Locked holdout confusion matrix with actual labels as rows and predicted labels as columns](../assets/charts/locked-holdout-confusion-matrix.svg)

| Actual group | Predicted non-DGA proxy | Predicted DGA |
| --- | ---: | ---: |
| Non-DGA proxy | 14,870 TN | 130 FP |
| DGA | 903 FN | 8,697 TP |

| Metric | Count | Estimate | 95% interval |
| --- | ---: | ---: | ---: |
| Character recall | 2,359 / 2,400 | 98.2917% | 97.69%–98.74% |
| Dictionary micro recall | 6,338 / 7,200 | 88.0278% | 87.26%–88.76% |
| Proxy FPR | 130 / 15,000 | 0.8667% | 0.73%–1.03% |

The [evaluation summary](../research/04_EVALUATION_RESULTS/locked_holdout/evaluation_summary.json) identifies the frozen decision. The [holdout metrics](../research/04_EVALUATION_RESULTS/locked_holdout/holdout_metrics.json) show that Gozi RFC4343 accounted for 313 of 862 dictionary misses. Its recall was 887/1,200, or 73.92%. The proxy FPR point estimate was below 1%, but its interval extends above 1%.

## Additional benchmark

The separate **20,000-name** benchmark used known families. It included 5,000 character names, 5,000 dictionary names and 10,000 proxies. All dictionary names came from Gozi.

![Separate benchmark results with Gozi RFC4343 as the weakest dictionary variant](../assets/charts/additional-benchmark.svg)

| Actual group | Predicted non-DGA proxy | Predicted DGA |
| --- | ---: | ---: |
| Non-DGA proxy | 9,906 TN | 94 FP |
| DGA | 797 FN | 9,203 TP |

| Metric | Count | Estimate | 95% interval |
| --- | ---: | ---: | ---: |
| Character recall | 4,920 / 5,000 | 98.40% | 98.01%–98.71% |
| Dictionary micro recall | 4,283 / 5,000 | 85.66% | 84.66%–86.60% |
| Proxy FPR | 94 / 10,000 | 0.94% | 0.77%–1.15% |

The [aggregate extract](../publication/derived/benchmark_metrics_public.json) and [historical recount](../research/04_EVALUATION_RESULTS/additional_benchmark_20000/historical_review/RECOUNT_SAVED_RESULTS.json) agree on the matrix. The [variant counts](../research/04_EVALUATION_RESULTS/additional_benchmark_20000/analysis/metrics_by_variant.csv) show 1,239 detections out of 1,666 Gozi RFC4343 names. That is **74.37% recall**, with 427 of the 717 dictionary misses in this one variant.

Keep the benchmark and holdout separate. Their different populations, shared inputs and [unresolved overlap](limitations.md) prevent interpreting the combined counts as independent observations.
