# From fine-tuning to a frozen decision

Can a model recover dictionary-based DGA names while retaining character-based recall and limiting false positives? The team separated three decisions across different [data splits](dataset.md) to keep the final evaluation out of model selection.

![Training and development feed policy selection. A frozen decision feeds the locked evaluation and a separate benchmark.](../assets/architecture/ml-pipeline.svg)

## 1. Train three candidates

Transfer learning reuses representations learned by a pretrained model through its saved weights. The team used **fine-tuning** to update all layers of the inherited CNN-LSTM on the V3 training set. Each run began with fresh optimizer state. The [candidate designs](model-evolution.md) vary the starting weights, learning rate and training weights.

The [training protocol](../research/03_TRAINING_V3/source/dga-training/experiments/v3-learning-20261013-01/training_protocol_v3.json) specifies Adam, binary cross-entropy, a batch size of 128 and at most 15 epochs on CPU.

### Weighting by source and kind

In [train_v3.py](../research/03_TRAINING_V3/source/dga-training/experiments/v3-learning-20261013-01/train_v3.py), `build_sample_weights` groups rows by kind and source variant. For a split of size `N`, each row in group `g` gets weight `N × target_mass(g) / count(g)`. Weights average one across the split. This controls how strongly the examples enter the loss. Their actual loss also depends on the model's errors.

| Training recipe | Non-DGA proxy | Character DGA | Dictionary DGA |
| --- | ---: | ---: | ---: |
| C0 · equal mass per positive variant | 50% | 10% | 40% |
| C1 and C2 · equal mass per positive kind | 50% | 25% | 25% |

The control divides the positive half of the weight equally among training variants. Dictionary variants are more numerous, so they receive a larger combined share. The balanced recipe assigns each positive kind a quarter of the total, then divides that share evenly among its variants.

## 2. Pick one checkpoint per run

Development loss uses the same balanced recipe across all three runs. The trainer keeps the minimum weighted development loss, choosing the earliest epoch on ties. Early stopping allows three epochs without improvement. The [epoch histories](model-evolution.md#v3-checkpoints) show why the last epoch and selected checkpoint can differ. The trainer leaves the decision threshold unset.

## 3. Select the candidate and threshold together

The [policy selector](../research/03_TRAINING_V3/source/dga-training/experiments/v3-learning-20261013-01/select_policy_v3.py) uses **unweighted counts** on the same policy-validation cohort for each model. It starts at zero and tests the next representable binary64 value above each distinct score. This moves tied scores together under the `>=` rule.

The [predeclared policy](../research/03_TRAINING_V3/source/dga-training/experiments/v3-learning-20261013-01/policy_protocol_v3.json) requires all four conditions on the same split.

| Measure | Requirement |
| --- | --- |
| Proxy false positive rate | At most 1%, or 150 of 15,000 proxies |
| Character recall | At least Legacy at 0.5, or 2,333 of 2,400 |
| Dictionary micro recall | At least V2 at its fixed threshold, or 6,210 of 7,200 |
| Dictionary macro recall | At least the V2 mean across source variants, 86.25% |

Eligible choices rank by higher dictionary macro recall, higher micro recall, then fewer false positives. Candidate ID and the lowest representative threshold resolve remaining ties. If no choice qualifies, selection stops. The [selection summary](../research/04_EVALUATION_RESULTS/policy_validation/selection_summary.json) identifies C1 as the only eligible candidate.

## 4. Freeze before evaluation

The [policy extract](../publication/derived/winner_policy_public.json) binds the checkpoint, encoder and threshold to the selected decision. The worker compares the unrounded score promoted to binary64 using `score >= 0.883524000644684`. Rounding the threshold or comparing in lower precision can alter a boundary decision.

Under the [holdout protocol](../research/03_TRAINING_V3/source/dga-training/experiments/v3-learning-20261013-01/holdout_protocol_v3.json), the [evaluator](../research/03_TRAINING_V3/source/dga-training/experiments/v3-learning-20261013-01/evaluate_holdout_v3.py) scored the frozen winner alone. No retraining or threshold adjustment followed from that split. The [evaluation report](evaluation.md) keeps the subsequent benchmark separate.
