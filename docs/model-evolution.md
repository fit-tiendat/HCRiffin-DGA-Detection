# Model lineage and checkpoint selection

**The V3 winner started directly from Legacy.** The team also tested whether transferring the V2 winner's weights would help. That branch produced C2.

![Legacy initializes V1, V2 from-original and V3 C0 and C1. V1 initializes V2 from-v1. V2 from-original initializes V3 C2.](../assets/architecture/model-lineage.svg)

## What the team inherited

The Legacy model learns local character patterns with 128 width-three convolution filters and combines them across a name with a 64-unit LSTM. The [architecture record](../research/04_EVALUATION_RESULTS/training/original_balanced_kinds/architecture.json) also specifies a 128-dimensional character embedding, max pooling, dropout and a sigmoid output. The [inherited encoder](../publication/derived/encoder_constants_public.py) maps 39 symbols into sequences of up to 82 positions. These files describe the structure and encoding, with trained weights kept private.

Transfer learning uses an existing model's learned weights as a starting point. Fine-tuning updates those weights on the new training data. The team checked for regressions on separate cohorts because fine-tuning can change earlier behavior.

## How the initialization branches differ

| Experiment | Starting checkpoint | Purpose or outcome |
| --- | --- | --- |
| [V1 CPU pilot](../research/03_TRAINING_V3/source/dga-training/train_candidate.py) | Legacy | Test the fine-tuning workflow |
| [V2 from-original](../research/03_TRAINING_V3/source/dga-training/v2_pipeline.py) | Legacy | Selected V2 winner |
| V2 from-v1 | V1 CPU pilot | Compare continued adaptation against a direct Legacy start |
| V3 C0 · `original_control` | Legacy | Control with equal weighting across positive variants |
| V3 C1 · `original_balanced_kinds` | Legacy | Balance the two positive kinds. Selected V3 winner |
| V3 C2 · `v2_balanced_kinds` | V2 from-original | Test the V2 starting point at a lower learning rate |

The [V2 pipeline](../research/03_TRAINING_V3/source/dga-training/v2_pipeline.py) selected each candidate's threshold against a 1% validation FPR target, checked a 95% character-recall floor and ranked qualifying candidates by dictionary macro recall. The V2 winner shown here comes from the historical project record. The public subset includes the selection code and the [V3 protocol](../research/03_TRAINING_V3/source/dga-training/experiments/v3-learning-20261013-01/training_protocol_v3.json) with the V2 checkpoint hash. It does not include the full V2 run comparison.

On the **historical V2 validation set** of 27,560 names, both branches passed the character gate and each flagged 137 proxies. Dictionary macro recall was **90.92% for from-original** versus **88.84% for from-v1**. This explains why the team carried from-original forward. These figures are transcribed from the archived V2 selection record. The later V3 policy comparison used a different population and reports dictionary micro recall separately.

## V3 checkpoints

| Run summary | Learning rate | Epochs run | Selected epoch | Best weighted dev loss |
| --- | ---: | ---: | ---: | ---: |
| [C0](../research/04_EVALUATION_RESULTS/training/original_control/training_summary.json) | 0.0001 | 14 | 11 | 0.073766 |
| [C1](../research/04_EVALUATION_RESULTS/training/original_balanced_kinds/training_summary.json) | 0.0001 | 15 | 15 | 0.067190 |
| [C2](../research/04_EVALUATION_RESULTS/training/v2_balanced_kinds/training_summary.json) | 0.00005 | 7 | 4 | 0.071934 |

![Training and development losses at every recorded epoch, with the selected checkpoint highlighted](../assets/charts/training-history.svg)

The [C0](../research/04_EVALUATION_RESULTS/training/original_control/epoch_log.jsonl), [C1](../research/04_EVALUATION_RESULTS/training/original_balanced_kinds/epoch_log.jsonl) and [C2](../research/04_EVALUATION_RESULTS/training/v2_balanced_kinds/epoch_log.jsonl) logs record each epoch. The selected epoch in each run has the lowest common weighted development loss. Its checkpoint digest matches the corresponding run summary. Training loss uses each run's own recipe, so the common development metric is the better basis for comparison.

## Why C1 advanced

![Comparison of V3 development outcomes and policy eligibility for all three candidates](../assets/charts/v3-candidate-comparison.svg)

Only C1 had a threshold meeting every [policy requirement](methodology.md). It flagged 148 of 15,000 proxies, detected 2,360 of 2,400 character names and detected 6,358 of 7,200 dictionary names. The [selection record](../research/04_EVALUATION_RESULTS/policy_validation/selection_summary.json) reports no eligible threshold for C0 or C2. A missing policy entry says nothing about a candidate's recall at an arbitrary threshold.

C0 and C1 share the same initialization and learning rate. C2 differs from C1 in both initialization and learning rate, so the comparison cannot isolate the effect of starting weights. See the [evaluation results](evaluation.md) for the fixed baselines and the separate test of the selected model.
