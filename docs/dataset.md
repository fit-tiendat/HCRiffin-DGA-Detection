# V3 dataset design

The four splits contain **332,214 rows**. Training updates the weights. Development selects an epoch within each run. Policy validation selects a candidate and threshold together. The locked holdout measures that frozen decision once.

![V3 split sizes and the three sources of training rows](../assets/charts/dataset-distribution.svg)

| Split | Character DGA | Dictionary DGA | Non-DGA proxy | Total |
| --- | ---: | ---: | ---: | ---: |
| Training | 32,932 | 96,672 | 128,810 | 258,414 |
| Development | 2,400 | 7,200 | 15,000 | 24,600 |
| Policy validation | 2,400 | 7,200 | 15,000 | 24,600 |
| Locked holdout | 2,400 | 7,200 | 15,000 | 24,600 |
| **Total** | **40,132** | **118,272** | **173,810** | **332,214** |

The [aggregate counts](../publication/derived/dataset_counts_public.json) separate training into **48,000 newly generated DGA names**, **48,000 new proxy rows** and **162,414 historical replay rows** from eligible V2 training data. Replay contributes both labels and stays in training. The [additional benchmark](evaluation.md#additional-benchmark) is a separate experiment outside these totals.

## Where the labels came from

- **Character DGA.** Offline implementations of Alureon and CryptoLocker generated names. The labels describe generator output and do not establish observed infection or registration.
- **Dictionary DGA.** The fresh splits use three Gozi and three Suppobox variants. Each evaluation split contains 1,200 names per variant. These six variants represent two families.
- **Non-DGA proxy.** A single Tranco snapshot supplies ranked names. Each evaluation split takes 3,000 names from each of five rank bands. Popularity provides a proxy label and cannot certify safety.

## How the splits were built

1. **Normalize and validate.** The [common encoder helper](../research/03_TRAINING_V3/source/dga-training/common.py) strips surrounding whitespace, lowercases names and removes trailing dots. The V3 builder checks hostname labels, the 39-symbol alphabet and the 82-character limit.
2. **Exclude prior exposure where known.** An [exclusion ledger](source-review/data-preparation.md) records earlier training, evaluation, quarantine and manual checks. Fresh rows must clear historical overlap checks. Training replay also excludes evaluated, quarantined, manually checked and conflicting aliases.
3. **Keep related records together.** The [data protocol](../research/04_EVALUATION_RESULTS/manifests/data_protocol.json) assigns Gozi time buckets and CryptoLocker days to separate date ranges. Suppobox state blocks, Alureon seeds and proxy registrable domains use a seeded hash assignment. Date inputs are offline generator parameters. The 70/10/10/10 hash ranges assign groups before sampling caps and replay, so the final row counts have different proportions.
4. **Deduplicate and verify.** [Split checks](source-review/dataset-construction.md) reject repeated names within a split and cross-split overlap on five keys. A pinned Public Suffix List including private rules helps identify aliases. Deterministic selection uses no prediction scores.

The [historical verification code](../research/03_TRAINING_V3/source/dga-training/verify_v3_data.py) records how to check restricted inputs. Legacy pretraining membership and some replay generation groups remain unknown. The controls reduce known leakage without establishing complete independence. See [limitations](limitations.md) and [data access](access-requests.md).
