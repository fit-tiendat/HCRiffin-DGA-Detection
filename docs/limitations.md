# Limits of the evidence

## Generalization

| Question | What remains uncertain |
| --- | --- |
| Had the Legacy model seen any evaluated name? | Its pretraining history is incomplete. [Historical exclusion checks](dataset.md) cover known records. Some replay rows lack generation-group metadata. |
| Does the model detect new families or new words? | The experiments reuse wordlists and the benchmark uses known families. Fresh dictionary cohorts cover Gozi and Suppobox in the main experiment and only Gozi in the benchmark. Matsnu and Rovnix appear only in training replay. |
| Do future generator dates establish temporal validation? | Gozi date inputs are offline parameters. They say nothing about future observed traffic. |
| Are the two evaluations fully disjoint? | The [benchmark extract](../publication/derived/benchmark_metrics_public.json) records checks against inspected training, development, policy and historical sources. A complete holdout fingerprint ledger was unavailable, so full intersection remains unverified. |
| Is the proxy FPR transferable to a SOC? | The cohorts draw ranked names from a shared Tranco snapshot. Name popularity, class balance and query frequency differ from live DNS traffic. A ranked name can still be unsafe. |

## Reading the metrics

- **Selection effects.** The team chose V3's decision rule on policy validation. Only the winner reached the locked holdout. Direct baseline comparisons belong on the [common policy split](evaluation.md#policy-validation).
- **Dependence and uncertainty.** Related examples can share generators, source words, seeds and ranking characteristics. Nominal Wilson intervals do not correct for clustering or threshold selection. A single training seed cannot establish run-to-run stability.
- **Failure modes.** Pooled recall hides weaker variants. The Gozi RFC4343 results appear separately in both [evaluation tables and commentary](evaluation.md). The model score has no demonstrated probability calibration. Falling below the threshold does not certify safety.

## Operational scope

The [integration records](system-integration.md) describe historical lab observations. They do not establish current service health, guaranteed alert latency, effectiveness against command-and-control activity or field accuracy. A DNS name score alone cannot establish that a host is compromised.

## What a reviewer can verify

The public package supports source inspection, comparison of saved aggregates and file integrity checks. The selected encoder constants and redacted source excerpts cannot substitute for the pinned files. Private model weights, datasets, the historical environment and additional runtime dependencies remain necessary for execution. The original locked evaluation is closed. See [reproducibility](reproducibility.md) and [controlled access](access-requests.md).
