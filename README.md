# HCRiffin - DNS-Based DGA Detection with CNN-LSTM

HCRiffin scores DNS queries for signs of algorithmically generated names. The team fine-tuned an inherited CNN-LSTM and integrated it with Suricata and the Elastic Stack. On a locked holdout, the model caught **88.03% of dictionary-based DGA names** and flagged **0.87% of non-DGA proxies**.

![Python, TensorFlow, Suricata and Elasticsearch](assets/technology.svg)

[Architecture](docs/architecture.md) · [Training](docs/methodology.md) · [Results](docs/evaluation.md) · [Evidence](docs/research-evidence.md) · [SSRC 2026 abstract](https://ssrc.fit.iuh.edu.vn/conf/article/view/496)

**Availability** — Research source and aggregate results are available for review. The trained model weights are intentionally excluded from this repository. [Access policy](docs/access-requests.md)

## How a query reaches the analyst

A domain generation algorithm (DGA) can give malware a changing set of names to query. Random-looking character sequences are one clue. Dictionary-based generators combine familiar words, which makes them harder to distinguish from ordinary names.

Suricata records DNS events. Logstash indexes them in Elasticsearch. A worker groups queries in time windows, scores supported names and writes results to a separate index for Kibana. The model uses the name alone. Analysts can review the surrounding query counts and timestamps.

![The historical pipeline from DNS capture through the frozen CNN-LSTM decision to Kibana Discover](assets/architecture/system-architecture.svg)

[Full-size diagram](assets/architecture/system-architecture.svg) · [Inspect the scheduling code](integration/README.md) · [See historical lab screenshots](docs/system-integration.md)

## What changed in the detector

The team normalized and deduplicated names, excluded known historical overlaps and compared three fine-tuning runs. Group-balanced training assigned explicit shares of the loss to character, dictionary and proxy names. Development loss selected one checkpoint per run. A separate policy split selected the model and cutoff together.

![On the same policy split, dictionary micro recall was 12.29% for Legacy, 86.25% for V2 and 88.31% for V3. Proxy FPR was 1.73%, 1.35% and 0.99%, respectively.](assets/charts/model-comparison.svg)

[Full-size comparison](assets/charts/model-comparison.svg) · [Weight lineage](docs/model-evolution.md)

The V3 winner started directly from **Legacy**. Among 7,200 dictionary names on policy validation, it corrected 380 V2 misses and missed 232 names V2 caught. That net gain of 148 masks a decline on the Gozi RFC4343 variant. [Review paired outcomes and limitations](docs/evaluation.md).

## How the frozen model performed

| Metric | [Holdout](assets/charts/locked-holdout-confusion-matrix.svg) | [Benchmark](assets/charts/additional-benchmark.svg) |
| --- | ---: | ---: |
| Names | 24,600 | 20,000 |
| Character recall | 98.29% | 98.40% |
| Dictionary recall | 88.03% | 85.66% |
| Proxy FPR | 0.87% | 0.94% |

The benchmark used known families and reused wordlists. All its dictionary examples came from Gozi. Recall on RFC4343 was **74.37%** within that benchmark. The proxy false positive rate (FPR) describes the sampled names. Field performance remains unverified.

## Getting started

1. Follow a query through the [system architecture](docs/architecture.md).
2. Inspect the [dataset](docs/dataset.md), [weight lineage](docs/model-evolution.md) and [training pipeline](docs/methodology.md).
3. Trace the [research claims](docs/research-evidence.md) to saved results and review the [limitations](docs/limitations.md).
4. Verify the package from its root with Python 3.11 or later. The verifier uses only the standard library.
5. Check [reproducibility](docs/reproducibility.md) and [access conditions](docs/access-requests.md) before planning an experiment.

```console
python -I -B -S VERIFY_PUBLIC_PACKAGE.py
```

[SHA-256 verification scope](publication/PUBLICATION_INTEGRITY_REPORT.md) · [Source map](publication/PUBLIC_SOURCE_MAP.csv) · [Contributions and citation](docs/contributions.md) · [Third-party notices](THIRD_PARTY_NOTICES.txt)

## Author and Contact

**Nguyễn Tiến Đạt**  
Lead Researcher & System Developer · Repository maintainer

[GitHub profile](https://github.com/fit-tiendat) · [nguyentiendat.worker@gmail.com](mailto:nguyentiendat.worker@gmail.com)

Đạt built the monitoring lab, integrated the detector, prepared the datasets, ran the V1–V3 experiments, and developed the dashboards. See [individual contributions and academic authorship](docs/contributions.md).

## Model Weights and Data Availability

The trained model weights, research datasets, locked holdout datasets, and private experimental artifacts are intentionally excluded from this repository. Inference requires separately authorized model artifacts and compatible dependencies.

Researchers, academic institutions, and prospective employers may [request access](docs/access-requests.md) for research, evaluation, or collaboration. Each request is reviewed individually and remains subject to applicable licensing, confidentiality, and data-sharing conditions.

## Licensing and Permissions

The [HCRiffin Research Source-Available License v1.0](LICENSE.md) permits technical review, academic reference, and recruitment evaluation of covered contributions. You may clone the repository and run the verifier for those purposes.

[Third-party notices](THIRD_PARTY_NOTICES.txt) retain their original review-stage wording. The project license applies only to authorized contributions. Upstream components keep their own terms.

For additional permissions, commercial use, model access, or research collaboration, please [contact the author](docs/access-requests.md).
