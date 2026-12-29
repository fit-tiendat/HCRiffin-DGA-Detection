# From a DNS query to a DGA decision

A single result in Kibana can represent many DNS queries. In the archived V3 system, the worker grouped observations within a time window, scored one name per group and kept the query count for the analyst. **The classifier saw the name alone.** It did not use query frequency, client identity or DNS response codes.

![Suricata records DNS traffic. Logstash indexes events in Elasticsearch. The V3 worker reads queries, scores grouped names and writes results to a separate index for Kibana.](../assets/architecture/system-architecture.svg)

## Follow one query

| Stage | Responsibility | Boundary |
| --- | --- | --- |
| Suricata IDS | Record DNS activity visible to the sensor in EVE JSON using DNS format v2. | The sensor can log requests and responses. Its coverage depends on the observed traffic. |
| Logstash | Read EVE files, parse the event timestamp and route documents by event type and date. | Elasticsearch stores the indexed events. The worker reads from the DNS indices. |
| V3 worker | Open a point-in-time view, select queries by event time and extract the queried name. | Within a window, remove duplicate documents using the source index and document ID. Conflicting copies of one identity fail the check. |
| Grouping | Combine distinct queries by normalized name and input error code. Keep the count and the first and last query times. | The worker passes a representative name from each group to a separate scoring process. |
| CNN-LSTM scorer | Encode supported names, run the frozen model with training disabled and compare scores with the fixed threshold. | The child process has no network access. The parent worker handles Elasticsearch reads and writes. |
| Elasticsearch and Kibana | Store domain results and batch markers in a separate results index. Inspect the domain results in Kibana Discover. | The historical data view used the last query time. A manual lookup followed a separate path and used separate storage. |

## Inside the scorer

The [adapter](../research/02_MODEL_AND_INFERENCE/v3/v3_adapter.py) trims whitespace, lowercases the name and removes trailing dots. It maps characters to integer IDs and pads on the right with zeros to 82 positions. It rejects empty names, missing dots, unsupported characters and inputs over 82 characters. The [encoder excerpt](../publication/derived/encoder_constants_public.py) preserves the character map and input length.

The inherited [network](../research/04_EVALUATION_RESULTS/training/original_balanced_kinds/architecture.json) embeds each character, applies 128 convolution filters across three positions and pools adjacent features. A 64-unit LSTM processes the sequence. The final sigmoid produces one score. The [scoring process](../research/02_MODEL_AND_INFERENCE/v3/model_process.py) checks the expected 103,745 parameters and promotes each float32 score to float64 before the [frozen comparison](../publication/derived/winner_policy_public.json).

| Input or score | Recorded label | Analyst interpretation |
| --- | --- | --- |
| Score ≥ 0.883524000644684 | `dga_suspected` | Investigate the name alongside endpoint and network evidence. |
| Score below that threshold | `not_flagged_as_dga` | The name fell below the decision boundary. Its safety remains unknown. |
| Unsupported input | `unscored` | No numeric score. Review the input error separately. |

A suspected name alone cannot establish host compromise or a successful command-and-control connection. Any DNS policy action requires a separate administrative decision.

## Integration boundaries

The team integrated the inherited HCRiffin architecture and encoder with the SELKS monitoring stack. The [model history](model-evolution.md) explains how fine-tuning changed the weights. The [integration record](system-integration.md) covers the historical Docker Compose sessions, write verification and timing. See the [source guide](../integration/README.md) for inspectable implementation details.

The trained model weights are intentionally excluded from this repository. Inference requires separately authorized model artifacts and compatible dependencies.
