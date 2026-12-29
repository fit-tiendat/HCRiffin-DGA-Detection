# Operating the historical V3 monitoring pipeline

The archived Docker Compose configuration ran the V3 worker alongside Suricata, Logstash, Elasticsearch and Kibana. The worker processed **closed windows of indexed DNS queries**. To interpret an apparently stale result, distinguish when the sensor saw the query, when the worker processed it and when the window committed.

## Read a result in Kibana Discover

| Field | What to check |
| --- | --- |
| `record_type` | Count `domain_result` documents for analysis. A `batch_marker` describes processing progress. |
| `query_count` | Number of distinct query documents in the group after deduplication. |
| `query_first_seen` and `query_last_seen` | Earliest and latest query times in that group. |
| `timestamp` | Copy of the last query time, used by the historical data view. |
| `processed_at` | When the worker prepared the write. This can be later than the query time. |

A refresh can reveal a newly indexed result whose displayed time is already in the past. An analyst checking for new work should compare event time with processing time and check the latest committed window. The archive describes a data view and filter for Discover. It does not provide a tested dashboard import.

## Session boundaries and late data

At startup, the worker recorded a session boundary `T0` before waiting for dependencies. It rounded the start up to the nearest millisecond, keeping exact millisecond values unchanged. Processing began at that boundary. A restart opened a new session, so an unfinished tail from the previous session could remain uncovered.

| Elapsed time from T0 | First window |
| --- | --- |
| 0 to under 60 seconds | Collect events with timestamps in the half-open interval `[T0, T0 + 60 s)`. A query exactly at the end belongs to the next window. |
| 60 to under 90 seconds | Wait 30 seconds for late ingestion. |
| 90 seconds onward | The window is eligible. The scheduler normally pauses 15 seconds between checks. Reading, scoring and writing take additional time. |

The 60-second window sets the grouping interval. It gives no alert delivery guarantee. Forward processing takes priority. When caught up, the worker can revisit up to five minutes of recent windows within the session to incorporate late arrivals. Replay must leave the forward checkpoint unchanged.

## How a window commits

1. Reconcile the sum of group query counts with the number of distinct input events. Check that scored and unscored groups account for every result.
2. Write an in-progress batch marker and the domain results. Check each bulk acknowledgement against its expected document identity.
3. Compare the stored result count for the session and window with the expected total. Repeat the count for the current revision.
4. Commit the batch marker and read it back. Only then can the forward checkpoint advance.

A result can therefore appear before all writes for its window have been verified. The marker and checkpoint distinguish a completed batch from a partially observed one.

## What the historical checks established

The following rows summarize separate archived lab observations. The operational records contain private details and are withheld. These counts describe processing behavior. The [model evaluation](evaluation.md) uses separate, labeled populations.

| Date in 2026 | Observation | Scope |
| --- | --- | --- |
| 15 October | A bounded test processed 21 queries into 8 domain results across 3 windows. | The test exited successfully, although Docker reported an unhealthy container at the end. |
| 12 November | Following the V3 primary cutover, the acceptance check counted 76 domain results and 28 markers across 28 forward windows. | One acceptance period. |
| 13 November | A worker stop and start recorded 39 queries, 10 results, 4 forward windows and 2 replay windows. No output preceded the new session boundary. | The test restarted the worker only. It did not include a machine reboot. |
| 3 December | Compose acceptance recorded one writer and a window with 12 inputs and 2 domain results. | One observed window. |
| 6 December | Startup screenshots showed service status recovering. A separate worker snapshot reported readiness and zero backlog. | The screenshots alone could not establish fresh DNS processing. |

These observations leave present availability, sustained throughput, automatic response and field accuracy unverified. See the [architecture](architecture.md) for the query path, the [source guide](../integration/README.md) for readiness rules and the [reproducibility notes](reproducibility.md) for missing deployment inputs.

## Two views from the lab

### Kibana Discover · 6 December 2026

![Discover shows a histogram with 34 hits during a 30-minute selection and the score, label and domain column headers](../assets/screenshots/kibana-discover.png)

The histogram counts matching documents. These can include batch markers. The 34 hits do not establish an alert count or the number of distinct malicious domains. The crop omits result rows and environment details.

### Manual model selection · 4 December 2026

![Manual test selector showing the original_balanced_kinds candidate and the 82-position input limit](../assets/screenshots/manual-model-control.png)

The Vietnamese note explains the 82-position input limit and says the interface does not automatically convert Unicode to IDNA or contact the entered domain. This crop documents the selector only. The original capture recorded an interprocess communication error, so it provides no evidence of a successful prediction.
