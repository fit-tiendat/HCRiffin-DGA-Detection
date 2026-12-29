# Inspect the V3 monitoring worker

Start with the [data flow](../docs/architecture.md). The selected source shows how the worker schedules work, checks readiness and isolates the model. The following reading order separates the scheduling decision from the classifier decision.

## 1. Which window can run?

Open [session_rules.py](../research/01_SYSTEM_RUNTIME/dga-training/deployment/compose-native-20261203T085514Z/package/session_rules.py).

| Function | Check in the source |
| --- | --- |
| `new_t0` | Round the process start upward to millisecond precision. |
| `eligible_end` | Subtract the settling period and align to a complete 60-second window relative to the session boundary. |
| `choose_job` | Prefer forward work, bound replay to recent windows in the session and raise an error if active backlog exceeds 600 seconds. |

**Boundary check.** At 89 seconds after session start, the first minute has ended but is still settling. At 90 seconds it becomes eligible under the archived 30-second settling policy. This is an example worked from the rules. The actual scheduler can check later.

## 2. Is the worker ready?

[healthcheck.py](../research/01_SYSTEM_RUNTIME/dga-training/deployment/compose-native-20261203T085514Z/package/healthcheck.py) loads the worker heartbeat and checkpoint. Its `probe` passes those observations and a process-liveness check to `evaluate` in the session rules.

A heartbeat older than 20 seconds fails the freshness check. Even a fresh heartbeat can fail if the scorer is down, the checkpoint belongs to another session or a window has exceeded its deadline. During the commit phase, the checkpoint can temporarily lead the heartbeat by exactly one 60-second window. Check this exception before diagnosing a mismatch.

## 3. What reaches the model?

- [v3_adapter.py](../research/02_MODEL_AND_INFERENCE/v3/v3_adapter.py) verifies the bundle, prepares names and applies the frozen threshold. Trace an unsupported input from `prepare` to its error code.
- [model_process.py](../research/02_MODEL_AND_INFERENCE/v3/model_process.py) handles up to 64 groups per batch. The child sends only supported inputs through the CNN-LSTM, then restores the results to input order.
- [kernel_no_network.py](../research/02_MODEL_AND_INFERENCE/v3/kernel_no_network.py) installs the Linux network restriction inside the inference child. Missing isolation support stops initialization.

## What is outside this selection?

The historical `shadow_core` module supplied the reader, grouping and writer logic along with policy constants, time helpers and error types. The original imports remain in place. That module, runtime state, lab configuration and trained weights are withheld. The [integration record](../docs/system-integration.md) describes the commit protocol and dated observations. The [public source map](../publication/PUBLIC_SOURCE_MAP.csv) identifies the files available for inspection.
