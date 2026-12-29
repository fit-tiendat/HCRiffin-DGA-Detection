"""Verify saved candidate evidence and compare fixed-threshold results; never deploy."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from common import INFERENCE, MODEL, digest, read_jsonl, write_json


def checked_predictions(evaluation_dir, test_records):
    metrics = json.loads((evaluation_dir / "metrics.json").read_text(encoding="utf-8"))
    path = evaluation_dir / "test_predictions.jsonl"
    if digest(path) != metrics["prediction_file_sha256"]:
        raise ValueError("Prediction-file integrity mismatch")
    predictions = read_jsonl(path)
    if len(predictions) != len(test_records) or len(predictions) != metrics["rows"]:
        raise ValueError("Test sample count mismatch")
    counts, families, kinds = Counter(), Counter(), Counter()
    for original, result in zip(test_records, predictions):
        if not all(result[key] == value for key, value in original.items()):
            raise ValueError("Evaluation does not match the frozen test order/labels")
        score, prediction = result["model_score"], result["predicted_label"]
        if not math.isfinite(score) or not 0 <= score <= 1 or prediction != int(score >= metrics["threshold"]):
            raise ValueError("Invalid score or threshold classification")
        counts[(result["label"], prediction)] += 1
        families[(result["family"], prediction)] += 1
        kinds[(result["kind"], prediction)] += 1
    for name, pair in {"true_negative": (0, 0), "false_positive": (0, 1),
                       "false_negative": (1, 0), "true_positive": (1, 1)}.items():
        if counts[pair] != metrics["confusion_matrix"][name]:
            raise ValueError(f"Recount mismatch: {name}")
    for family, values in metrics["by_family"].items():
        support = families[(family, 0)] + families[(family, 1)]
        key = "false_positive" if family == "tranco" else "true_positive"
        rate = "false_positive_rate" if family == "tranco" else "recall"
        if support != values["support"] or families[(family, 1)] != values[key] or not math.isclose(
                families[(family, 1)] / support, values[rate], abs_tol=1e-12):
            raise ValueError(f"Family recount mismatch: {family}")
    for kind, values in metrics["by_dga_kind"].items():
        support = kinds[(kind, 0)] + kinds[(kind, 1)]
        if support != values["support"] or not math.isclose(kinds[(kind, 1)] / support, values["recall"], abs_tol=1e-12):
            raise ValueError(f"Kind recount mismatch: {kind}")
    tn, fp = counts[(0, 0)], counts[(0, 1)]
    if not math.isclose(fp / (tn + fp), metrics["false_positive_rate_tranco_proxy"], abs_tol=1e-12):
        raise ValueError("False-positive-rate recount mismatch")
    tp, fn = counts[(1, 1)], counts[(1, 0)]
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    overall = {"accuracy": (tp + tn) / len(predictions), "precision_dga": precision,
               "recall_dga": recall, "f1_dga": 2 * precision * recall / (precision + recall) if precision + recall else 0}
    for name, value in overall.items():
        if not math.isclose(value, metrics[name], abs_tol=1e-12):
            raise ValueError(f"Overall metric recount mismatch: {name}")
    return metrics


def compare(data_dir, run_dir, baseline_dir, candidate_dir):
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    training = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        if digest(data_dir / name) != expected:
            raise ValueError(f"Changed dataset artifact: {name}")
    for path, expected in manifest["source_sha256"].items():
        if digest(path) != expected:
            raise ValueError("Changed downloaded source")
    for name, expected in training["artifact_sha256"].items():
        if digest(run_dir / name) != expected:
            raise ValueError(f"Changed training artifact: {name}")
    for name, expected in config["script_sha256"].items():
        if digest(Path(__file__).parent / name) != expected:
            raise ValueError(f"Training code changed after run: {name}")
    if training["test_used_in_training"] or training["deployed"]:
        raise ValueError("Unexpected test-use or deployment flag")
    if digest(MODEL) != manifest["original_model_sha256"] or digest(INFERENCE) != manifest["inference_sha256"]:
        raise ValueError("Production weights or inference script changed")
    if config["data_manifest_sha256"] != digest(manifest_path):
        raise ValueError("Trainer used a different dataset manifest")
    for name, expected in config["learning_input_sha256"].items():
        if digest(data_dir / name) != expected:
            raise ValueError("Learning inputs changed")
    epoch_rows = read_jsonl(run_dir / "epoch_log.jsonl")
    best = min(epoch_rows, key=lambda row: row["val_loss"])
    if (len(epoch_rows) != training["epochs_completed"] or best["epoch"] != training["best_epoch"]
            or best["val_loss"] != training["best_validation_loss"]):
        raise ValueError("Validation-only checkpoint selection mismatch")
    test_records = read_jsonl(data_dir / "test.jsonl")
    old = checked_predictions(baseline_dir, test_records)
    new = checked_predictions(candidate_dir, test_records)
    for metrics in (old, new):
        if metrics["data_manifest_sha256"] != digest(manifest_path) or metrics["threshold"] != config["threshold"]:
            raise ValueError("Comparison uses different data or thresholds")
    candidate_path = run_dir / "candidate_model.h5"
    candidate_hash = digest(candidate_path)
    if candidate_hash != training["candidate_model_sha256"] or candidate_hash != new["evaluated_model_sha256"]:
        raise ValueError("Evaluator did not score the selected candidate")
    if old["original_model_sha256"] != manifest["original_model_sha256"]:
        raise ValueError("Baseline weights mismatch")
    # Verify selected inference weights are identical to validation-best checkpoint.
    import tensorflow as tf
    candidate = tf.keras.models.load_model(candidate_path, compile=False)
    checkpoint = tf.keras.models.load_model(run_dir / "best_checkpoint.h5", compile=False)
    for selected, saved in zip(candidate.get_weights(), checkpoint.get_weights()):
        np.testing.assert_array_equal(selected, saved)
    result = {
        "verified": True, "deployed": False, "threshold": config["threshold"], "test_rows": len(test_records),
        "fit_seconds": training["fit_seconds"], "epochs_completed": training["epochs_completed"],
        "best_epoch_by_validation_loss": training["best_epoch"], "stopped_early": training["stopped_early"],
        "training_summary_sha256": digest(run_dir / "training_summary.json"),
        "baseline_metrics_sha256": digest(baseline_dir / "metrics.json"),
        "candidate_metrics_sha256": digest(candidate_dir / "metrics.json"),
        "candidate_model_sha256": candidate_hash, "original_model_unchanged": True,
        "production_inference_unchanged": True, "source_and_dataset_hashes_unchanged": True,
        "test_used_in_training": training["test_used_in_training"], "by_family": {}, "by_dga_kind": {},
        "overall": {key: {"baseline": old[key], "candidate": new[key], "delta": new[key] - old[key]}
                    for key in ("accuracy", "precision_dga", "recall_dga", "f1_dga", "roc_auc", "false_positive_rate_tranco_proxy")},
        "limitations": new["limitations"] + [
            "One candidate configuration; no test-based threshold search or extra training run was performed.",
            "Improved dictionary recall does not imply detecting all dictionary families or malicious websites.",
            "There is no pre-agreed production acceptance gate; these results require review before deployment."],
    }
    for family, values in old["by_family"].items():
        key = "false_positive_rate" if family == "tranco" else "recall"
        result["by_family"][family] = {"support": values["support"], "metric": key,
                                      "baseline": values[key], "candidate": new["by_family"][family][key],
                                      "delta": new["by_family"][family][key] - values[key]}
    for kind, values in old["by_dga_kind"].items():
        result["by_dga_kind"][kind] = {"support": values["support"], "baseline_recall": values["recall"],
                                     "candidate_recall": new["by_dga_kind"][kind]["recall"]}
    write_json(candidate_dir / "comparison.json", result)
    return result


if __name__ == "__main__":
    root = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root / "data" / "pilot-v1")
    parser.add_argument("--run-dir", type=Path, default=root / "runs" / "cpu-pilot-v1")
    parser.add_argument("--baseline-dir", type=Path, default=root / "evaluation" / "baseline-v1")
    parser.add_argument("--candidate-dir", type=Path, default=root / "evaluation" / "candidate-cpu-v1")
    args = parser.parse_args()
    print(json.dumps(compare(args.data_dir, args.run_dir, args.baseline_dir, args.candidate_dir), indent=2), flush=True)
