"""Choose an alert threshold on validation, freeze it, then audit existing test scores.

Offline only: no fitting, deployment, network calls or overwriting old evidence.
"""
import argparse
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np

from common import INFERENCE, MODEL, WORKSPACE, digest, encode, encoder_contract, read_jsonl, write_json, write_jsonl
from compare_candidate import checked_predictions
from evaluate_baseline import summarize, tf
from train_candidate import load_learning_inputs


def select_threshold(labels, scores, target_fpr=0.01, minimum=0.5):
    """Lowest float64 threshold in [minimum, 1] meeting an empirical FP budget.

    Classification is score >= threshold. Crossing a tied negative score must
    exclude ALL its ties, so use the next representable float64 above it.
    Monotonicity makes the lowest feasible threshold retain maximum positives.
    """
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if (labels.ndim != 1 or scores.shape != labels.shape or not len(labels)
            or not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all()
            or not ((scores >= 0) & (scores <= 1)).all()):
        raise ValueError("Invalid labels or scores")
    if not math.isfinite(target_fpr) or not 0 <= target_fpr <= 1:
        raise ValueError("Target FPR must be in [0, 1]")
    if not math.isfinite(minimum) or not 0 <= minimum <= 1:
        raise ValueError("Minimum threshold must be in [0, 1]")
    negatives = np.sort(scores[labels == 0])
    positives = np.sort(scores[labels == 1])
    if not len(negatives) or not len(positives):
        raise ValueError("Both classes are required")
    budget = math.floor(target_fpr * len(negatives))
    candidates = np.unique(np.concatenate(([minimum], np.nextafter(negatives[negatives >= minimum], np.inf))))
    candidates = candidates[candidates <= 1]
    sweep = []
    for threshold in candidates:
        fp = len(negatives) - int(np.searchsorted(negatives, threshold, side="left"))
        tp = len(positives) - int(np.searchsorted(positives, threshold, side="left"))
        sweep.append({"threshold": float(threshold), "false_positive": fp,
                      "false_positive_rate": fp / len(negatives), "true_positive": tp,
                      "recall_dga": tp / len(positives), "meets_budget": fp <= budget})
    feasible = [row for row in sweep if row["meets_budget"]]
    if not feasible:
        raise ValueError("No threshold <= 1 satisfies the validation FP budget")
    return {**feasible[0], "target_fpr": target_fpr, "max_false_positives": budget,
            "negative_support": len(negatives), "positive_support": len(positives)}, sweep


def check_frozen_inputs(data_dir, run_dir):
    manifest, contract, arrays = load_learning_inputs(data_dir)
    training = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if training["deployed"] or training["test_used_in_training"]:
        raise ValueError("Unexpected deployment or test-use flag")
    for name, expected in training["artifact_sha256"].items():
        if digest(run_dir / name) != expected:
            raise ValueError(f"Changed training artifact: {name}")
    for name, expected in config["script_sha256"].items():
        if digest(Path(__file__).parent / name) != expected:
            raise ValueError(f"Changed training script: {name}")
    if config["data_manifest_sha256"] != digest(data_dir / "manifest.json"):
        raise ValueError("Candidate was trained on a different dataset")
    for name, expected in config["learning_input_sha256"].items():
        if digest(data_dir / name) != expected:
            raise ValueError(f"Changed learning input: {name}")
    return manifest, contract, arrays, training


def study(data_dir, run_dir, candidate_evaluation, output_dir, target_fpr=0.01):
    output_dir = output_dir.resolve()
    if not output_dir.is_relative_to(WORKSPACE.resolve()) or output_dir.is_relative_to(MODEL.parent.resolve()):
        raise ValueError("Output must be inside workspace and outside production directory")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    if not math.isfinite(target_fpr) or not 0 <= target_fpr <= 1:
        raise ValueError("Invalid target FPR")
    manifest, contract, arrays, training = check_frozen_inputs(data_dir, run_dir)
    model_path = run_dir / "candidate_model.h5"
    model_hash = digest(model_path)
    if model_hash != training["candidate_model_sha256"]:
        raise ValueError("Selected candidate hash mismatch")
    records = read_jsonl(data_dir / "validation.jsonl")
    x, y = arrays["validation"]
    model = tf.keras.models.load_model(model_path, compile=False)
    if model.input_shape != (None, contract["MAX_DOMAIN_LENGTH"]) or model.output_shape != (None, 1):
        raise ValueError("Unexpected model shape")
    scores = np.concatenate([model(x[start:start + 128], training=False).numpy()[:, 0]
                             for start in range(0, len(x), 128)]).astype(np.float64)
    chosen, sweep = select_threshold(y, scores, target_fpr, contract["SCORE_THRESHOLD"])
    initial, _ = summarize(records, scores, contract["SCORE_THRESHOLD"])
    selected, predicted = summarize(records, scores, chosen["threshold"])
    if selected["confusion_matrix"]["false_positive"] != chosen["false_positive"]:
        raise ValueError("Selection recount mismatch")
    output_dir.mkdir(parents=True, exist_ok=False)
    write_jsonl(output_dir / "validation_predictions.jsonl", [
        {**row, "model_score": float(score), "predicted_label": int(prediction)}
        for row, score, prediction in zip(records, scores, predicted)])
    write_jsonl(output_dir / "validation_sweep.jsonl", sweep)
    selection = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(), "mode": "threshold_selection_no_fit",
        "selection_split": "validation", "selection_rule": "lowest_float64_threshold_at_least_0.5_with_FP_at_most_floor_target_times_negative_count",
        "comparison_operator": "score >= threshold", "chosen": chosen,
        "validation_at_original_threshold": initial, "validation_at_selected_threshold": selected,
        "evaluated_model_sha256": model_hash, "data_manifest_sha256": digest(data_dir / "manifest.json"),
        "validation_input_sha256": {name: digest(data_dir / name) for name in ("validation.jsonl", "validation.npz")},
        "validation_prediction_sha256": digest(output_dir / "validation_predictions.jsonl"),
        "sweep_sha256": digest(output_dir / "validation_sweep.jsonl"),
        "script_sha256": digest(__file__), "summary_code_sha256": digest(Path(__file__).parent / "evaluate_baseline.py"),
        "versions": {"tensorflow": tf.__version__, "numpy": np.__version__},
        "test_opened_by_this_study_before_selection_freeze": False, "deployed": False,
        "limitations": manifest["limitations"] + [
            "The current test set was already viewed in earlier baseline/candidate evaluation; this is exploratory, not a fresh final holdout.",
            "The validation set also selected the training checkpoint; its threshold performance is not independent final evidence.",
            "The 1% default is a provisional empirical validation target, not a guarantee of real-network FPR.",
            "Threshold selection does not calibrate sigmoid scores as probabilities."]}
    # Freeze the threshold on disk BEFORE reading test records or old test scores.
    write_json(output_dir / "selection.json", selection)
    print(f"Validation selection frozen: threshold={chosen['threshold']!r}; FP={chosen['false_positive']}/{chosen['negative_support']}", flush=True)
    frozen_hash = digest(output_dir / "selection.json")
    for name in ("test.jsonl", "test.npz"):
        if digest(data_dir / name) != manifest["files"][name]:
            raise ValueError(f"Changed test input: {name}")
    test_records = read_jsonl(data_dir / "test.jsonl")
    previous = checked_predictions(candidate_evaluation, test_records)
    if previous["evaluated_model_sha256"] != model_hash or previous["data_manifest_sha256"] != selection["data_manifest_sha256"]:
        raise ValueError("Saved test scores belong to a different model or dataset")
    prior_predictions = read_jsonl(candidate_evaluation / "test_predictions.jsonl")
    test_scores = np.array([row["model_score"] for row in prior_predictions], dtype=np.float64)
    metrics, test_predictions = summarize(test_records, test_scores, chosen["threshold"])
    write_jsonl(output_dir / "test_predictions.jsonl", [
        {**row, "model_score": float(score), "predicted_label": int(prediction)}
        for row, score, prediction in zip(test_records, test_scores, test_predictions)])
    metrics.update({"created_utc": datetime.now(timezone.utc).isoformat(), "mode": "existing_test_score_audit_no_fit",
                    "selection_sha256": frozen_hash, "evaluated_model_sha256": model_hash,
                    "data_manifest_sha256": selection["data_manifest_sha256"],
                    "original_threshold_test_metrics_sha256": digest(candidate_evaluation / "metrics.json"),
                    "reused_test_predictions_sha256": digest(candidate_evaluation / "test_predictions.jsonl"),
                    "prediction_file_sha256": digest(output_dir / "test_predictions.jsonl"),
                    "limitations": selection["limitations"], "deployed": False})
    write_json(output_dir / "metrics.json", metrics)
    checked_predictions(output_dir, test_records)
    if (digest(model_path) != model_hash or digest(MODEL) != manifest["original_model_sha256"]
            or digest(INFERENCE) != manifest["inference_sha256"] or digest(output_dir / "selection.json") != frozen_hash):
        raise RuntimeError("Protected model, inference or frozen threshold changed")
    write_json(output_dir / "verification.json", {
        "verified": True, "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection_sha256": frozen_hash, "metrics_sha256": digest(output_dir / "metrics.json"),
        "original_model_unchanged": True, "candidate_model_unchanged": True,
        "production_inference_unchanged": True, "test_prediction_recount_verified": True,
        "test_used_for_threshold_selection": False, "test_was_already_viewed_before_this_study": True,
        "deployed": False, "fit_performed": False})
    return {"selection": chosen, "test": metrics}


if __name__ == "__main__":
    root = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root / "data" / "pilot-v1")
    parser.add_argument("--run-dir", type=Path, default=root / "runs" / "cpu-pilot-v1")
    parser.add_argument("--candidate-evaluation", type=Path, default=root / "evaluation" / "candidate-cpu-v1")
    parser.add_argument("--output-dir", type=Path, default=root / "evaluation" / "threshold-study-v1")
    parser.add_argument("--target-fpr", type=float, default=0.01)
    args = parser.parse_args()
    print(json.dumps(study(args.data_dir, args.run_dir, args.candidate_evaluation, args.output_dir, args.target_fpr), indent=2), flush=True)
