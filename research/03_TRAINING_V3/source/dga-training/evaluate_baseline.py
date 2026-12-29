"""Evaluate baseline or candidate weights offline, without fitting or contacting domains."""
import argparse
import importlib.metadata
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
import tensorflow as tf

from common import (INFERENCE, MODEL, digest, encode, encoder_contract, read_jsonl,
                    verify_splits, write_json, write_jsonl)


def summarize(records, scores, threshold):
    truth = np.array([row["label"] for row in records], dtype=np.int8)
    predicted = (scores >= threshold).astype(np.int8)
    matrix = confusion_matrix(truth, predicted, labels=[0, 1])
    tn, fp, fn, tp = map(int, matrix.ravel())
    families = {}
    for family in sorted({row["family"] for row in records}):
        mask = np.array([row["family"] == family for row in records])
        positive = truth[mask] == 1
        values = predicted[mask]
        if positive.all():
            detected = int(values.sum())
            families[family] = {"support": int(mask.sum()), "true_positive": detected,
                                "false_negative": int(mask.sum()) - detected,
                                "recall": float(values.mean())}
        elif not positive.any():
            families[family] = {"support": int(mask.sum()), "false_positive": int(values.sum()),
                                "false_positive_rate": float(values.mean())}
        else:
            raise ValueError("A source family contains mixed labels")
    by_kind = {}
    for kind in ("dictionary", "character"):
        mask = np.array([row["kind"] == kind for row in records])
        if mask.any():
            by_kind[kind] = {"support": int(mask.sum()), "recall": float(predicted[mask].mean())}
    rank_bands = {}
    for band in range(1, 6):
        mask = np.array([row.get("rank_band") == band for row in records])
        if mask.any():
            rank_bands[str(band)] = {"support": int(mask.sum()), "false_positive": int(predicted[mask].sum()),
                                     "false_positive_rate": float(predicted[mask].mean())}
    return {
        "rows": len(records), "threshold": threshold,
        "confusion_matrix": {"true_negative": tn, "false_positive": fp, "false_negative": fn, "true_positive": tp},
        "accuracy": float(accuracy_score(truth, predicted)),
        "precision_dga": float(precision_score(truth, predicted, zero_division=0)),
        "recall_dga": float(recall_score(truth, predicted, zero_division=0)),
        "f1_dga": float(f1_score(truth, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, scores)),
        "false_positive_rate_tranco_proxy": fp / (tn + fp),
        "by_family": families, "by_dga_kind": by_kind, "by_tranco_rank_band": rank_bands,
    }, predicted


def evaluate(data_dir, output_dir, batch_size=128, model_path=MODEL):
    model_path = Path(model_path)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        if digest(data_dir / name) != expected:
            raise ValueError(f"Dataset hash mismatch: {name}")
    for path, expected in manifest["source_sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"Raw-source hash mismatch: {path}")
    if digest(MODEL) != manifest["original_model_sha256"] or digest(INFERENCE) != manifest["inference_sha256"]:
        raise ValueError("Production model or encoder changed since data preparation")
    contract = encoder_contract()
    if contract != manifest["encoder"]:
        raise ValueError("Production encoding contract mismatch")
    splits = {name: read_jsonl(data_dir / f"{name}.jsonl") for name in ("train", "validation", "test")}
    verify_splits(splits)
    records = splits["test"]
    with np.load(data_dir / "test.npz", allow_pickle=False) as data:
        x, y = data["x"], data["y"]
    np.testing.assert_array_equal(x, encode(records, contract))
    np.testing.assert_array_equal(y, np.array([row["label"] for row in records], dtype=np.int8))
    evaluated_hash = digest(model_path)
    model = tf.keras.models.load_model(model_path, compile=False)
    if model.input_shape != (None, contract["MAX_DOMAIN_LENGTH"]) or model.output_shape != (None, 1):
        raise ValueError("Unexpected model shape")
    scores = []
    for start in range(0, len(x), batch_size):
        batch = model(x[start:start + batch_size], training=False).numpy()
        scores.extend(batch[:, 0].tolist())
        if start % (batch_size * 8) == 0 or start + batch_size >= len(x):
            print(f"Evaluated {min(start + batch_size, len(x))}/{len(x)} test rows", flush=True)
    scores = np.array(scores)
    if scores.shape != (len(records),) or not np.isfinite(scores).all() or not ((0 <= scores) & (scores <= 1)).all():
        raise ValueError("Invalid model scores")
    metrics, predictions = summarize(records, scores, contract["SCORE_THRESHOLD"])
    metrics.update({
        "created_utc": datetime.now(timezone.utc).isoformat(), "mode": "inference_only_no_fit",
        "data_manifest": str(manifest_path), "data_manifest_sha256": digest(manifest_path),
        "original_model_path": str(MODEL), "original_model_sha256": digest(MODEL),
        "evaluated_model_path": str(model_path.resolve()), "evaluated_model_sha256": evaluated_hash,
        "evaluation_script_sha256": digest(__file__),
        "hardware": {"gpu_devices": [device.name for device in tf.config.list_physical_devices("GPU")]},
        "versions": {"python": platform.python_version(), **{name: importlib.metadata.version(name)
                    for name in ("tensorflow", "keras", "numpy", "scikit-learn", "h5py")}},
        "limitations": manifest["limitations"] + [
            "The production 0.5 threshold is fixed; this test was not used for threshold tuning.",
            "Sigmoid scores have not been calibrated as real-network probabilities.",
        ],
    })
    if digest(MODEL) != manifest["original_model_sha256"]:
        raise RuntimeError("Original weights changed during evaluation")
    if digest(model_path) != evaluated_hash:
        raise RuntimeError("Evaluated weights changed during evaluation")
    output_dir.mkdir(parents=True, exist_ok=False)
    write_jsonl(output_dir / "test_predictions.jsonl", [
        {**record, "model_score": float(score), "predicted_label": int(prediction)}
        for record, score, prediction in zip(records, scores, predictions)])
    metrics["prediction_file_sha256"] = digest(output_dir / "test_predictions.jsonl")
    write_json(output_dir / "metrics.json", metrics)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data" / "pilot-v1")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "evaluation" / "baseline-v1")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--model-path", type=Path, default=MODEL)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.data_dir, args.output_dir, args.batch_size, args.model_path), indent=2), flush=True)
