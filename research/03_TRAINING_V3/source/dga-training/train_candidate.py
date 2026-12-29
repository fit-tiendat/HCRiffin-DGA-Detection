"""Fine-tune a separate CPU candidate using train/validation only; never deploy it."""
import argparse
import importlib.metadata
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import numpy as np
import tensorflow as tf

from common import (INFERENCE, MODEL, WORKSPACE, digest, encode, encoder_contract,
                    read_jsonl, verify_splits, write_json, write_jsonl)


def validate_hyperparameters(epochs, batch_size, learning_rate, patience):
    if epochs < 1 or batch_size < 1 or patience < 0:
        raise ValueError("Invalid epoch count, batch size, or patience")
    if not math.isfinite(learning_rate) or not 0 < learning_rate <= 1:
        raise ValueError("Learning rate must be finite and between 0 and 1")


def validate_output_dir(output_dir):
    output_dir = Path(output_dir).resolve()
    if not output_dir.is_relative_to(WORKSPACE.resolve()):
        raise ValueError("Keep training artifacts inside this workspace")
    if output_dir.is_relative_to(MODEL.parent.resolve()):
        raise ValueError("Refusing to create candidates in the production model directory")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite run directory: {output_dir}")
    return output_dir


def load_learning_inputs(data_dir):
    """Read no test examples or labels. Verify train/validation arrays and raw sources."""
    data_dir = Path(data_dir)
    manifest_path = data_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    contract = encoder_contract()
    if contract != manifest["encoder"]:
        raise ValueError("Production encoder mismatch")
    if digest(MODEL) != manifest["original_model_sha256"] or digest(INFERENCE) != manifest["inference_sha256"]:
        raise ValueError("Production model or encoder changed since preparation")
    for path, expected in manifest["source_sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"Raw source changed: {path}")
    records, arrays = {}, {}
    for name in ("train", "validation"):
        for suffix in ("jsonl", "npz"):
            path = data_dir / f"{name}.{suffix}"
            if digest(path) != manifest["files"][path.name]:
                raise ValueError(f"Learning input hash mismatch: {path.name}")
        records[name] = read_jsonl(data_dir / f"{name}.jsonl")
        with np.load(data_dir / f"{name}.npz", allow_pickle=False) as archive:
            x, y = archive["x"], archive["y"]
        np.testing.assert_array_equal(x, encode(records[name], contract))
        np.testing.assert_array_equal(y, [record["label"] for record in records[name]])
        if len(x) < 1 or set(y.tolist()) != {0, 1}:
            raise ValueError(f"Both classes must be present in {name}")
        arrays[name] = (x, y)
    verify_splits(records)
    return manifest, contract, arrays


class EpochAudit(tf.keras.callbacks.Callback):
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.rows = []

    def on_epoch_begin(self, epoch, logs=None):
        self.started = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        row = {"epoch": epoch + 1, "seconds": time.perf_counter() - self.started,
               **{key: float(value) for key, value in (logs or {}).items()}}
        if not all(math.isfinite(value) for value in row.values()):
            raise RuntimeError("Non-finite training metric; preserving run for diagnosis")
        self.rows.append(row)
        # This append-only file belongs exclusively to this new run directory.
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)


def train(data_dir, output_dir, epochs=15, batch_size=64, learning_rate=1e-4, patience=3, seed=20261011):
    validate_hyperparameters(epochs, batch_size, learning_rate, patience)
    output_dir = validate_output_dir(output_dir)
    tf.config.set_visible_devices([], "GPU")
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()
    manifest, contract, arrays = load_learning_inputs(data_dir)
    model = tf.keras.models.load_model(MODEL, compile=False)
    if model.input_shape != (None, contract["MAX_DOMAIN_LENGTH"]) or model.output_shape != (None, 1):
        raise ValueError("Unexpected original model shape")
    original_weights = [weight.copy() for weight in model.get_weights()]
    model.trainable = True
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=False),
        metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.5),
                 tf.keras.metrics.Precision(name="precision", thresholds=0.5),
                 tf.keras.metrics.Recall(name="recall", thresholds=0.5),
                 tf.keras.metrics.AUC(name="auc")],
    )
    config = {
        "started_utc": datetime.now(timezone.utc).isoformat(), "method": "full_model_fine_tuning",
        "command_argv": sys.argv, "seed": seed, "epochs_max": epochs, "batch_size": batch_size,
        "optimizer": "Adam", "learning_rate": learning_rate, "loss": "binary_crossentropy",
        "from_logits": False, "checkpoint_monitor": "val_loss", "early_stopping_patience": patience,
        "threshold": contract["SCORE_THRESHOLD"], "device": "CPU", "deterministic_ops_requested": True,
        "train_rows": len(arrays["train"][0]), "validation_rows": len(arrays["validation"][0]),
        "trainable_parameters": int(sum(np.prod(weight.shape) for weight in model.trainable_weights)),
        "data_manifest": str((Path(data_dir) / "manifest.json").resolve()),
        "data_manifest_sha256": digest(Path(data_dir) / "manifest.json"),
        "original_model_path": str(MODEL), "original_model_sha256": manifest["original_model_sha256"],
        "inference_sha256": manifest["inference_sha256"], "encoder": contract,
        "source_sha256": manifest["source_sha256"], "learning_input_sha256": {
            name: sha for name, sha in manifest["files"].items() if name.startswith(("train.", "validation."))},
        "script_sha256": {Path(__file__).name: digest(__file__), "common.py": digest(Path(__file__).with_name("common.py"))},
        "versions": {"python": platform.python_version(), **{name: importlib.metadata.version(name)
                     for name in ("tensorflow", "keras", "numpy", "h5py", "scikit-learn")}},
        "limitations": manifest["limitations"] + ["Test examples/labels are not read by the trainer.",
                         "This run is a candidate experiment only, not a deployment or safety certification."],
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "config.json", config)
    model_json = output_dir / "architecture.json"
    with model_json.open("x", encoding="utf-8") as stream:
        stream.write(model.to_json())
    audit = EpochAudit(output_dir / "epoch_log.jsonl")
    checkpoint = output_dir / "best_checkpoint.h5"
    started = time.perf_counter()
    print(f"Training CPU candidate: {config['train_rows']} train / {config['validation_rows']} validation; test not used", flush=True)
    history = model.fit(
        *arrays["train"], validation_data=arrays["validation"],
        batch_size=batch_size, epochs=epochs, shuffle=True, verbose=2,
        callbacks=[
            tf.keras.callbacks.TerminateOnNaN(),
            tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss", mode="min", save_best_only=True),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=patience, restore_best_weights=True),
            tf.keras.callbacks.CSVLogger(str(output_dir / "history.csv")), audit,
        ],
    )
    fit_seconds = time.perf_counter() - started
    if not audit.rows or not all(np.isfinite(weight).all() for weight in model.get_weights()):
        raise RuntimeError("Training produced invalid weights or empty history")
    # Explicitly reload the checkpoint chosen solely by validation loss.
    selected = tf.keras.models.load_model(checkpoint, compile=False)
    candidate_path = output_dir / "candidate_model.h5"
    selected.save(candidate_path, include_optimizer=False)
    reloaded = tf.keras.models.load_model(candidate_path, compile=False)
    sample = arrays["validation"][0][:128]
    np.testing.assert_allclose(selected(sample, training=False).numpy(), reloaded(sample, training=False).numpy(), atol=1e-7)
    max_weight_change = max(float(np.max(np.abs(old - new))) for old, new in zip(original_weights, reloaded.get_weights()))
    if max_weight_change == 0:
        raise RuntimeError("Candidate weights did not change")
    best = min(audit.rows, key=lambda row: row["val_loss"])
    summary = {
        "completed_utc": datetime.now(timezone.utc).isoformat(), "fit_seconds": fit_seconds,
        "epochs_completed": len(audit.rows), "best_epoch": best["epoch"], "best_validation_loss": best["val_loss"],
        "stopped_early": len(audit.rows) < epochs, "candidate_model_path": str(candidate_path),
        "candidate_model_sha256": digest(candidate_path), "max_absolute_weight_change": max_weight_change,
        "reload_prediction_equivalence_verified": True, "original_model_unchanged": digest(MODEL) == config["original_model_sha256"],
        "production_inference_unchanged": digest(INFERENCE) == config["inference_sha256"],
        "raw_sources_unchanged": all(digest(path) == expected for path, expected in config["source_sha256"].items()),
        "test_used_in_training": False, "deployed": False,
    }
    if not all(summary[key] for key in ("original_model_unchanged", "production_inference_unchanged", "raw_sources_unchanged")):
        raise RuntimeError("An original artifact changed during training")
    write_json(output_dir / "history.json", {key: [float(value) for value in values] for key, values in history.history.items()})
    summary["artifact_sha256"] = {path.name: digest(path) for path in output_dir.iterdir() if path.is_file()}
    write_json(output_dir / "training_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).parent / "data" / "pilot-v1")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "runs" / "cpu-pilot-v1")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261011)
    args = parser.parse_args()
    train(args.data_dir, args.output_dir, args.epochs, args.batch_size, args.learning_rate, args.patience, args.seed)
