"""Offline dictionary expansion V2: prepare, train, select on validation, audit.

Never edits V1 evidence, production inference, original weights, or raw sources.
No downloaded generator is executed and no dataset domain is resolved.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "4")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
from common import (INFERENCE, MODEL, SOURCE_DIR, WORKSPACE, digest, encode,
                    encoder_contract, read_jsonl, split_counts, verify_splits,
                    write_json, write_jsonl)
from prepare_data import read_family, read_tranco, TRANCO_FILE

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "expanded-v2"
RUNS = ROOT / "runs" / "dictionary-v2"
EVAL = ROOT / "evaluation" / "dictionary-v2"
V1 = ROOT / "runs" / "cpu-pilot-v1" / "candidate_model.h5"
PILOT = ROOT / "data" / "pilot-v1"
PRIOR_AUDIT = ROOT / "data" / "additional-holdout-v1"
SOURCES = ROOT / "sources" / "umudga-v2"
KNOWN_DICTIONARY = ("matsnu", "suppobox_1", "suppobox_2", "suppobox_3",
                    "gozi_rfc4343", "gozi_gpl", "gozi_luther", "rovnix")
CHARACTER = ("alureon", "cryptolocker")
DIAGNOSTIC = ("gozi_nasa", "pizd")
SEED = 20261013


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def now():
    return datetime.now(timezone.utc).isoformat()


def new_dir(path):
    path = Path(path).resolve()
    if not path.is_relative_to((WORKSPACE / "dga-training").resolve()):
        raise ValueError("Output must remain in dga-training")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    return path


def group_key(domain):
    # This is explicitly NOT Public Suffix List/eTLD+1 grouping. It separates
    # identical full host labels appearing under different final suffixes.
    return domain.rsplit(".", 1)[0]


def bucket(domain, seed=SEED):
    number = int.from_bytes(hashlib.sha256(f"{seed}|{group_key(domain)}".encode()).digest()[:8], "big") % 10000
    return "train" if number < 7000 else "validation" if number < 8500 else "test"


def verify_group_splits(splits):
    verify_splits(splits)
    seen = set()
    for name, records in splits.items():
        groups = {group_key(row["domain"]) for row in records}
        if seen & groups:
            raise ValueError(f"Host-label group leakage involving {name}")
        seen.update(groups)


def family_weights(records):
    """Half total mass to non-DGA; half to DGA, equally per source variant."""
    counts = Counter(row["family"] for row in records if row["label"] == 1)
    negatives = sum(row["label"] == 0 for row in records)
    if not counts or not negatives:
        raise ValueError("Both classes are required")
    n = len(records)
    return np.asarray([n / (2 * len(counts) * counts[row["family"]]) if row["label"]
                       else n / (2 * negatives) for row in records], dtype=np.float32)


def protect():
    paths = [MODEL, INFERENCE, V1, PILOT / "manifest.json", PRIOR_AUDIT / "manifest.json"]
    for folder in (PILOT, PRIOR_AUDIT, ROOT / "runs" / "cpu-pilot-v1"):
        paths.extend(path for path in folder.iterdir() if path.is_file())
    paths.extend(ROOT / name for name in ("common.py", "prepare_data.py", "train_candidate.py",
                 "evaluate_baseline.py", "study_threshold.py", "additional_holdout.py"))
    return {str(path.resolve()): digest(path) for path in sorted(set(paths))}


def verify_protected(manifest):
    for path, expected in {**manifest["protected_sha256"], **manifest["source_sha256"]}.items():
        if digest(path) != expected:
            raise ValueError(f"Protected file changed: {path}")
    if encoder_contract() != manifest["encoder"]:
        raise ValueError("Encoder changed")


def prepare(cap=10000):
    output = new_dir(DATA)
    if cap < 1000 or cap % 20:
        raise ValueError("Cap must be >= 1000 and divisible by 20")
    provenance = read_json(SOURCES / "provenance.json")
    contract = encoder_contract()
    source_paths = {family: SOURCES / value["local_name"] for family, value in provenance["files"].items()}
    source_paths["matsnu"] = SOURCE_DIR / "matsnu_1000000.txt"
    for family, item in provenance["files"].items():
        if digest(source_paths[family]) != item["sha256"]:
            raise ValueError("Downloaded source integrity mismatch")
    source_hashes = {str(path.resolve()): digest(path) for path in source_paths.values()}
    source_hashes[str((SOURCE_DIR / TRANCO_FILE).resolve())] = digest(SOURCE_DIR / TRANCO_FILE)
    groups, source_stats = {}, {}
    for family, path in source_paths.items():
        groups[family], source_stats[family] = read_family(path, contract)
    tranco, tranco_stats = read_tranco(SOURCE_DIR / TRANCO_FILE, contract)
    old = {name: read_jsonl(PILOT / f"{name}.jsonl") for name in ("train", "validation", "test")}
    prior = read_jsonl(PRIOR_AUDIT / "holdout.jsonl")
    prior_quarantine = read_jsonl(PILOT / "quarantine.jsonl")
    old_all_groups = {group_key(row["domain"]) for rows in old.values() for row in rows}
    old_all_groups.update(group_key(row["domain"]) for row in prior + prior_quarantine)
    old_eval_groups = {group_key(row["domain"]) for rows in (old["validation"], old["test"], prior, prior_quarantine) for row in rows}
    known = KNOWN_DICTIONARY + CHARACTER
    positive_group_counts = Counter(key for family in known for key in {group_key(domain) for domain in groups[family]})
    positive_groups = set(positive_group_counts)
    negative_groups = {group_key(domain) for domain in tranco}
    conflict_groups = (positive_groups & negative_groups) | {key for key, count in positive_group_counts.items() if count > 1}
    excluded_new = old_all_groups | conflict_groups
    excluded_replay = old_eval_groups | conflict_groups
    rng = random.Random(SEED)
    splits = {name: [] for name in ("train", "validation", "test")}
    counts = {}
    limits = {"train": cap * 70 // 100, "validation": cap * 15 // 100, "test": cap * 15 // 100}
    for family in known:
        pool = sorted(domain for domain in groups[family] if group_key(domain) not in excluded_new)
        partitions = {name: [] for name in splits}
        for domain in pool:
            partitions[bucket(domain)].append(domain)
        kind = "dictionary" if family in KNOWN_DICTIONARY else "character"
        counts[family] = {"eligible_new": len(pool), "split_selected": {}}
        for name in splits:
            selected = rng.sample(partitions[name], min(limits[name], len(partitions[name])))
            splits[name].extend({"domain": domain, "label": 1, "family": family, "kind": kind,
                                 "source_file": source_paths[family].name, "origin": "new_v2_source"} for domain in selected)
            counts[family]["split_selected"][name] = len(selected)
    # Replay only old TRAIN rows; all old validation/test/audit groups remain out.
    replay = [{**row, "origin": "v1_train_replay"} for row in old["train"]
              if group_key(row["domain"]) not in excluded_replay]
    splits["train"].extend(replay)
    width = (tranco_stats["max_rank"] + 4) // 5
    negative_pools = {(name, band): [] for name in splits for band in range(1, 6)}
    for domain, rank in sorted(tranco.items()):
        if group_key(domain) not in excluded_new:
            negative_pools[(bucket(domain), min(5, (rank - 1) // width + 1))].append((domain, rank))
    for name in splits:
        positives = sum(row["label"] for row in splits[name])
        negatives = sum(row["label"] == 0 for row in splits[name])
        required = positives - negatives
        if required < 0:
            raise ValueError("Replay has excess negative rows")
        for band in range(1, 6):
            size = required // 5 + int(band <= required % 5)
            selected = rng.sample(negative_pools[(name, band)], size)
            splits[name].extend({"domain": domain, "label": 0, "family": "tranco", "kind": "non_dga_proxy",
                                 "rank": rank, "rank_band": band, "source_file": TRANCO_FILE,
                                 "origin": "new_v2_source"} for domain, rank in selected)
        rng.shuffle(splits[name])
    verify_group_splits(splits)
    if any(group_key(row["domain"]) in old_eval_groups for rows in splits.values() for row in rows):
        raise ValueError("Old evaluation groups entered V2")
    if any(group_key(row["domain"]) in old_all_groups for name in ("validation", "test") for row in splits[name]):
        raise ValueError("V2 evaluation contains previously seen local rows")
    occupied = {group_key(row["domain"]) for rows in splits.values() for row in rows}
    diagnostic = []
    for family in DIAGNOSTIC:
        excluded_diagnostic = old_all_groups | occupied | positive_groups | negative_groups
        pool = sorted(domain for domain in groups[family] if group_key(domain) not in
                      excluded_diagnostic)
        selected = rng.sample(pool, min(5000, len(pool)))
        diagnostic.extend({"domain": domain, "label": 1, "family": family, "kind": "dictionary",
                           "source_file": source_paths[family].name, "origin": "withheld_variant_diagnostic"}
                          for domain in selected)
        occupied.update(group_key(domain) for domain in selected)
    verify_group_splits({**splits, "diagnostic": diagnostic})
    manifest = {"created_utc": now(), "seed": SEED, "cap_new_per_source_variant": cap,
                "sampling": counts, "splits": {name: split_counts(rows) for name, rows in splits.items()},
                "diagnostic": split_counts(diagnostic), "replayed_v1_train_rows": len(replay),
                "conflicting_host_label_groups_quarantined": len(conflict_groups),
                "encoder": contract, "source_sha256": source_hashes, "source_stats": source_stats,
                "provenance_sha256": digest(SOURCES / "provenance.json"), "protected_sha256": protect(),
                "group_rule": "Entire hostname excluding final suffix; NOT PSL/eTLD+1, word, seed or time grouping",
                "local_old_evaluation_overlap": 0, "local_old_train_overlap_in_new_evaluation": 0,
                "protocol": {"initializations": [{"name": "from-v1", "path": str(V1), "learning_rate": 0.00005},
                                                 {"name": "from-original", "path": str(MODEL), "learning_rate": 0.0001}],
                             "epochs_max": 15, "batch_size": 128, "patience": 3,
                             "optimizer": "Adam", "loss": "binary_crossentropy",
                             "weights": "50% total loss mass non-DGA, 50% DGA equally per source variant",
                             "checkpoint": "minimum weighted validation loss", "target_validation_fpr": 0.01,
                             "minimum_validation_character_recall": 0.95,
                             "candidate_selection": "maximum macro dictionary source-variant recall at own validation-selected 1% FPR; char >= .95; tie lower val_loss then run name",
                             "fallback": "If no candidate meets character gate, retain best but label gate failed; never deploy",
                             "diagnostic_used_for_selection": False, "deployment_allowed": False},
                "limitations": ["Tranco is an assumed non-DGA proxy, not verified safe sites.",
                    "Generated UMUDGA names do not prove live malware, phishing or registration.",
                    "More variants are not the same as more independent malware families.",
                    "Pizd is related/aliased to Suppobox; its diagnostic is not an unseen-independent-family benchmark.",
                    "Gozi NASA is a withheld dictionary variant, not an unrelated unseen malware family.",
                    "Publisher fixed generation configurations; no independent temporal/seed/word-list split is established.",
                    "Pretrained original model's historical training data are unknown.",
                    "Exact/local host-label disjointness does not exclude shared words or historical pretrained overlap.",
                    "Pilot V1 train is replayed only into V2 train; all old eval groups are excluded from V2.",
                    "Scores are not calibrated probabilities; validation FPR budget is not a real-network guarantee.",
                    "Encoder preserves hyphen/padding ID collision and max length 82 for compatibility."]}
    verify_protected(manifest)
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in {**splits, "diagnostic": diagnostic}.items():
        write_jsonl(output / f"{name}.jsonl", rows)
        with (output / f"{name}.npz").open("xb") as stream:
            np.savez_compressed(stream, x=encode(rows, contract), y=np.array([row["label"] for row in rows], dtype=np.int8))
    manifest["files"] = {path.name: digest(path) for path in output.iterdir()}
    write_json(output / "manifest.json", manifest)
    print(json.dumps({"data": str(output), "splits": manifest["splits"], "diagnostic": manifest["diagnostic"]}), flush=True)
    return manifest


def load_split(name, manifest):
    for suffix in ("jsonl", "npz"):
        if digest(DATA / f"{name}.{suffix}") != manifest["files"][f"{name}.{suffix}"]:
            raise ValueError("Split input changed")
    rows = read_jsonl(DATA / f"{name}.jsonl")
    with np.load(DATA / f"{name}.npz", allow_pickle=False) as arrays:
        x, y = arrays["x"], arrays["y"]
    np.testing.assert_array_equal(x, encode(rows, manifest["encoder"]))
    np.testing.assert_array_equal(y, [row["label"] for row in rows])
    return rows, x, y


def train():
    import tensorflow as tf
    from train_candidate import EpochAudit
    manifest = read_json(DATA / "manifest.json")
    verify_protected(manifest)
    tf.config.set_visible_devices([], "GPU")
    tf.config.experimental.enable_op_determinism()
    train_rows, xt, yt = load_split("train", manifest)
    val_rows, xv, yv = load_split("validation", manifest)
    verify_group_splits({"train": train_rows, "validation": val_rows})
    wt, wv = family_weights(train_rows), family_weights(val_rows)
    protocol = manifest["protocol"]
    for initialization in protocol["initializations"]:
        output = RUNS / initialization["name"]
        if (output / "training_summary.json").exists():
            summary = read_json(output / "training_summary.json")
            if summary["data_manifest_sha256"] != digest(DATA / "manifest.json"):
                raise ValueError("Completed run belongs to another dataset")
            for name, sha in summary["artifacts"].items():
                if digest(output / name) != sha:
                    raise ValueError("Completed run changed")
            continue
        output = new_dir(output)
        output.mkdir(parents=True, exist_ok=False)
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        model = tf.keras.models.load_model(initialization["path"], compile=False)
        before = [array.copy() for array in model.get_weights()]
        model.trainable = True
        model.compile(optimizer=tf.keras.optimizers.Adam(initialization["learning_rate"]),
                      loss=tf.keras.losses.BinaryCrossentropy(from_logits=False),
                      weighted_metrics=[tf.keras.metrics.BinaryAccuracy(name="weighted_accuracy")])
        config = {"started_utc": now(), "argv": sys.argv, "initialization": initialization,
                  "initial_model_sha256": digest(initialization["path"]), "protocol": protocol,
                  "trainable_parameters": int(sum(np.prod(weight.shape) for weight in model.trainable_weights)),
                  "data_manifest_sha256": digest(DATA / "manifest.json"), "script_sha256": digest(__file__),
                  "device": "CPU", "python": platform.python_version(), "tensorflow": tf.__version__,
                  "train_rows": len(yt), "validation_rows": len(yv), "test_used_in_training": False,
                  "diagnostic_used_in_training": False, "deployed": False}
        write_json(output / "config.json", config)
        checkpoint = output / "best_checkpoint.h5"
        audit = EpochAudit(output / "epoch_log.jsonl")
        started = time.perf_counter()
        print(f"V2 {initialization['name']}: {len(yt)} train / {len(yv)} validation; CPU", flush=True)
        history = model.fit(xt, yt, sample_weight=wt, validation_data=(xv, yv, wv),
            batch_size=protocol["batch_size"], epochs=protocol["epochs_max"], shuffle=True, verbose=2,
            callbacks=[tf.keras.callbacks.TerminateOnNaN(),
                       tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss", mode="min", save_best_only=True),
                       tf.keras.callbacks.EarlyStopping(monitor="val_loss", mode="min", patience=protocol["patience"], restore_best_weights=True), audit])
        elapsed = time.perf_counter() - started
        if not audit.rows or not all(np.isfinite(weight).all() for weight in model.get_weights()):
            raise ValueError("Invalid model after training")
        selected = tf.keras.models.load_model(checkpoint, compile=False)
        selected.save(output / "candidate_model.h5", include_optimizer=False)
        reloaded = tf.keras.models.load_model(output / "candidate_model.h5", compile=False)
        np.testing.assert_allclose(selected(xv[:128], training=False).numpy(), reloaded(xv[:128], training=False).numpy(), atol=1e-7)
        change = max(float(np.max(np.abs(old - new))) for old, new in zip(before, reloaded.get_weights()))
        if change == 0:
            raise ValueError("Weights did not change")
        write_json(output / "history.json", {key: list(map(float, values)) for key, values in history.history.items()})
        verify_protected(manifest)
        best = min(audit.rows, key=lambda row: row["val_loss"])
        summary = {"completed_utc": now(), "epochs_completed": len(audit.rows), "fit_seconds": elapsed,
                   "best_epoch": best["epoch"], "best_validation_loss": best["val_loss"],
                   "max_absolute_weight_change": change, "data_manifest_sha256": config["data_manifest_sha256"],
                   "reload_equivalence_verified": True, "test_used_in_training": False, "deployed": False,
                   "artifacts": {path.name: digest(path) for path in output.iterdir() if path.is_file()}}
        write_json(output / "training_summary.json", summary)
        print(json.dumps({"run": initialization["name"], **summary}), flush=True)


def scores_for(path, x):
    import tensorflow as tf
    model = tf.keras.models.load_model(path, compile=False)
    if model.input_shape != (None, 82) or model.output_shape != (None, 1):
        raise ValueError("Incompatible model shape")
    result = np.concatenate([model(x[start:start + 256], training=False).numpy()[:, 0]
                             for start in range(0, len(x), 256)]).astype(np.float64) if len(x) else np.array([], dtype=np.float64)
    if not np.isfinite(result).all() or not ((result >= 0) & (result <= 1)).all():
        raise ValueError("Invalid model scores")
    return result


def extended_metrics(rows, scores, threshold):
    from evaluate_baseline import summarize
    metrics, predicted = summarize(rows, scores, threshold)
    values = [entry["recall"] for family, entry in metrics["by_family"].items() if family in KNOWN_DICTIONARY]
    metrics["macro_dictionary_source_variant_recall"] = float(np.mean(values))
    return metrics, predicted


def select():
    from study_threshold import select_threshold
    manifest = read_json(DATA / "manifest.json")
    verify_protected(manifest)
    output = new_dir(EVAL)
    rows, x, y = load_split("validation", manifest)
    protocol = manifest["protocol"]
    candidates = {item["name"]: RUNS / item["name"] / "candidate_model.h5" for item in protocol["initializations"]}
    references = {"original": MODEL, "v1": V1}
    all_models = {**references, **candidates}
    comparisons = {}
    validation_scores = {}
    for name, path in all_models.items():
        if name in candidates:
            summary = read_json(path.parent / "training_summary.json")
            if summary["data_manifest_sha256"] != digest(DATA / "manifest.json"):
                raise ValueError("Candidate data mismatch")
            for artifact, sha in summary["artifacts"].items():
                if digest(path.parent / artifact) != sha:
                    raise ValueError("Candidate artifact changed")
        scores = scores_for(path, x)
        chosen, _ = select_threshold(y, scores, protocol["target_validation_fpr"], minimum=0.5)
        metrics, _ = extended_metrics(rows, scores, chosen["threshold"])
        comparisons[name] = {"path": str(path.resolve()), "sha256": digest(path), "threshold": chosen["threshold"],
                             "threshold_selection": chosen, "validation": metrics,
                             "character_gate_passed": metrics["by_dga_kind"]["character"]["recall"] >= protocol["minimum_validation_character_recall"]}
        validation_scores[name] = scores
    eligible = [name for name in candidates if comparisons[name]["character_gate_passed"]]
    pool = eligible or list(candidates)
    selected_name = min(pool, key=lambda name: (-comparisons[name]["validation"]["macro_dictionary_source_variant_recall"],
                                              read_json(RUNS / name / "training_summary.json")["best_validation_loss"], name))
    selection = {"frozen_utc": now(), "selected_name": selected_name, "character_gate_passed": bool(eligible),
                 "models": comparisons, "data_manifest_sha256": digest(DATA / "manifest.json"),
                 "selection_split": "validation", "test_used_for_selection": False,
                 "diagnostic_used_for_selection": False, "deployed": False,
                 "reference_fixed_thresholds": {"original": 0.5, "v1": 0.9670181274414064}}
    verify_protected(manifest)
    output.mkdir(parents=True, exist_ok=False)
    for name, scores in validation_scores.items():
        write_jsonl(output / f"validation-{name}.jsonl", [{**row, "model_score": float(score)} for row, score in zip(rows, scores)])
    write_json(output / "selection.json", selection)
    print(json.dumps({"selected": selected_name, "comparisons": comparisons}), flush=True)
    return selection


def evaluate():
    output = new_dir(EVAL / "final-test")
    manifest = read_json(DATA / "manifest.json")
    selection = read_json(EVAL / "selection.json")
    selection_hash = digest(EVAL / "selection.json")
    if selection["data_manifest_sha256"] != digest(DATA / "manifest.json"):
        raise ValueError("Frozen selection data mismatch")
    verify_protected(manifest)
    rows, x, _ = load_split("test", manifest)
    diagnostic, xd, _ = load_split("diagnostic", manifest)
    train_rows = read_jsonl(DATA / "train.jsonl")
    val_rows = read_jsonl(DATA / "validation.jsonl")
    verify_group_splits({"train": train_rows, "validation": val_rows, "test": rows, "diagnostic": diagnostic})
    output.mkdir(parents=True, exist_ok=False)
    results, diagnostic_results = {}, {}
    # Selection is already immutable. Evaluate only the selected V2 candidate,
    # original and V1; unselected candidate test is not consulted.
    for name in ("original", "v1", selection["selected_name"]):
        item = selection["models"][name]
        if digest(item["path"]) != item["sha256"]:
            raise ValueError("Frozen model changed")
        scores = scores_for(item["path"], x)
        metrics, predictions = extended_metrics(rows, scores, item["threshold"])
        reference, _ = extended_metrics(rows, scores, selection["reference_fixed_thresholds"].get(name, 0.5))
        results[name] = {"same_validation_fpr_budget": metrics, "fixed_reference_threshold": reference}
        write_jsonl(output / f"predictions-{name}.jsonl", [{**row, "model_score": float(score), "predicted_label": int(pred)}
                                                            for row, score, pred in zip(rows, scores, predictions)])
        dscores = scores_for(item["path"], xd)
        diagnostic_results[name] = {}
        for family in DIAGNOSTIC:
            mask = np.array([row["family"] == family for row in diagnostic], dtype=bool)
            detected = int((dscores[mask] >= item["threshold"]).sum())
            support = int(mask.sum())
            diagnostic_results[name][family] = {"support": support, "true_positive": detected,
                                               "recall": detected / support if support else None}
        write_jsonl(output / f"diagnostic-{name}.jsonl", [{**row, "model_score": float(score),
                    "predicted_label": int(score >= item["threshold"])} for row, score in zip(diagnostic, dscores)])
        print(json.dumps({"model": name, "dictionary_recall": metrics["by_dga_kind"]["dictionary"]["recall"],
                          "macro_dictionary_recall": metrics["macro_dictionary_source_variant_recall"],
                          "fpr": metrics["false_positive_rate_tranco_proxy"]}), flush=True)
    if digest(EVAL / "selection.json") != selection_hash:
        raise ValueError("Frozen selection changed")
    verify_protected(manifest)
    selected = results[selection["selected_name"]]["same_validation_fpr_budget"]
    v1 = results["v1"]["same_validation_fpr_budget"]
    summary = {"completed_utc": now(), "selection_sha256": selection_hash,
               "data_manifest_sha256": digest(DATA / "manifest.json"), "selected_name": selection["selected_name"],
               "results": results, "withheld_variant_diagnostic": diagnostic_results,
               "dictionary_macro_gain_vs_v1": selected["macro_dictionary_source_variant_recall"] - v1["macro_dictionary_source_variant_recall"],
               "observed_test_fpr_at_most_1_percent": selected["false_positive_rate_tranco_proxy"] <= 0.01,
               "validation_character_gate_passed": selection["character_gate_passed"],
               "original_model_unchanged": True, "v1_unchanged": True, "production_inference_unchanged": True,
               "test_used_for_model_or_threshold_selection": False, "deployed": False,
               "limitations": manifest["limitations"],
               "prediction_sha256": {path.name: digest(path) for path in output.iterdir() if path.is_file()}}
    write_json(output / "metrics.json", summary)
    return summary


def verify():
    manifest = read_json(DATA / "manifest.json")
    verify_protected(manifest)
    splits = {}
    for name in ("train", "validation", "test", "diagnostic"):
        splits[name], _, _ = load_split(name, manifest)
    verify_group_splits(splits)
    selection = read_json(EVAL / "selection.json")
    final = EVAL / "final-test"
    metrics = read_json(final / "metrics.json")
    if metrics["selection_sha256"] != digest(EVAL / "selection.json") or metrics["data_manifest_sha256"] != digest(DATA / "manifest.json"):
        raise ValueError("Frozen evidence mismatch")
    for filename, sha in metrics["prediction_sha256"].items():
        if digest(final / filename) != sha:
            raise ValueError("Prediction file changed")
    for name in ("original", "v1", selection["selected_name"]):
        item = selection["models"][name]
        if digest(item["path"]) != item["sha256"]:
            raise ValueError("Evaluated model changed")
        rows = read_jsonl(final / f"predictions-{name}.jsonl")
        if [row["domain"] for row in rows] != [row["domain"] for row in splits["test"]]:
            raise ValueError("Prediction order differs")
        scores = np.array([row["model_score"] for row in rows], dtype=np.float64)
        recomputed, predicted = extended_metrics(splits["test"], scores, item["threshold"])
        if recomputed != metrics["results"][name]["same_validation_fpr_budget"]:
            raise ValueError("Metrics recount differs")
        np.testing.assert_array_equal(predicted, [row["predicted_label"] for row in rows])
    result = {"verified_utc": now(), "verified": True, "model": selection["models"][selection["selected_name"]],
              "protected_files_unchanged": True, "host_label_group_overlap": 0,
              "test_metric_recount_verified": True, "deployed": False}
    if not (EVAL / "verification.json").exists():
        write_json(EVAL / "verification.json", result)
    print(json.dumps({"verified": True, "deployed": False}), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "train", "select", "evaluate", "verify"))
    parser.add_argument("--cap", type=int, default=10000)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.cap)
    else:
        {"train": train, "select": select, "evaluate": evaluate, "verify": verify}[args.mode]()
