"""Check, score, or select V3 on policy_validation only; NEVER fit/open holdout.

Standard-library imports only until explicit --score-policy. Selection operates
on immutable saved scores, using exact counts/Fractions and float64 >= cuts.
"""
import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import importlib.metadata
from itertools import groupby
import json
import math
from pathlib import Path
import platform
import sys
import time

SESSION_ROOT = Path(__file__).resolve().parent
WORKSPACE = SESSION_ROOT.parents[2]
PROTOCOL_PATH = SESSION_ROOT / "policy_protocol_v3.json"
CANDIDATES = ("original_control", "original_balanced_kinds", "v2_balanced_kinds")
MODEL_IDS = ("legacy", "v2") + CANDIDATES
KINDS = ("non_dga_proxy", "character", "dictionary")
MAX_THRESHOLD = math.nextafter(1.0, math.inf)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify_hash(path, expected):
    actual = digest(path)
    if actual != expected.lower():
        raise ValueError(f"SHA-256 mismatch: {path}")
    return actual


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream, object_pairs_hook=_unique_object)


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_jsonl(path, rows):
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def workspace_path(relative):
    relative = Path(relative)
    if relative.is_absolute():
        raise ValueError("Expected workspace-relative path")
    result = (WORKSPACE / relative).resolve()
    if not result.is_relative_to(WORKSPACE.resolve()):
        raise ValueError("Input path escapes workspace")
    return result


def reserve_output(path, session_root, create=False):
    path, root = Path(path), Path(session_root).resolve()
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite/resume: {path}")
    result = path.resolve()
    if result.parent != root / "policy":
        raise ValueError("Output must be a direct child of session/policy")
    if create:
        result.parent.mkdir(exist_ok=True)
        result.mkdir(exist_ok=False)
    return result


def extract_encoder(path):
    wanted = {"CHAR2IDX", "MAX_DOMAIN_LENGTH", "SCORE_THRESHOLD"}
    values = {}
    for node in ast.parse(Path(path).read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    if target.id in values:
                        raise ValueError("Repeated encoder constant")
                    values[target.id] = ast.literal_eval(node.value)
    if set(values) != wanted or values["MAX_DOMAIN_LENGTH"] != 82 or values["CHAR2IDX"].get("-") != 0:
        raise ValueError("Unexpected encoder contract")
    return values


def _cohort(rows):
    if not rows:
        raise ValueError("Empty cohort")
    families, ranks = {}, Counter()
    for row in rows:
        label, kind, family = row.get("label"), row.get("kind"), row.get("family")
        if type(label) is not int or label not in (0, 1) or kind not in KINDS:
            raise ValueError("Invalid label/kind")
        if (label == 0) != (kind == "non_dga_proxy"):
            raise ValueError("Label/kind mismatch")
        if not isinstance(family, str) or not family:
            raise ValueError("Invalid family")
        item = families.setdefault(family, {"label": label, "kind": kind, "support": 0})
        if item["label"] != label or item["kind"] != kind:
            raise ValueError("Family has conflicting labels/kinds")
        item["support"] += 1
        band = row.get("rank_band")
        if band is not None:
            if label != 0 or type(band) is not int or not 1 <= band <= 5:
                raise ValueError("Invalid negative rank band")
            ranks[str(band)] += 1
    if {item["kind"] for item in families.values()} != set(KINDS):
        raise ValueError("All three kinds must be present")
    return families, ranks


def validate_scores(rows, scores):
    _cohort(rows)
    if len(rows) != len(scores):
        raise ValueError("Score/record length mismatch")
    normalized = []
    for value in scores:
        if type(value) not in (int, float):
            raise ValueError("Score must be numeric, not bool/string")
        value = float(value)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("Score must be finite and in [0,1]")
        normalized.append(value)
    return normalized


def _threshold(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= MAX_THRESHOLD:
        raise ValueError("Invalid finite float64 threshold")
    return float(value)


def wilson_interval(successes, total):
    if type(successes) is not int or type(total) is not int or not 0 <= successes <= total or total < 1:
        raise ValueError("Invalid interval counts")
    z = 1.959963984540054
    p, z2 = successes / total, z * z
    denominator = 1 + z2 / total
    center = (p + z2 / (2 * total)) / denominator
    radius = z * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _metrics(families, ranks, predicted, rank_fp, threshold):
    by_family, kind_n, kind_tp = {}, Counter(), Counter()
    for family, item in sorted(families.items()):
        n, hits, kind = item["support"], predicted[family], item["kind"]
        kind_n[kind] += n
        kind_tp[kind] += hits
        detail = {**item}
        if item["label"] == 1:
            detail.update(true_positive=hits, false_negative=n - hits,
                          recall=hits / n, ci95=wilson_interval(hits, n))
        else:
            detail.update(false_positive=hits, true_negative=n - hits,
                          fpr=hits / n, ci95=wilson_interval(hits, n))
        by_family[family] = detail
    dictionary_families = [family for family, item in families.items() if item["kind"] == "dictionary"]
    macro = sum((Fraction(predicted[family], families[family]["support"])
                 for family in dictionary_families), Fraction()) / len(dictionary_families)
    negative_n, fp = kind_n["non_dga_proxy"], kind_tp["non_dga_proxy"]
    char_n, char_tp = kind_n["character"], kind_tp["character"]
    dict_n, dict_tp = kind_n["dictionary"], kind_tp["dictionary"]
    return {
        "threshold": float(threshold), "threshold_hex": float(threshold).hex(),
        "confusion_matrix": {"true_negative": negative_n - fp, "false_positive": fp,
                             "false_negative": char_n + dict_n - char_tp - dict_tp,
                             "true_positive": char_tp + dict_tp},
        "non_dga_proxy": {"support": negative_n, "false_positive": fp, "fpr": fp / negative_n,
                          "ci95": wilson_interval(fp, negative_n)},
        "character": {"support": char_n, "true_positive": char_tp, "recall": char_tp / char_n,
                      "ci95": wilson_interval(char_tp, char_n)},
        "dictionary": {"support": dict_n, "true_positive": dict_tp, "micro_recall": dict_tp / dict_n,
                       "macro_recall": float(macro), "macro_exact": {
                           "numerator": macro.numerator, "denominator": macro.denominator},
                       "micro_ci95": wilson_interval(dict_tp, dict_n),
                       "macro_ci95": None,
                       "macro_ci_note": "Mean of source-variant recalls; no binomial CI invented for the macro statistic"},
        "by_family": by_family,
        "by_rank_band": {band: {"support": n, "false_positive": rank_fp[band],
                                 "fpr": rank_fp[band] / n, "ci95": wilson_interval(rank_fp[band], n)}
                         for band, n in sorted(ranks.items())},
        "ci_method": "nominal two-sided Wilson 95%; grouping/dependence and policy selection are not adjusted",
    }


def metrics_at_threshold(rows, scores, threshold):
    scores, threshold = validate_scores(rows, scores), _threshold(threshold)
    families, ranks = _cohort(rows)
    predicted, rank_fp = Counter(), Counter()
    for row, score in zip(rows, scores):
        if score >= threshold:
            predicted[row["family"]] += 1
            if row.get("rank_band") is not None:
                rank_fp[str(row["rank_band"])] += 1
    return _metrics(families, ranks, predicted, rank_fp, threshold)


def _macro(metrics):
    exact = metrics["dictionary"]["macro_exact"]
    return Fraction(exact["numerator"], exact["denominator"])


def _cohort_signature(metrics):
    return {family: (item["label"], item["kind"], item["support"])
            for family, item in metrics["by_family"].items()}


def gate_results(metrics, legacy_metrics, v2_metrics):
    if not (_cohort_signature(metrics) == _cohort_signature(legacy_metrics) == _cohort_signature(v2_metrics)):
        raise ValueError("Gates must use the same policy cohort/denominators")
    neg, char, dictionary = metrics["non_dga_proxy"], metrics["character"], metrics["dictionary"]
    gates = {
        "fpr": neg["false_positive"] * 100 <= neg["support"],
        "character": char["true_positive"] * legacy_metrics["character"]["support"]
            >= legacy_metrics["character"]["true_positive"] * char["support"],
        "dictionary_micro": dictionary["true_positive"] * v2_metrics["dictionary"]["support"]
            >= v2_metrics["dictionary"]["true_positive"] * dictionary["support"],
        "dictionary_macro": _macro(metrics) >= _macro(v2_metrics),
    }
    gates["eligible"] = all(gates.values())
    return gates


def _rank(best, candidate_id=""):
    metrics = best["metrics"]
    return (-_macro(metrics), -Fraction(metrics["dictionary"]["true_positive"], metrics["dictionary"]["support"]),
            metrics["non_dga_proxy"]["false_positive"], candidate_id, best["threshold"])


def sweep_thresholds(rows, scores, legacy_metrics, v2_metrics):
    scores = validate_scores(rows, scores)
    families, ranks = _cohort(rows)
    predicted = Counter({family: item["support"] for family, item in families.items()})
    rank_fp = Counter(ranks)
    points, best = [], None

    def inspect(threshold):
        nonlocal best
        metrics = _metrics(families, ranks, predicted, rank_fp, threshold)
        gates = gate_results(metrics, legacy_metrics, v2_metrics)
        exact = metrics["dictionary"]["macro_exact"]
        points.append({"threshold": threshold, "threshold_hex": threshold.hex(),
                       "false_positive": metrics["non_dga_proxy"]["false_positive"],
                       "character_true_positive": metrics["character"]["true_positive"],
                       "dictionary_true_positive": metrics["dictionary"]["true_positive"],
                       "dictionary_macro_numerator": exact["numerator"],
                       "dictionary_macro_denominator": exact["denominator"], "gates": gates})
        if gates["eligible"]:
            choice = {"threshold": threshold, "threshold_hex": threshold.hex(), "metrics": metrics, "gates": gates}
            if best is None or _rank(choice) < _rank(best):
                best = choice

    inspect(0.0)
    # Remove entire tied groups; a tied negative score cannot be split to meet FP budget.
    for score, group in groupby(sorted(enumerate(scores), key=lambda pair: pair[1]), key=lambda pair: pair[1]):
        for index, _ in group:
            row = rows[index]
            predicted[row["family"]] -= 1
            if row.get("rank_band") is not None:
                rank_fp[str(row["rank_band"])] -= 1
        inspect(math.nextafter(score, math.inf))
    if best is not None and metrics_at_threshold(rows, scores, best["threshold"]) != best["metrics"]:
        raise RuntimeError("Sweep differs from independent direct recount")
    return best, points


def select_winner(candidate_results):
    eligible = [(candidate_id, best) for candidate_id, best in candidate_results.items() if best is not None]
    if not eligible:
        return None
    if any(best["gates"].get("eligible") is not True for _, best in eligible):
        raise ValueError("Ineligible result cannot be a winner")
    candidate_id, best = min(eligible, key=lambda pair: _rank(pair[1], pair[0]))
    return {"candidate_id": candidate_id, **best}


def paired_counts(rows, baseline_scores, candidate_scores, base_threshold, candidate_threshold):
    baseline_scores = validate_scores(rows, baseline_scores)
    candidate_scores = validate_scores(rows, candidate_scores)
    base_threshold, candidate_threshold = _threshold(base_threshold), _threshold(candidate_threshold)
    keys = ("baseline_wrong_candidate_right", "baseline_right_candidate_wrong", "both_correct", "both_wrong", "support")
    result = {group: dict.fromkeys(keys, 0) for group in ("all",) + KINDS}
    by_family = {row["family"]: dict.fromkeys(keys, 0) for row in rows}
    for row, old, new in zip(rows, baseline_scores, candidate_scores):
        old_right = int(old >= base_threshold) == row["label"]
        new_right = int(new >= candidate_threshold) == row["label"]
        key = ("both_correct" if old_right and new_right else "both_wrong" if not old_right and not new_right
               else "baseline_right_candidate_wrong" if old_right else "baseline_wrong_candidate_right")
        for counts in (result["all"], result[row["kind"]], by_family[row["family"]]):
            counts["support"] += 1
            counts[key] += 1
    result["by_family"] = by_family
    return result


def counts(rows):
    return {"rows": len(rows), "labels": dict(Counter(str(row["label"]) for row in rows)),
            **{key: dict(Counter(row[field] for row in rows)) for key, field in (
                ("kinds", "kind"), ("families", "family"), ("origins", "origin"))}}


def read_policy_rows(path, expected_counts, encoder):
    path = Path(path)
    if path.name != "policy_validation.jsonl":
        raise ValueError("Refusing to open a non-policy split")
    rows, seen = [], set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                raise ValueError("Blank policy JSONL record")
            row = json.loads(line, object_pairs_hook=_unique_object)
            if row.get("split") != "policy_validation":
                raise ValueError("Policy record has wrong role")
            domain = row.get("domain")
            if (not isinstance(domain, str) or not domain or "." not in domain
                    or domain != domain.strip().lower().rstrip(".")
                    or len(domain) > encoder["MAX_DOMAIN_LENGTH"]
                    or any(char not in encoder["CHAR2IDX"] for char in domain)):
                raise ValueError("Invalid policy domain/encoder")
            if domain in seen:
                raise ValueError("Duplicate policy domain")
            seen.add(domain)
            expected_origin = "new_proxy_snapshot" if row.get("label") == 0 else "new_generation"
            if row.get("origin") != expected_origin:
                raise ValueError("Historical replay/invalid origin in policy")
            fields = ("domain", "label", "kind", "family", "origin", "split", "rank_band")
            rows.append({key: row[key] for key in fields if key in row})
    _cohort(rows)
    actual = counts(rows)
    if any(actual[key] != expected_counts[key] for key in actual):
        raise ValueError("Policy counts differ from pinned manifest")
    return rows


def record_identity(rows):
    value = hashlib.sha256()
    for row in rows:
        value.update((json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8"))
    return value.hexdigest()


def validate_protocol(protocol):
    fixed = {"split": "policy_validation", "comparison": ">=", "score_dtype": "float64",
             "threshold_dtype": "float64", "fpr_gate_numerator": 1, "fpr_gate_denominator": 100,
             "batch_size": 128, "device": "CPU", "no_fit": True, "holdout_access_allowed": False,
             "deployment_allowed": False,
             "threshold_cuts": "0.0 then nextafter(each distinct score,+inf); remove whole tied groups",
             "ranking": "dictionary macro desc, micro desc, FP asc, candidate ID asc, threshold asc"}
    if any(protocol.get(key) != expected for key, expected in fixed.items()):
        raise ValueError("Policy rules differ from the approved experiment")
    if set(protocol["models"]) != set(MODEL_IDS) or protocol["candidate_ids"] != list(CANDIDATES):
        raise ValueError("Exactly two baselines and three candidates are required")
    if protocol["baseline_thresholds"] != {"legacy": 0.5, "v2": 0.9293439388275148}:
        raise ValueError("Baseline threshold changed")
    if protocol["expected_policy_counts"]["rows"] != 24600:
        raise ValueError("Unexpected policy cohort")


def collect_versions(expected):
    versions = {"python": platform.python_version(), **{name: importlib.metadata.version(name)
                for name in ("tensorflow", "keras", "numpy", "h5py")}}
    if versions != expected:
        raise ValueError(f"Environment differs from frozen versions: {versions}")
    return versions


def check_inputs():
    protocol = read_json(PROTOCOL_PATH)
    validate_protocol(protocol)
    verify_hash(__file__, protocol["selection_script_sha256"])
    pinned = {}
    for item in protocol["pinned_artifacts"]:
        pinned[item["path"]] = verify_hash(workspace_path(item["path"]), item["sha256"])
    training = read_json(workspace_path(protocol["training_protocol_path"]))
    pinned[protocol["training_protocol_path"]] = verify_hash(
        workspace_path(protocol["training_protocol_path"]), protocol["training_protocol_sha256"])
    for item in training["pinned_artifacts"]:
        pinned[item["path"]] = verify_hash(workspace_path(item["path"]), item["sha256"])
    data_dir = workspace_path(training["data_directory"])
    manifest, checksums = read_json(data_dir / "manifest.json"), read_json(data_dir / "checksums.json")
    policy_path = workspace_path(protocol["policy_path"])
    if policy_path != data_dir / "policy_validation.jsonl":
        raise ValueError("Wrong policy dataset path")
    expected = protocol["policy_sha256"]
    if expected != manifest["files"]["policy_validation.jsonl"] or expected != checksums["policy_validation.jsonl"]:
        raise ValueError("Policy hashes disagree")
    pinned[protocol["policy_path"]] = verify_hash(policy_path, expected)
    encoder = extract_encoder(workspace_path(training["encoder_source"]))
    if encoder != manifest["encoder"]:
        raise ValueError("Encoder/manifest mismatch")
    if (workspace_path(protocol["encoder_source"]) != workspace_path(training["encoder_source"])
            or protocol["encoder_source_sha256"] != digest(workspace_path(training["encoder_source"]))):
        raise ValueError("Policy freeze must describe the actual pinned encoder source")
    encoder_hash = hashlib.sha256(json.dumps({key: encoder[key] for key in ("CHAR2IDX", "MAX_DOMAIN_LENGTH")},
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if encoder_hash != protocol["encoder_sha256"]:
        raise ValueError("Encoder ID contract changed")
    if protocol["expected_policy_counts"] != manifest["counts"]["policy_validation"]:
        raise ValueError("Policy cohort manifest differs")
    report = read_json(workspace_path(training["data_verification_report"]))
    if report["status"] != "PASS" or report["manifest_sha256"] != digest(data_dir / "manifest.json"):
        raise ValueError("Independent data verification mismatch")
    bundle = read_json(workspace_path(training["v2_bundle"]))
    if bundle["threshold"] != protocol["baseline_thresholds"]["v2"] or bundle["encoder"] != encoder:
        raise ValueError("V2 metadata changed")
    for baseline_id in ("legacy", "v2"):
        baseline, initial = protocol["models"][baseline_id], training["initializations"][baseline_id]
        if baseline["sha256"] != initial["sha256"] or workspace_path(baseline["path"]) != workspace_path(initial["path"]):
            raise ValueError("Policy baseline differs from the frozen training initialization")
    sources = workspace_path(training["source_directory"])
    source_manifest = sources / "source_manifest.json"
    pinned[str(source_manifest.relative_to(WORKSPACE))] = verify_hash(source_manifest, manifest["source_manifest_sha256"])
    for relative, item in manifest["source_files"].items():
        artifact = (sources / relative).resolve()
        if not artifact.is_relative_to(sources):
            raise ValueError("Source artifact escapes pinned source directory")
        pinned[str(artifact.relative_to(WORKSPACE))] = verify_hash(artifact, item["sha256"])
    for model_id, item in protocol["models"].items():
        pinned[item["path"]] = verify_hash(workspace_path(item["path"]), item["sha256"])
        if model_id in CANDIDATES:
            if (workspace_path(item["summary_path"]).parent / "failure.json").exists():
                raise ValueError("Candidate has a failure marker; do not select an ambiguous run")
            summary = read_json(workspace_path(item["summary_path"]))
            with workspace_path(item["epoch_log_path"]).open(encoding="utf-8") as stream:
                epochs = [json.loads(line, object_pairs_hook=_unique_object) for line in stream if line.strip()]
            if not epochs or [row["epoch"] for row in epochs] != list(range(1, len(epochs) + 1)):
                raise ValueError("Invalid candidate epoch history")
            if any(not math.isfinite(row["val_loss"]) or not math.isfinite(row["loss"]) for row in epochs):
                raise ValueError("Non-finite candidate epoch history")
            best = min(epochs, key=lambda row: (row["val_loss"], row["epoch"]))
            if (summary["status"] != "TRAINING_COMPLETED_NOT_POLICY_SELECTED" or summary["candidate_id"] != model_id
                    or summary["best_epoch"] != best["epoch"] or summary["epochs_completed"] != len(epochs)
                    or summary["best_common_weighted_dev_loss"] != best["val_loss"]
                    or summary["candidate_model_sha256"] != item["sha256"] or best["checkpoint_sha256"] != item["sha256"]
                    or summary["protocol_sha256"] != protocol["training_protocol_sha256"]
                    or summary["encoder_sha256"] != encoder_hash or summary["v3_threshold"] is not None
                    or any(summary[key] for key in ("policy_validation_used", "locked_holdout_used", "deployed"))):
                raise ValueError("Candidate is not the pinned dev-selected checkpoint")
            verify_hash(workspace_path(item["selected_checkpoint_path"]), item["sha256"])
            run_root = workspace_path(item["summary_path"]).parent
            for relative, expected_hash in summary["artifact_sha256"].items():
                artifact = (run_root / relative).resolve()
                if not artifact.is_relative_to(run_root):
                    raise ValueError("Training artifact escapes run directory")
                pinned[str(artifact.relative_to(WORKSPACE))] = verify_hash(artifact, expected_hash)
    if bundle["model_sha256"] != protocol["models"]["v2"]["sha256"]:
        raise ValueError("V2 checkpoint/bundle mismatch")
    if protocol["holdout_metadata"] != {"path": str((data_dir / "locked_holdout.jsonl").relative_to(WORKSPACE)).replace("\\", "/"),
            "sha256": manifest["files"]["locked_holdout.jsonl"], "counts": manifest["counts"]["locked_holdout"]}:
        raise ValueError("Predeclared holdout metadata differs; records are not opened")
    rows = read_policy_rows(policy_path, protocol["expected_policy_counts"], encoder)
    versions = collect_versions(training["expected_versions"])
    audit = {"status": "POLICY_INPUT_CHECK_PASS", "rows": len(rows), "counts": counts(rows),
             "model_ids": list(MODEL_IDS), "policy_sha256": expected,
             "record_identity_sha256": record_identity(rows), "encoder_sha256": encoder_hash,
             "policy_protocol_sha256": digest(PROTOCOL_PATH), "selection_script_sha256": digest(__file__),
             "versions": versions, "verified_sha256": pinned,
             "model_loaded": False, "inference_performed": False, "fit_performed": False,
             "locked_holdout_records_opened": False, "threshold_selected": False}
    return protocol, encoder, rows, audit


def _recheck(audit):
    for path, expected in audit["verified_sha256"].items():
        verify_hash(workspace_path(path), expected)
    verify_hash(__file__, audit["selection_script_sha256"])
    verify_hash(PROTOCOL_PATH, audit["policy_protocol_sha256"])


def score_policy(protocol, encoder, rows, audit):
    output = reserve_output(SESSION_ROOT / "policy" / protocol["score_output_name"], SESSION_ROOT)
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import numpy as np
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(20261015)
    tf.config.experimental.enable_op_determinism()
    x = np.zeros((len(rows), encoder["MAX_DOMAIN_LENGTH"]), dtype=np.int32)
    for index, row in enumerate(rows):
        x[index, :len(row["domain"])] = [encoder["CHAR2IDX"][char] for char in row["domain"]]
    output = reserve_output(output, SESSION_ROOT, create=True)
    write_json(output / "protocol_snapshot.json", protocol)
    write_json(output / "input_check.json", audit)
    matrix, started = {}, time.perf_counter()
    try:
        for model_id in MODEL_IDS:
            item = protocol["models"][model_id]
            verify_hash(workspace_path(item["path"]), item["sha256"])
            model = tf.keras.models.load_model(str(workspace_path(item["path"])), compile=False)
            if model.input_shape != (None, 82) or model.output_shape != (None, 1):
                raise ValueError("Unexpected model shape")
            scores = []
            print(f"SCORE POLICY: {model_id}; 0/{len(rows)}", flush=True)
            for start in range(0, len(rows), protocol["batch_size"]):
                batch = model(x[start:start + protocol["batch_size"]], training=False).numpy()
                if batch.shape != (min(protocol["batch_size"], len(rows) - start), 1):
                    raise ValueError("Unexpected score batch shape")
                scores.extend(batch[:, 0].astype(np.float64).tolist())
                if start % (protocol["batch_size"] * 16) == 0 or len(scores) == len(rows):
                    print(f"SCORE POLICY: {model_id}; {len(scores)}/{len(rows)}", flush=True)
            matrix[model_id] = validate_scores(rows, scores)
            del model
            tf.keras.backend.clear_session()
        score_file = output / "policy_scores.jsonl"
        write_jsonl(score_file, ({"record": row, "scores": {key: matrix[key][index] for key in MODEL_IDS}}
                                for index, row in enumerate(rows)))
        _recheck(audit)
        manifest = {"status": "POLICY_SCORES_SAVED_NOT_SELECTED", "created_utc": datetime.now(timezone.utc).isoformat(),
                    "rows": len(rows), "score_file_sha256": digest(score_file),
                    "record_identity_sha256": audit["record_identity_sha256"],
                    "policy_sha256": audit["policy_sha256"], "encoder_sha256": audit["encoder_sha256"],
                    "policy_protocol_sha256": audit["policy_protocol_sha256"],
                    "selection_script_sha256": audit["selection_script_sha256"],
                    "model_sha256": {key: protocol["models"][key]["sha256"] for key in MODEL_IDS},
                    "versions": audit["versions"], "comparison": ">=", "score_dtype": "float64",
                    "inference_performed": True, "fit_performed": False, "locked_holdout_records_opened": False,
                    "threshold_selected": False, "seconds": time.perf_counter() - started}
        write_json(output / "score_manifest.json", manifest)
        print(json.dumps(manifest, indent=2, allow_nan=False))
    except BaseException as error:
        write_json(output / "failure.json", {"status": "SCORE_FAILED_OR_INTERRUPTED", "error": str(error),
                                            "preserve_directory": True, "resume_supported": False})
        raise


def read_saved_scores(protocol, rows, audit):
    output = SESSION_ROOT / "policy" / protocol["score_output_name"]
    if output.resolve().parent != SESSION_ROOT.resolve() / "policy" or output.is_symlink():
        raise ValueError("Saved score directory escapes this policy session")
    if (output / "failure.json").exists():
        raise ValueError("Score directory has a failure marker; do not resume/select it")
    manifest_path = output / "score_manifest.json"
    manifest = read_json(manifest_path)
    if (manifest["status"] != "POLICY_SCORES_SAVED_NOT_SELECTED" or manifest["rows"] != len(rows)
            or manifest["model_sha256"] != {key: protocol["models"][key]["sha256"] for key in MODEL_IDS}
            or manifest["comparison"] != ">=" or manifest["score_dtype"] != "float64"
            or manifest["versions"] != audit["versions"] or manifest["inference_performed"] is not True
            or any(manifest[key] for key in ("fit_performed", "locked_holdout_records_opened", "threshold_selected"))):
        raise ValueError("Score cache is not the pinned policy run")
    for key in ("record_identity_sha256", "policy_sha256", "encoder_sha256", "policy_protocol_sha256", "selection_script_sha256"):
        if manifest[key] != audit[key]:
            raise ValueError(f"Saved score provenance mismatch: {key}")
    score_file = output / "policy_scores.jsonl"
    verify_hash(score_file, manifest["score_file_sha256"])
    matrix = {key: [] for key in MODEL_IDS}
    with score_file.open(encoding="utf-8") as stream:
        count = 0
        for index, line in enumerate(stream):
            row = json.loads(line, object_pairs_hook=_unique_object)
            if index >= len(rows) or row["record"] != rows[index] or set(row["scores"]) != set(MODEL_IDS):
                raise ValueError("Saved score order/labels/models differ from policy records")
            for model_id in MODEL_IDS:
                matrix[model_id].append(row["scores"][model_id])
            count += 1
    if count != len(rows):
        raise ValueError("Saved score row count mismatch")
    matrix = {key: validate_scores(rows, value) for key, value in matrix.items()}
    return matrix, {"score_file_sha256": digest(score_file), "score_manifest_sha256": digest(manifest_path)}


def select_policy(protocol, rows, audit):
    output = reserve_output(SESSION_ROOT / "policy" / protocol["selection_output_name"], SESSION_ROOT)
    matrix, cache_hashes = read_saved_scores(protocol, rows, audit)
    baseline = {key: metrics_at_threshold(rows, matrix[key], protocol["baseline_thresholds"][key]) for key in ("legacy", "v2")}
    results, sweeps = {}, {}
    for candidate_id in CANDIDATES:
        print(f"SELECT POLICY: {candidate_id}; exact counts, no sample weights", flush=True)
        results[candidate_id], sweeps[candidate_id] = sweep_thresholds(rows, matrix[candidate_id], baseline["legacy"], baseline["v2"])
    winner = select_winner(results)
    _recheck(audit)
    score_root = SESSION_ROOT / "policy" / protocol["score_output_name"]
    verify_hash(score_root / "policy_scores.jsonl", cache_hashes["score_file_sha256"])
    verify_hash(score_root / "score_manifest.json", cache_hashes["score_manifest_sha256"])
    output = reserve_output(output, SESSION_ROOT, create=True)
    write_json(output / "protocol_snapshot.json", protocol)
    write_json(output / "baseline_metrics.json", baseline)
    for candidate_id in CANDIDATES:
        write_jsonl(output / f"{candidate_id}_threshold_sweep.jsonl", sweeps[candidate_id])
    paired = {}
    for candidate_id, best in results.items():
        if best is not None:
            paired[candidate_id] = {key: paired_counts(rows, matrix[key], matrix[candidate_id],
                                     protocol["baseline_thresholds"][key], best["threshold"]) for key in ("legacy", "v2")}
    write_json(output / "paired_comparisons.json", paired)
    summary = {"status": "POLICY_WINNER_SELECTED_HOLDOUT_LOCKED" if winner else "NO_ELIGIBLE_CANDIDATE",
               "completed_utc": datetime.now(timezone.utc).isoformat(), "baselines": baseline,
               "candidates": results, "winner": winner, "fit_performed": False,
               "locked_holdout_records_opened": False, "deployed": False,
               "policy_protocol_sha256": audit["policy_protocol_sha256"], **cache_hashes,
               "no_eligible_action": "STOP; do not relax gates, retrain on policy, or open holdout",
               "limitations": protocol["limitations"]}
    if winner:
        selected_threshold = json.loads(json.dumps(winner["threshold"], allow_nan=False))
        if selected_threshold.hex() != winner["threshold_hex"]:
            raise RuntimeError("Threshold float64 JSON round-trip failed")
        recounted = metrics_at_threshold(rows, matrix[winner["candidate_id"]], selected_threshold)
        if recounted != winner["metrics"] or not gate_results(recounted, baseline["legacy"], baseline["v2"])["eligible"]:
            raise RuntimeError("Winner direct recount failed")
        model = protocol["models"][winner["candidate_id"]]
        freeze = {"status": "FROZEN_POLICY_WINNER_PENDING_HOLDOUT", "candidate_id": winner["candidate_id"],
                  "checkpoint_path": model["path"], "checkpoint_sha256": model["sha256"],
                  "encoder_sha256": audit["encoder_sha256"], "encoder_source": protocol["encoder_source"],
                  "encoder_source_sha256": protocol["encoder_source_sha256"],
                  "threshold": selected_threshold, "threshold_hex": selected_threshold.hex(),
                  "comparison": ">=", "score_dtype": "float64", "threshold_dtype": "float64",
                  "selection_script_sha256": audit["selection_script_sha256"],
                  "policy_protocol_sha256": audit["policy_protocol_sha256"],
                  "policy_sha256": audit["policy_sha256"], "training_protocol_sha256": protocol["training_protocol_sha256"],
                  "source_and_metadata_sha256": audit["verified_sha256"],
                  "predeclared_holdout": protocol["holdout_metadata"],
                  "policy_cohorts": protocol["expected_policy_counts"],
                  "frozen_utc": datetime.now(timezone.utc).isoformat(), "holdout_evaluated": False,
                  "deployed": False, "limitations": protocol["limitations"]}
        write_json(output / "winner_freeze.json", freeze)
        summary["winner_freeze_sha256"] = digest(output / "winner_freeze.json")
    write_json(output / "selection_summary.json", summary)
    print(json.dumps({"status": summary["status"], "winner": winner,
                      "candidate_eligible": {key: value is not None for key, value in results.items()},
                      "output_directory": str(output), "holdout_evaluated": False}, indent=2, allow_nan=False))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--score-policy", action="store_true")
    mode.add_argument("--select-policy", action="store_true")
    args = parser.parse_args(argv)
    protocol, encoder, rows, audit = check_inputs()
    if args.check_only:
        brief = {key: value for key, value in audit.items() if key != "verified_sha256"}
        brief["verified_artifact_count"] = len(audit["verified_sha256"])
        brief["fp_budget"] = len([row for row in rows if row["label"] == 0]) // 100
        brief["score_output_exists"] = (SESSION_ROOT / "policy" / protocol["score_output_name"]).exists()
        brief["selection_output_exists"] = (SESSION_ROOT / "policy" / protocol["selection_output_name"]).exists()
        print(json.dumps(brief, indent=2, allow_nan=False))
    elif args.score_policy:
        score_policy(protocol, encoder, rows, audit)
    else:
        select_policy(protocol, rows, audit)


if __name__ == "__main__":
    main()
