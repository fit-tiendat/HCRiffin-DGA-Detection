"""Check metadata, or explicitly evaluate ONLY the frozen V3 winner once.

No training, threshold/candidate selection, deployment or network access.
--check-only NEVER opens or hashes the holdout JSONL and imports no ML runtime.
NumPy/TensorFlow are imported only in infer_scores after --evaluate-holdout.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import time

SESSION_ROOT = Path(__file__).resolve().parent
WORKSPACE = SESSION_ROOT.parents[2]
PROTOCOL_PATH = SESSION_ROOT / "holdout_protocol_v3.json"
SOURCE_VARIANTS = {
    "alureon": (1, "character", "bader_dnschanger"),
    "cryptolocker": (1, "character", "pchaigno_cryptolocker_advanced"),
    "gozi_gpl": (1, "dictionary", "bader_gozi_gpl"),
    "gozi_luther": (1, "dictionary", "bader_gozi_luther"),
    "gozi_rfc4343": (1, "dictionary", "bader_gozi_rfc4343"),
    "suppobox_1": (1, "dictionary", "bader_suppobox_1"),
    "suppobox_2": (1, "dictionary", "bader_suppobox_2"),
    "suppobox_3": (1, "dictionary", "bader_suppobox_3"),
    "tranco": (0, "non_dga_proxy", "tranco_8PXYV"),
}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def verify_hash(path, expected):
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("Expected a lowercase SHA-256")
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return actual


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream, object_pairs_hook=unique_object)


def workspace_path(relative):
    relative = Path(relative)
    if relative.is_absolute():
        raise ValueError("Expected a workspace-relative path")
    result = (WORKSPACE / relative).resolve()
    if not result.is_relative_to(WORKSPACE.resolve()):
        raise ValueError("Input path escapes workspace")
    return result


def reserve_output(path, create=False):
    path = Path(path)
    root = SESSION_ROOT.resolve() / "holdout"
    if root.is_symlink() or root.resolve() != root:
        raise ValueError("Holdout output parent must not redirect")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite/resume: {path}")
    resolved = path.resolve()
    if resolved.parent != root:
        raise ValueError("Output must be a direct child of session/holdout")
    marker = root / "winner-holdout-opened.json"
    if marker.exists() or marker.is_symlink():
        raise FileExistsError("Holdout access was already committed; automatic retry is forbidden")
    if create:
        root.mkdir(exist_ok=True)
        resolved.mkdir(exist_ok=False)
    return resolved


def validate_protocol(protocol):
    fixed = {
        "session_id": "v3-learning-20261013-01",
        "status": "FROZEN_WINNER_HOLDOUT_PREPARATION", "split": "locked_holdout",
        "winner_only": True, "no_fit": True, "no_threshold_selection": True,
        "deployment_allowed": False, "check_only_opens_holdout": False,
        "single_access_attempt": True, "comparison": ">=",
        "score_dtype": "float64", "threshold_dtype": "float64",
        "device": "CPU", "batch_size": 128, "seed": 20261015,
        "intra_op_threads": 4, "inter_op_threads": 2,
    }
    if any(type(protocol.get(key)) is not type(value) or protocol[key] != value for key, value in fixed.items()):
        raise ValueError("Holdout rules differ from the approved frozen-winner evaluation")
    name = protocol.get("holdout_output_name")
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name) or name in (".", ".."):
        raise ValueError("Invalid new holdout output directory name")
    if set(protocol.get("expected_negative_rank_counts", {})) != {str(i) for i in range(1, 6)}:
        raise ValueError("All five predeclared negative rank bands are required")
    bands = protocol["expected_negative_rank_counts"]
    if any(type(value) is not int or value < 1 for value in bands.values()):
        raise ValueError("Invalid predeclared rank-band counts")
    winner = protocol.get("pinned_winner", {})
    threshold = winner.get("threshold")
    if (type(threshold) is not float or not math.isfinite(threshold)
            or not 0 <= threshold <= math.nextafter(1.0, math.inf)
            or threshold.hex() != winner.get("threshold_hex")):
        raise ValueError("Frozen threshold must retain its exact float64/hex value")
    if not protocol.get("limitations") or not isinstance(protocol.get("pinned_artifacts"), list):
        raise ValueError("Missing provenance or limitations")


def verify_frozen_contract(protocol, freeze, summary, policy_protocol, manifest, checksums):
    validate_protocol(protocol)
    if freeze.get("status") != "FROZEN_POLICY_WINNER_PENDING_HOLDOUT" or any(
            freeze.get(key) is not False for key in ("holdout_evaluated", "deployed")):
        raise ValueError("Expected the unevaluated, undeployed frozen winner")
    if summary.get("status") != "POLICY_WINNER_SELECTED_HOLDOUT_LOCKED" or any(
            summary.get(key) is not False for key in ("fit_performed", "locked_holdout_records_opened", "deployed")):
        raise ValueError("Expected a successful policy selection only")
    if summary.get("winner_freeze_sha256") != protocol["winner_freeze_sha256"]:
        raise ValueError("Selection summary pins a different freeze")
    winner = summary.get("winner") or {}
    pinned = protocol["pinned_winner"]
    if any(freeze.get(key) != value for key, value in pinned.items()):
        raise ValueError("Winner checkpoint/encoder/threshold differs from the holdout protocol")
    if (winner.get("candidate_id") != pinned["candidate_id"]
            or winner.get("threshold") != pinned["threshold"]
            or winner.get("threshold_hex") != pinned["threshold_hex"]
            or winner.get("metrics", {}).get("threshold") != pinned["threshold"]
            or freeze["threshold"].hex() != pinned["threshold_hex"]
            or summary.get("candidates", {}).get(pinned["candidate_id"]) != {
                key: winner[key] for key in ("threshold", "threshold_hex", "metrics", "gates")}):
        raise ValueError("Policy result and frozen winner differ")
    if any(winner.get("gates", {}).get(key) is not True for key in (
            "fpr", "character", "dictionary_micro", "dictionary_macro", "eligible")):
        raise ValueError("Policy winner did not meet all declared gates")
    for key, expected in (("comparison", ">="), ("score_dtype", "float64"), ("threshold_dtype", "float64")):
        if freeze.get(key) != expected or policy_protocol.get(key) != expected:
            raise ValueError("Frozen numerical comparison changed")
    if (freeze.get("selection_script_sha256") != protocol["helper_sha256"]
            or policy_protocol.get("selection_script_sha256") != protocol["helper_sha256"]
            or freeze.get("policy_protocol_sha256") != protocol["policy_protocol_sha256"]
            or summary.get("policy_protocol_sha256") != protocol["policy_protocol_sha256"]
            or freeze.get("training_protocol_sha256") != protocol["training_protocol_sha256"]):
        raise ValueError("Frozen code/protocol provenance changed")
    metadata = protocol["holdout_metadata"]
    if (metadata != freeze.get("predeclared_holdout") or metadata != policy_protocol.get("holdout_metadata")
            or manifest.get("counts", {}).get("locked_holdout") != metadata["counts"]
            or manifest.get("files", {}).get("locked_holdout.jsonl") != metadata["sha256"]
            or checksums.get("locked_holdout.jsonl") != metadata["sha256"]):
        raise ValueError("Predeclared holdout metadata changed")
    if (workspace_path(metadata["path"]) != workspace_path(protocol["manifest_path"]).parent / "locked_holdout.jsonl"
            or sum(protocol["expected_negative_rank_counts"].values()) != metadata["counts"]["labels"]["0"]):
        raise ValueError("Holdout path or rank-band total differs")
    model = policy_protocol.get("models", {}).get(pinned["candidate_id"], {})
    if model.get("path") != pinned["checkpoint_path"] or model.get("sha256") != pinned["checkpoint_sha256"]:
        raise ValueError("Frozen checkpoint is not the selected policy model")
    available = {item["path"]: item["sha256"] for item in protocol["pinned_artifacts"]}
    if any(available.get(path) != value for path, value in freeze["source_and_metadata_sha256"].items()):
        raise ValueError("Frozen source/artifact provenance is incomplete")


def metadata_hash(path, expected, holdout_path):
    path = Path(path).resolve()
    holdout = Path(holdout_path).resolve()
    if path == holdout or (path.exists() and holdout.exists() and path.samefile(holdout)):
        raise ValueError("Check-only must never open or hash holdout records")
    return verify_hash(path, expected)


def check_inputs():
    protocol = read_json(PROTOCOL_PATH)
    validate_protocol(protocol)
    holdout_path = workspace_path(protocol["holdout_metadata"]["path"])
    if holdout_path.name != "locked_holdout.jsonl" or not holdout_path.is_file():
        raise ValueError("Expected an existing locked_holdout.jsonl path")
    verified = {}
    own_hash = metadata_hash(__file__, protocol["evaluator_sha256"], holdout_path)
    helper_path = workspace_path(protocol["helper_path"])
    if helper_path != SESSION_ROOT.resolve() / "select_policy_v3.py":
        raise ValueError("Expected the pinned sibling metrics helper")
    metadata_hash(helper_path, protocol["helper_sha256"], holdout_path)
    pairs = [(protocol[key + "_path"], protocol[key + "_sha256"]) for key in (
        "winner_freeze", "selection_summary", "policy_protocol", "manifest", "checksums", "training_protocol")]
    pairs.extend((item["path"], item["sha256"]) for item in protocol["pinned_artifacts"])
    for relative, expected in pairs:
        actual = metadata_hash(workspace_path(relative), expected, holdout_path)
        if relative in verified and verified[relative] != actual:
            raise ValueError("Conflicting pinned hashes")
        verified[relative] = actual
    freeze, summary = read_json(workspace_path(protocol["winner_freeze_path"])), read_json(workspace_path(protocol["selection_summary_path"]))
    policy_protocol = read_json(workspace_path(protocol["policy_protocol_path"]))
    manifest, checksums = read_json(workspace_path(protocol["manifest_path"])), read_json(workspace_path(protocol["checksums_path"]))
    verify_frozen_contract(protocol, freeze, summary, policy_protocol, manifest, checksums)
    spec = importlib.util.spec_from_file_location("v3_frozen_holdout_helpers", helper_path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load pinned standard-library helpers")
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    encoder = helpers.extract_encoder(workspace_path(freeze["encoder_source"]))
    constants = {key: encoder[key] for key in ("CHAR2IDX", "MAX_DOMAIN_LENGTH")}
    encoder_hash = hashlib.sha256(json.dumps(constants, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if encoder_hash != freeze["encoder_sha256"] or encoder != manifest["encoder"]:
        raise ValueError("Frozen encoder contract changed")
    versions = helpers.collect_versions(protocol["expected_versions"])
    output = reserve_output(SESSION_ROOT / "holdout" / protocol["holdout_output_name"])
    audit = {"status": "HOLDOUT_METADATA_CHECK_PASS", "candidate_id": freeze["candidate_id"],
             "threshold": freeze["threshold"], "threshold_hex": freeze["threshold_hex"],
             "holdout_path": str(holdout_path), "holdout_sha256_expected": protocol["holdout_metadata"]["sha256"],
             "holdout_rows_expected": protocol["holdout_metadata"]["counts"]["rows"],
             "verified_sha256": verified, "protocol_sha256": digest(PROTOCOL_PATH),
             "evaluator_sha256": own_hash, "helper_sha256": protocol["helper_sha256"], "versions": versions,
             "output_directory": str(output), "holdout_records_opened": False, "holdout_file_hashed": False,
             "model_loaded": False, "inference_performed": False, "fit_performed": False,
             "threshold_selected": False, "deployed": False}
    recheck_inputs(protocol, audit)
    return protocol, freeze, encoder, helpers, audit


def recheck_inputs(protocol, audit):
    holdout = workspace_path(protocol["holdout_metadata"]["path"])
    metadata_hash(PROTOCOL_PATH, audit["protocol_sha256"], holdout)
    metadata_hash(__file__, audit["evaluator_sha256"], holdout)
    metadata_hash(workspace_path(protocol["helper_path"]), protocol["helper_sha256"], holdout)
    for relative, expected in audit["verified_sha256"].items():
        metadata_hash(workspace_path(relative), expected, holdout)


def read_holdout_rows(path, expected_counts, encoder, expected_rank_counts):
    path = Path(path)
    if path.name != "locked_holdout.jsonl":
        raise ValueError("Refusing to open a non-holdout split")
    rows, seen, groups, ranks = [], set(), {}, Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                raise ValueError("Blank holdout JSONL record")
            row = json.loads(line, object_pairs_hook=unique_object)
            if not isinstance(row, dict) or row.get("split") != "locked_holdout":
                raise ValueError("Holdout record has the wrong role")
            domain = row.get("domain")
            if (not isinstance(domain, str) or not domain or "." not in domain
                    or domain != domain.strip().lower().rstrip(".")
                    or len(domain) > encoder["MAX_DOMAIN_LENGTH"]
                    or any(char not in encoder["CHAR2IDX"] for char in domain)
                    or any(not part for part in domain.split("."))):
                raise ValueError("Invalid holdout domain/encoder")
            if domain in seen:
                raise ValueError("Duplicate holdout domain")
            seen.add(domain)
            family = row.get("family")
            if (not isinstance(family, str) or family not in SOURCE_VARIANTS or type(row.get("label")) is not int
                    or (row["label"], row.get("kind"), row.get("source_id")) != SOURCE_VARIANTS[family]):
                raise ValueError("Holdout family/kind/label/source mismatch")
            group = row.get("generation_group_id")
            if row["label"] == 1:
                if row.get("origin") != "new_generation" or not isinstance(group, str) or not group:
                    raise ValueError("Holdout positives must be fresh known generation groups")
                if "rank_band" in row:
                    raise ValueError("Positive record has a negative rank band")
                previous = groups.setdefault(group, (family, row["kind"]))
                if previous != (family, row["kind"]):
                    raise ValueError("Generation group has conflicting variants")
            else:
                rank, band = row.get("rank"), row.get("rank_band")
                reg = row.get("registrable_domain")
                if (row.get("origin") != "new_proxy_snapshot" or group is not None
                        or type(rank) is not int or not 1 <= rank <= 1000000
                        or type(band) is not int or band != (rank - 1) // 200000 + 1
                        or row.get("collection_id") != "tranco:8PXYV"
                        or not isinstance(reg, str) or not reg
                        or row.get("collection_group_id") != "registered:" + reg):
                    raise ValueError("Invalid pinned Tranco snapshot/rank metadata")
                ranks[str(band)] += 1
            rows.append(row)
    actual = {"rows": len(rows), "labels": dict(Counter(str(row["label"]) for row in rows)),
              **{name: dict(Counter(row[field] for row in rows)) for name, field in (
                  ("kinds", "kind"), ("families", "family"), ("origins", "origin"))},
              "known_generation_groups": len(groups)}
    if actual != expected_counts or dict(ranks) != expected_rank_counts:
        raise ValueError("Holdout cohort counts/groups/rank bands differ from pinned metadata")
    return rows


def infer_scores(rows, freeze, encoder, protocol):
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import numpy as np
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(protocol["intra_op_threads"])
    tf.config.threading.set_inter_op_parallelism_threads(protocol["inter_op_threads"])
    tf.keras.utils.set_random_seed(protocol["seed"])
    tf.config.experimental.enable_op_determinism()
    x = np.zeros((len(rows), encoder["MAX_DOMAIN_LENGTH"]), dtype=np.int32)
    for index, row in enumerate(rows):
        x[index, :len(row["domain"])] = [encoder["CHAR2IDX"][char] for char in row["domain"]]
    model = tf.keras.models.load_model(str(workspace_path(freeze["checkpoint_path"])), compile=False)
    try:
        if model.input_shape != (None, 82) or model.output_shape != (None, 1):
            raise ValueError("Unexpected frozen model shape")
        scores = []
        print(f"SCORE HOLDOUT: {freeze['candidate_id']}; 0/{len(rows)}", flush=True)
        for start in range(0, len(rows), protocol["batch_size"]):
            batch = model(x[start:start + protocol["batch_size"]], training=False).numpy()
            if batch.shape != (min(protocol["batch_size"], len(rows) - start), 1):
                raise ValueError("Unexpected holdout score shape")
            scores.extend(batch[:, 0].astype(np.float64).tolist())
            if start % (protocol["batch_size"] * 16) == 0 or len(scores) == len(rows):
                print(f"SCORE HOLDOUT: {freeze['candidate_id']}; {len(scores)}/{len(rows)}", flush=True)
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in scores):
            raise ValueError("Invalid holdout scores")
        return scores
    finally:
        del model
        tf.keras.backend.clear_session()


def evaluate_holdout(protocol, freeze, encoder, helpers, audit):
    output = reserve_output(SESSION_ROOT / "holdout" / protocol["holdout_output_name"])
    recheck_inputs(protocol, audit)
    output = reserve_output(output, create=True)
    marker = output.parent / "winner-holdout-opened.json"
    access_committed = False
    hash_attempted, hash_verified, records_opened, inference_attempted = False, False, False, False
    started = time.perf_counter()
    try:
        helpers.write_json(output / "protocol_snapshot.json", protocol)
        helpers.write_json(output / "freeze_snapshot.json", freeze)
        helpers.write_json(output / "input_check.json", audit)
        helpers.write_json(marker, {"status": "HOLDOUT_ACCESS_COMMITTED_NO_AUTOMATIC_RETRY",
            "committed_utc": datetime.now(timezone.utc).isoformat(), "candidate_id": freeze["candidate_id"],
            "winner_freeze_sha256": protocol["winner_freeze_sha256"],
            "threshold": freeze["threshold"], "threshold_hex": freeze["threshold_hex"],
            "output_directory": str(output), "automatic_retry_allowed": False})
        access_committed = True
        holdout_path = workspace_path(protocol["holdout_metadata"]["path"])
        hash_attempted = True
        verify_hash(holdout_path, protocol["holdout_metadata"]["sha256"])
        hash_verified = True
        records_opened = True
        rows = read_holdout_rows(holdout_path, protocol["holdout_metadata"]["counts"], encoder,
                                 protocol["expected_negative_rank_counts"])
        verify_hash(holdout_path, protocol["holdout_metadata"]["sha256"])
        recheck_inputs(protocol, audit)
        inference_attempted = True
        scores = helpers.validate_scores(rows, infer_scores(rows, freeze, encoder, protocol))
        threshold = freeze["threshold"]
        if threshold.hex() != protocol["pinned_winner"]["threshold_hex"]:
            raise ValueError("Frozen threshold changed")
        metrics = helpers.metrics_at_threshold(rows, scores, threshold)
        recheck_inputs(protocol, audit)
        verify_hash(holdout_path, protocol["holdout_metadata"]["sha256"])
        helpers.write_jsonl(output / "holdout_scores.jsonl", ({"record": row, "score": score,
            "prediction": int(score >= threshold)} for row, score in zip(rows, scores, strict=True)))
        helpers.write_json(output / "holdout_metrics.json", metrics)
        result = {"status": "HOLDOUT_EVALUATION_COMPLETED_FROZEN_WINNER",
            "completed_utc": datetime.now(timezone.utc).isoformat(), "candidate_id": freeze["candidate_id"],
            "checkpoint_sha256": freeze["checkpoint_sha256"], "encoder_sha256": freeze["encoder_sha256"],
            "threshold": threshold, "threshold_hex": threshold.hex(), "comparison": ">=",
            "score_dtype": "float64", "threshold_dtype": "float64", "rows": len(rows), "metrics": metrics,
            "fpr_point_estimate_le_one_percent": metrics["non_dga_proxy"]["false_positive"] * 100 <= metrics["non_dga_proxy"]["support"],
            "policy_recall_gates_applied_to_holdout": False,
            "baseline_models_scored_on_holdout": False, "winner_freeze_sha256": protocol["winner_freeze_sha256"],
            "holdout_sha256": protocol["holdout_metadata"]["sha256"], "record_identity_sha256": helpers.record_identity(rows),
            "protocol_sha256": audit["protocol_sha256"], "evaluator_sha256": audit["evaluator_sha256"],
            "helper_sha256": audit["helper_sha256"], "versions": audit["versions"],
            "holdout_access_committed": True, "holdout_records_opened": True, "inference_performed": True,
            "fit_performed": False, "threshold_selected": False, "candidate_selected": False, "deployed": False,
            "seconds": time.perf_counter() - started, "limitations": protocol["limitations"],
            "artifact_sha256": {path.name: digest(path) for path in sorted(output.iterdir()) if path.is_file()},
            "access_marker_sha256": digest(marker)}
        helpers.write_json(output / "evaluation_summary.json", result)
        print(json.dumps({"status": result["status"], "candidate_id": result["candidate_id"],
            "threshold": threshold, "rows": len(rows), "metrics": metrics,
            "fpr_point_estimate_le_one_percent": result["fpr_point_estimate_le_one_percent"],
            "output_directory": str(output), "fit_performed": False, "threshold_selected": False,
            "deployed": False}, indent=2, allow_nan=False))
        return result
    except BaseException as error:
        helpers.write_json(output / "failure.json", {"status": "HOLDOUT_EVALUATION_FAILED_OR_INTERRUPTED",
            "error": str(error), "failed_utc": datetime.now(timezone.utc).isoformat(),
            "holdout_access_committed": access_committed, "access_marker_present": marker.exists(),
            "holdout_hash_attempted": hash_attempted, "holdout_hash_verified": hash_verified,
            "holdout_records_opened_or_attempted": records_opened, "inference_attempted": inference_attempted,
            "preserve_directory": True, "automatic_retry_allowed": False,
            "instruction": "Preserve all files; no retuning or automatic retry after holdout access."})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--evaluate-holdout", action="store_true")
    args = parser.parse_args(argv)
    protocol, freeze, encoder, helpers, audit = check_inputs()
    if args.check_only:
        brief = {key: value for key, value in audit.items() if key != "verified_sha256"}
        brief["verified_artifact_map_entries"] = len(audit["verified_sha256"])
        print(json.dumps(brief, indent=2, allow_nan=False))
        return brief
    return evaluate_holdout(protocol, freeze, encoder, helpers, audit)


if __name__ == "__main__":
    main()
