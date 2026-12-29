"""V3 learning session: check inputs or explicitly fine-tune ONE candidate offline.

Importing this module and --check-only use the Python standard library only.
Only --train imports TensorFlow/NumPy. No policy-validation or holdout records
are opened. No DNS, HTTP, subprocess, deployment, resume, or threshold selection.
"""

import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import shutil
import sys
import time

SESSION_ROOT = Path(__file__).resolve().parent
WORKSPACE = SESSION_ROOT.parents[2]
PROTOCOL_PATH = SESSION_ROOT / "training_protocol_v3.json"
LEARNING_SPLITS = ("train", "dev")
KINDS = ("non_dga_proxy", "character", "dictionary")
CANDIDATE_IDS = ("original_control", "original_balanced_kinds", "v2_balanced_kinds")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def write_new_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def workspace_path(relative):
    relative = Path(relative)
    if relative.is_absolute():
        raise ValueError("Protocol paths must be workspace-relative")
    path = (WORKSPACE / relative).resolve()
    if not path.is_relative_to(WORKSPACE.resolve()):
        raise ValueError("Path escapes workspace")
    return path


def verify_hash(path, expected):
    actual = digest(path)
    if actual != expected.lower():
        raise ValueError(f"SHA-256 mismatch: {path}")
    return actual


def extract_encoder(path):
    """Read literal constants through AST; never execute production services."""
    wanted = {"CHAR2IDX", "MAX_DOMAIN_LENGTH", "SCORE_THRESHOLD"}
    found = {}
    tree = ast.parse(Path(path).read_text(encoding="utf-8-sig"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    if target.id in found:
                        raise ValueError(f"Duplicate encoder constant: {target.id}")
                    found[target.id] = ast.literal_eval(node.value)
    if set(found) != wanted:
        raise ValueError("Missing literal encoder constants")
    if found["MAX_DOMAIN_LENGTH"] != 82 or found["CHAR2IDX"].get("-") != 0:
        raise ValueError("Unexpected legacy encoder contract")
    return found


def validate_record(row, split, encoder):
    if split not in LEARNING_SPLITS or row.get("split") != split:
        raise ValueError("Only correctly marked train/dev records are permitted")
    label, kind = row.get("label"), row.get("kind")
    if type(label) is not int or label not in (0, 1) or kind not in KINDS:
        raise ValueError("Invalid label or kind")
    if (label == 0) != (kind == "non_dga_proxy"):
        raise ValueError("Label/kind mismatch")
    family = row.get("family")
    if not isinstance(family, str) or not family or family != family.strip():
        raise ValueError("Invalid family")
    domain = row.get("domain")
    if (not isinstance(domain, str) or not domain or "." not in domain
            or domain != domain.strip().lower().rstrip(".")
            or len(domain) > encoder["MAX_DOMAIN_LENGTH"]
            or any(char not in encoder["CHAR2IDX"] for char in domain)):
        raise ValueError("Domain is incompatible with the frozen encoder")
    origin = row.get("origin")
    fresh_origin = "new_proxy_snapshot" if label == 0 else "new_generation"
    permitted = {fresh_origin}
    if split == "train":
        permitted.add("historical_train_replay")
    if origin not in permitted:
        raise ValueError("Invalid origin or replay outside train")
    # Discard large generation payloads after validation to reduce memory use.
    keys = ("domain", "label", "kind", "family", "origin", "split",
            "registrable_domain", "host_without_psl_suffix",
            "generation_group_id", "collection_group_id")
    return {key: row[key] for key in keys if key in row}


def record_counts(rows):
    return {"rows": len(rows),
            "labels": dict(Counter(str(row["label"]) for row in rows)),
            **{key: dict(Counter(row[field] for row in rows))
               for key, field in (("kinds", "kind"), ("families", "family"),
                                  ("origins", "origin"))}}


def load_learning_split(path, split, expected_counts, encoder):
    path = Path(path)
    if split not in LEARNING_SPLITS or path.name != f"{split}.jsonl":
        raise ValueError("Refusing to open a non-learning split")
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"Blank JSONL record at line {line_number}")
            row = validate_record(json.loads(line), split, encoder)
            if row["domain"] in seen:
                raise ValueError(f"Duplicate domain in {split}")
            seen.add(row["domain"])
            rows.append(row)
    if not rows:
        raise ValueError("Empty learning split")
    counts = record_counts(rows)
    if any(counts[key] != expected_counts[key] for key in counts):
        raise ValueError(f"Counts differ from pinned manifest: {split}")
    return rows


def verify_train_dev_separation(records):
    for field in ("domain", "registrable_domain", "host_without_psl_suffix",
                  "generation_group_id", "collection_group_id"):
        groups = [{row.get(field) for row in records[split] if row.get(field)}
                  for split in LEARNING_SPLITS]
        if groups[0].intersection(groups[1]):
            raise ValueError(f"Train/dev overlap in {field}")
    # This additional check preserves the old final-suffix hostname grouping.
    hosts = [{row["domain"].rsplit(".", 1)[0] for row in records[split]}
             for split in LEARNING_SPLITS]
    if hosts[0].intersection(hosts[1]):
        raise ValueError("Train/dev overlap in hostname without final suffix")


def build_sample_weights(rows, recipe):
    if recipe not in ("v2_variant_control", "balanced_kinds"):
        raise ValueError("Unknown weighting recipe")
    if not rows:
        raise ValueError("Cannot weight an empty split")
    counts = Counter()
    family_kind = {}
    for row in rows:
        kind, family, label = row["kind"], row["family"], row["label"]
        if kind not in KINDS or type(label) is not int or label not in (0, 1):
            raise ValueError("Invalid weighted record")
        if (label == 0) != (kind == "non_dga_proxy"):
            raise ValueError("Label/kind mismatch")
        if not isinstance(family, str) or not family:
            raise ValueError("Invalid family")
        if family in family_kind and family_kind[family] != kind:
            raise ValueError("Family assigned to conflicting kinds")
        family_kind[family] = kind
        counts[(kind, family)] += 1
    by_kind = {kind: sorted(key for key in counts if key[0] == kind) for kind in KINDS}
    if any(not keys for keys in by_kind.values()):
        raise ValueError("All three kinds must be present")
    masses = {key: 0.5 / len(by_kind["non_dga_proxy"])
              for key in by_kind["non_dga_proxy"]}
    if recipe == "v2_variant_control":
        positives = by_kind["character"] + by_kind["dictionary"]
        masses.update({key: 0.5 / len(positives) for key in positives})
    else:
        for kind in ("character", "dictionary"):
            masses.update({key: 0.25 / len(by_kind[kind]) for key in by_kind[kind]})
    # BCE divides its weighted sum by the number of rows, NOT sum(weights).
    # Mean-one weights make the aggregate family/kind loss masses explicit.
    weights = [len(rows) * masses[(row["kind"], row["family"])]
               / counts[(row["kind"], row["family"])] for row in rows]
    if not math.isclose(math.fsum(weights), len(rows), rel_tol=1e-12):
        raise ValueError("Sample weights do not have mean one")
    return weights


def summarize_weight_mass(rows, weights):
    if not rows or len(rows) != len(weights):
        raise ValueError("Weight/record length mismatch")
    kind_sums, family_sums = defaultdict(float), defaultdict(float)
    for row, weight in zip(rows, weights):
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Sample weights must be positive and finite")
        kind_sums[row["kind"]] += weight
        family_sums[row["family"]] += weight
    return {"mean": math.fsum(weights) / len(rows),
            "kinds": {key: value / len(rows) for key, value in sorted(kind_sums.items())},
            "families": {key: value / len(rows) for key, value in sorted(family_sums.items())}}


def validate_output_dir(path, session_root):
    path, session_root = Path(path), Path(session_root).resolve()
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite/resume: {path}")
    resolved = path.resolve()
    if resolved.parent != session_root / "runs":
        raise ValueError("Run must be a direct child of this session's runs folder")
    return resolved


def validate_protocol(protocol):
    training = protocol["training"]
    frozen = {"epochs_max": 15, "batch_size": 128, "patience": 3,
              "seed": 20261015, "optimizer": "Adam", "loss": "binary_crossentropy",
              "monitor": "val_loss", "min_delta": 0.0, "device": "CPU",
              "dev_recipe": "balanced_kinds", "shuffle_train": True,
              "from_logits": False, "fine_tuning": "all_layers",
              "initial_optimizer_state_reused": False,
              "deterministic_ops_requested": True, "intra_op_threads": 4,
              "inter_op_threads": 2, "checkpoint_tie_break": "earliest_epoch",
              "dev_kind_mass": {"non_dga_proxy": 0.5, "character": 0.25, "dictionary": 0.25}}
    if any(training.get(key) != value for key, value in frozen.items()):
        raise ValueError("Training settings differ from this approved session")
    expected = {
        "original_control": ("legacy", 0.0001, "v2_variant_control"),
        "original_balanced_kinds": ("legacy", 0.0001, "balanced_kinds"),
        "v2_balanced_kinds": ("v2", 0.00005, "balanced_kinds"),
    }
    candidates = protocol["candidates"]
    if len(candidates) != 3 or {item["id"] for item in candidates} != set(expected):
        raise ValueError("Expected exactly the three approved candidates")
    for item in candidates:
        if (item["initialization"], item["learning_rate"], item["train_recipe"]) != expected[item["id"]]:
            raise ValueError("Candidate settings differ from this approved session")
        masses = {"non_dga_proxy": 0.5, "character": 0.25, "dictionary": 0.25}
        if item["id"] == "original_control":
            masses.update(character=0.1, dictionary=0.4)
        if item["expected_train_kind_mass"] != masses:
            raise ValueError("Expected candidate loss masses differ from the approved recipe")
    if protocol["baseline_thresholds"] != {"legacy": 0.5, "v2": 0.9293439388275148}:
        raise ValueError("Baseline thresholds differ from the frozen reference values")
    if protocol["v3_threshold"] is not None or protocol["deployment_allowed"] is not False:
        raise ValueError("V3 threshold must remain unset; deployment is disallowed")


def collect_versions(expected):
    versions = {"python": platform.python_version(),
                **{name: importlib.metadata.version(name)
                   for name in ("tensorflow", "keras", "numpy", "h5py")}}
    if versions != expected:
        raise ValueError(f"Environment differs from the verified versions: {versions}")
    return versions


def check_inputs(protocol_path=PROTOCOL_PATH):
    protocol = read_json(protocol_path)
    validate_protocol(protocol)
    verify_hash(Path(__file__), protocol["trainer_sha256"])
    pinned = {}
    for item in protocol["pinned_artifacts"]:
        pinned[item["path"]] = verify_hash(workspace_path(item["path"]), item["sha256"])
    for item in protocol["initializations"].values():
        pinned[item["path"]] = verify_hash(workspace_path(item["path"]), item["sha256"])
    data_dir = workspace_path(protocol["data_directory"])
    manifest = read_json(data_dir / "manifest.json")
    checksums = read_json(data_dir / "checksums.json")
    if (manifest["status"] != "READY_FOR_TRAINING_REVIEW" or manifest["issues"]
            or manifest["training_started"] is not False
            or manifest["inference_performed"] is not False):
        raise ValueError("Dataset preparation status is unexpected")
    encoder = extract_encoder(workspace_path(protocol["encoder_source"]))
    if encoder != manifest["encoder"]:
        raise ValueError("Encoder constants differ from dataset manifest")
    verification = read_json(workspace_path(protocol["data_verification_report"]))
    if verification["status"] != "PASS" or verification["manifest_sha256"] != digest(data_dir / "manifest.json"):
        raise ValueError("Independent data verification does not match this dataset")
    bundle = read_json(workspace_path(protocol["v2_bundle"]))
    if (bundle["model_sha256"] != protocol["initializations"]["v2"]["sha256"]
            or bundle["encoder"] != encoder
            or bundle["threshold"] != protocol["baseline_thresholds"]["v2"]):
        raise ValueError("Selected V2 bundle differs from the frozen baseline")
    sources = workspace_path(protocol["source_directory"])
    if Path(manifest["source_directory"]).resolve() != sources:
        raise ValueError("Unexpected source directory")
    source_manifest = sources / "source_manifest.json"
    pinned[str(source_manifest.relative_to(WORKSPACE))] = verify_hash(
        source_manifest, manifest["source_manifest_sha256"])
    for relative, item in manifest["source_files"].items():
        path = (sources / relative).resolve()
        if not path.is_relative_to(sources):
            raise ValueError("Source path escapes pinned source directory")
        pinned[str(path.relative_to(WORKSPACE))] = verify_hash(path, item["sha256"])
    records = {}
    for split in LEARNING_SPLITS:
        filename = f"{split}.jsonl"
        if manifest["files"][filename] != checksums[filename]:
            raise ValueError("Manifest/checksums disagree")
        pinned[str((data_dir / filename).relative_to(WORKSPACE))] = verify_hash(data_dir / filename, checksums[filename])
        records[split] = load_learning_split(data_dir / filename, split, manifest["counts"][split], encoder)
    verify_train_dev_separation(records)
    weights = {
        item["id"]: summarize_weight_mass(records["train"], build_sample_weights(records["train"], item["train_recipe"]))
        for item in protocol["candidates"]}
    dev_mass = summarize_weight_mass(records["dev"], build_sample_weights(records["dev"], "balanced_kinds"))
    for item in protocol["candidates"]:
        expected = item["expected_train_kind_mass"]
        if set(weights[item["id"]]["kinds"]) != set(expected) or any(
                not math.isclose(weights[item["id"]]["kinds"][kind], mass, abs_tol=1e-9)
                for kind, mass in expected.items()):
            raise ValueError("Actual training mass differs from the approved recipe")
    if any(not math.isclose(dev_mass["kinds"][kind], mass, abs_tol=1e-9)
           for kind, mass in protocol["training"]["dev_kind_mass"].items()):
        raise ValueError("Actual dev mass differs from the common recipe")
    report = {
        "status": "PRETRAIN_CHECK_PASS", "session": protocol["session_id"],
        "training_started": False, "model_loaded": False,
        "tensorflow_imported_by_check": False,
        "learning_records_read": list(LEARNING_SPLITS),
        "policy_validation_records_read": False, "locked_holdout_records_read": False,
        "v3_threshold": None, "counts": {key: record_counts(value) for key, value in records.items()},
        "train_weight_mass": weights, "common_dev_weight_mass": dev_mass,
        "planned_runs": {item["id"]: {
            "directory": str(SESSION_ROOT / "runs" / item["id"]),
            "already_exists": (SESSION_ROOT / "runs" / item["id"]).exists()
                or (SESSION_ROOT / "runs" / item["id"]).is_symlink()}
            for item in protocol["candidates"]},
        "verified_sha256": pinned, "protocol_sha256": digest(protocol_path),
        "encoder_sha256": hashlib.sha256(json.dumps(
            {key: encoder[key] for key in ("CHAR2IDX", "MAX_DOMAIN_LENGTH")},
            sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "limitations": protocol["limitations"],
    }
    return protocol, encoder, records, report


def validate_epoch_logs(logs):
    if not logs or not all(key in logs for key in ("loss", "val_loss")):
        raise RuntimeError("Missing train/dev loss")
    converted = {key: float(value) for key, value in logs.items()}
    if not all(math.isfinite(value) for value in converted.values()):
        raise RuntimeError("Non-finite epoch metrics; keep this run for diagnosis")
    return converted


def choose_best_epoch(rows):
    if not rows:
        raise ValueError("No completed epochs")
    return min(rows, key=lambda row: (row["val_loss"], row["epoch"]))


def train_one(candidate_id, protocol, encoder, records, check_report):
    # Called ONLY by the explicit --train CLI branch, never by check-only/tests.
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import numpy as np
    import tensorflow as tf

    versions = collect_versions(protocol["expected_versions"])
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(protocol["training"]["intra_op_threads"])
    tf.config.threading.set_inter_op_parallelism_threads(protocol["training"]["inter_op_threads"])
    tf.keras.utils.set_random_seed(protocol["training"]["seed"])
    tf.config.experimental.enable_op_determinism()
    candidate = next(item for item in protocol["candidates"] if item["id"] == candidate_id)
    initial = protocol["initializations"][candidate["initialization"]]
    initial_path = workspace_path(initial["path"])
    verify_hash(initial_path, initial["sha256"])
    model = tf.keras.models.load_model(str(initial_path), compile=False)
    if model.input_shape != (None, encoder["MAX_DOMAIN_LENGTH"]) or model.output_shape != (None, 1):
        raise ValueError("Unexpected baseline model input/output shape")
    model.trainable = True
    # Reset again after model construction so construction does not consume fit RNG.
    tf.keras.utils.set_random_seed(protocol["training"]["seed"])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=candidate["learning_rate"]),
                  loss=tf.keras.losses.BinaryCrossentropy(from_logits=False))
    arrays = {}
    for split in LEARNING_SPLITS:
        rows = records[split]
        x = np.zeros((len(rows), encoder["MAX_DOMAIN_LENGTH"]), dtype=np.int32)
        for index, row in enumerate(rows):
            x[index, :len(row["domain"])] = [encoder["CHAR2IDX"][char] for char in row["domain"]]
        y = np.array([row["label"] for row in rows], dtype=np.float32).reshape(-1, 1)
        recipe = candidate["train_recipe"] if split == "train" else "balanced_kinds"
        w = np.array(build_sample_weights(rows, recipe), dtype=np.float32)
        if not np.isfinite(w).all() or not np.isclose(w.mean(dtype=np.float64), 1.0, atol=1e-7):
            raise ValueError("Invalid float32 sample weights")
        arrays[split] = x, y, w
    output = validate_output_dir(SESSION_ROOT / "runs" / candidate_id, SESSION_ROOT)
    output.parent.mkdir(exist_ok=True)
    output.mkdir(exist_ok=False)  # Atomic reservation; a second process cannot reuse it.
    (output / "checkpoints").mkdir(exist_ok=False)
    write_new_json(output / "protocol_snapshot.json", protocol)
    write_new_json(output / "pretrain_check.json", check_report)
    write_new_json(output / "run_config.json", {
        "started_utc": datetime.now(timezone.utc).isoformat(), "candidate": candidate,
        "training": protocol["training"], "versions": versions,
        "initial_model": initial, "initial_optimizer_state_reused": False,
        "all_layers_trainable": True, "v3_threshold": None,
        "protocol_sha256": check_report["protocol_sha256"],
        "trainer_sha256": digest(__file__), "encoder_sha256": check_report["encoder_sha256"],
        "command_argv": sys.argv, "deployment_allowed": False})
    with (output / "architecture.json").open("x", encoding="utf-8") as stream:
        stream.write(model.to_json() + "\n")
    with (output / "epoch_log.jsonl").open("x", encoding="utf-8"):
        pass

    class EpochArchive(tf.keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.rows = []

        def on_epoch_begin(self, epoch, logs=None):
            self.started = time.perf_counter()

        def on_epoch_end(self, epoch, logs=None):
            values = validate_epoch_logs(logs)
            if not all(np.isfinite(weight).all() for weight in self.model.get_weights()):
                raise RuntimeError("Non-finite weights; refusing to save this epoch")
            checkpoint = output / "checkpoints" / f"epoch-{epoch + 1:02d}.h5"
            if checkpoint.exists():
                raise FileExistsError("Refusing to overwrite an epoch checkpoint")
            self.model.save(str(checkpoint), include_optimizer=False, overwrite=False)
            row = {"epoch": epoch + 1, "seconds": time.perf_counter() - self.started,
                   **values, "checkpoint": checkpoint.name, "checkpoint_sha256": digest(checkpoint)}
            with (output / "epoch_log.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            self.rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)

    audit = EpochArchive()
    started = time.perf_counter()
    try:
        print(f"TRAIN ONE: {candidate_id}; CPU; train={len(records['train'])}; dev={len(records['dev'])}", flush=True)
        x_train, y_train, w_train = arrays["train"]
        model.fit(x_train, y_train, sample_weight=w_train, validation_data=arrays["dev"],
                  batch_size=protocol["training"]["batch_size"], epochs=protocol["training"]["epochs_max"],
                  shuffle=True, verbose=2, callbacks=[audit, tf.keras.callbacks.EarlyStopping(
                      monitor="val_loss", mode="min", patience=protocol["training"]["patience"],
                      min_delta=0.0, restore_best_weights=False)])
        if not all(np.isfinite(weight).all() for weight in model.get_weights()):
            raise RuntimeError("Non-finite model weights")
        best = choose_best_epoch(audit.rows)
        selected = output / "checkpoints" / best["checkpoint"]
        exported = output / "candidate_model.h5"
        with selected.open("rb") as source, exported.open("xb") as destination:
            shutil.copyfileobj(source, destination)
        if digest(exported) != best["checkpoint_sha256"]:
            raise RuntimeError("Exported checkpoint hash mismatch")
        for relative, expected in check_report["verified_sha256"].items():
            verify_hash(workspace_path(relative), expected)
        verify_hash(Path(__file__), protocol["trainer_sha256"])
        verify_hash(PROTOCOL_PATH, check_report["protocol_sha256"])
        summary = {
            "status": "TRAINING_COMPLETED_NOT_POLICY_SELECTED", "candidate_id": candidate_id,
            "completed_utc": datetime.now(timezone.utc).isoformat(), "fit_seconds": time.perf_counter() - started,
            "epochs_completed": len(audit.rows), "best_epoch": best["epoch"],
            "best_common_weighted_dev_loss": best["val_loss"],
            "candidate_model_sha256": digest(exported), "v3_threshold": None,
            "policy_validation_used": False, "locked_holdout_used": False, "deployed": False,
            "protocol_sha256": check_report["protocol_sha256"],
            "encoder_sha256": check_report["encoder_sha256"],
            "limitations": protocol["limitations"]}
        summary["artifact_sha256"] = {str(path.relative_to(output)): digest(path)
                                      for path in output.rglob("*") if path.is_file()}
        write_new_json(output / "training_summary.json", summary)
        print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    except BaseException as error:
        write_new_json(output / "failure.json", {
            "status": "FAILED_OR_INTERRUPTED", "error_type": type(error).__name__,
            "error": str(error), "completed_epochs": len(audit.rows),
            "preserve_directory": True, "resume_supported": False})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true", help="Read-only pretrain checks; no TensorFlow import")
    mode.add_argument("--train", action="store_true", help="Explicitly train one candidate; never deploy")
    parser.add_argument("--candidate", choices=CANDIDATE_IDS)
    args = parser.parse_args(argv)
    if args.train and not args.candidate:
        parser.error("--train requires --candidate; candidates run one at a time")
    if args.check_only and args.candidate:
        parser.error("--check-only checks all recipes; omit --candidate")
    if args.train:
        validate_output_dir(SESSION_ROOT / "runs" / args.candidate, SESSION_ROOT)
    protocol, encoder, records, report = check_inputs()
    report["versions"] = collect_versions(protocol["expected_versions"])
    if args.check_only:
        # Keep the terminal report compact. The full audit is saved only when
        # the user explicitly starts a new training run.
        brief = {key: value for key, value in report.items()
                 if key not in ("verified_sha256", "limitations")}
        brief["verified_artifact_count"] = len(report.get("verified_sha256", {}))
        if "counts" in brief:
            brief["counts"] = {split: {key: value for key, value in counts.items()
                                      if key in ("rows", "kinds", "origins")}
                               for split, counts in brief["counts"].items()}
        for field in ("train_weight_mass",):
            if field in brief:
                brief[field] = {candidate: {key: value for key, value in mass.items() if key != "families"}
                                for candidate, mass in brief[field].items()}
        if "common_dev_weight_mass" in brief:
            brief["common_dev_weight_mass"] = {key: value for key, value in brief["common_dev_weight_mass"].items()
                                              if key != "families"}
        print(json.dumps(brief, indent=2, allow_nan=False))
    else:
        train_one(args.candidate, protocol, encoder, records, report)


if __name__ == "__main__":
    main()
