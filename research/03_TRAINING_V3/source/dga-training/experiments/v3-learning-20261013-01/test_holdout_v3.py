"""Synthetic safety and contract tests for the one-attempt V3 holdout runner.

Only fictional .example records and TemporaryDirectory files are used. Every
evaluation test replaces infer_scores; no TensorFlow/NumPy, model loading,
network request, or project holdout-record access is allowed by these tests.
"""

import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock


def import_sibling(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot locate {filename}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


runner = import_sibling("evaluate_holdout_v3_under_test", "evaluate_holdout_v3.py")
helpers = import_sibling("holdout_policy_helpers_under_test", "select_policy_v3.py")

ENCODER = {
    "CHAR2IDX": {char: index for index, char in enumerate(
        "-.0123456789_abcdefghijklmnopqrstuvwxyz"
    )},
    "MAX_DOMAIN_LENGTH": 82,
    "SCORE_THRESHOLD": 0.5,
}
THRESHOLD = float.fromhex("0x1.c45d420000001p-1")
VERSIONS = {
    "python": "3.11.9", "tensorflow": "2.13.1", "keras": "2.13.1",
    "numpy": "1.24.3", "h5py": "3.8.0",
}


def fake_rows():
    rows = [{
        "domain": f"proxy{band}.example", "label": 0,
        "kind": "non_dga_proxy", "family": "tranco", "split": "locked_holdout",
        "origin": "new_proxy_snapshot", "rank_band": band,
        "rank": (band - 1) * 200000 + 1, "source_id": "tranco_8PXYV",
        "registrable_domain": f"proxy{band}.example", "generation_group_id": None,
        "collection_id": "tranco:8PXYV",
        "collection_group_id": f"registered:proxy{band}.example",
    } for band in range(1, 6)]
    rows.extend([
        {"domain": "character.example", "label": 1, "kind": "character",
         "family": "alureon", "split": "locked_holdout", "origin": "new_generation",
         "source_id": "bader_dnschanger", "generation_group_id": "fake-alureon-group"},
        {"domain": "dictionary.example", "label": 1, "kind": "dictionary",
         "family": "gozi_gpl", "split": "locked_holdout", "origin": "new_generation",
         "source_id": "bader_gozi_gpl", "generation_group_id": "fake-gozi-group"},
    ])
    return rows


def expected_counts(rows):
    return {
        "rows": len(rows),
        "labels": dict(Counter(str(row["label"]) for row in rows)),
        "kinds": dict(Counter(row["kind"] for row in rows)),
        "families": dict(Counter(row["family"] for row in rows)),
        "origins": dict(Counter(row["origin"] for row in rows)),
        "known_generation_groups": len({
            row["generation_group_id"] for row in rows
            if row.get("generation_group_id") is not None
        }),
    }


def rank_counts(rows):
    return dict(Counter(str(row["rank_band"]) for row in rows if row["label"] == 0))


def fake_protocol():
    rows = fake_rows()
    return {
        "session_id": "v3-learning-20261013-01",
        "status": "FROZEN_WINNER_HOLDOUT_PREPARATION",
        "split": "locked_holdout", "winner_only": True, "no_fit": True,
        "no_threshold_selection": True, "deployment_allowed": False,
        "comparison": ">=", "score_dtype": "float64", "threshold_dtype": "float64",
        "device": "CPU", "batch_size": 128, "seed": 20261015,
        "intra_op_threads": 4, "inter_op_threads": 2,
        "check_only_opens_holdout": False, "single_access_attempt": True,
        "evaluator_sha256": "a" * 64,
        "helper_path": "fake/select_policy_v3.py", "helper_sha256": "b" * 64,
        "winner_freeze_path": "fake/winner_freeze.json", "winner_freeze_sha256": "c" * 64,
        "selection_summary_path": "fake/selection_summary.json", "selection_summary_sha256": "d" * 64,
        "policy_protocol_path": "fake/policy_protocol_v3.json", "policy_protocol_sha256": "e" * 64,
        "manifest_path": "fake/manifest.json", "manifest_sha256": "f" * 64,
        "checksums_path": "fake/checksums.json", "checksums_sha256": "0" * 64,
        "training_protocol_path": "fake/training_protocol_v3.json", "training_protocol_sha256": "1" * 64,
        "holdout_metadata": {
            "path": "fake/locked_holdout.jsonl", "sha256": "2" * 64,
            "counts": expected_counts(rows),
        },
        "expected_negative_rank_counts": rank_counts(rows),
        "holdout_output_name": "holdout-synthetic-01", "pinned_artifacts": [],
        "pinned_winner": {
            "candidate_id": "original_balanced_kinds", "checkpoint_path": "fake/candidate_model.h5",
            "checkpoint_sha256": "3" * 64, "encoder_source": "fake/predictDGA.py",
            "encoder_source_sha256": "4" * 64, "encoder_sha256": "5" * 64,
            "threshold": THRESHOLD, "threshold_hex": THRESHOLD.hex(),
        },
        "expected_versions": VERSIONS,
        "limitations": ["Synthetic fixture only; no project holdout is accessed"],
    }


def fake_freeze(protocol=None):
    protocol = fake_protocol() if protocol is None else protocol
    return {
        "status": "FROZEN_POLICY_WINNER_PENDING_HOLDOUT",
        **copy.deepcopy(protocol["pinned_winner"]),
        "comparison": ">=", "score_dtype": "float64", "threshold_dtype": "float64",
        "predeclared_holdout": copy.deepcopy(protocol["holdout_metadata"]),
        "selection_script_sha256": protocol["helper_sha256"],
        "policy_protocol_sha256": protocol["policy_protocol_sha256"],
        "training_protocol_sha256": protocol["training_protocol_sha256"],
        "source_and_metadata_sha256": {},
        "holdout_evaluated": False, "deployed": False,
    }


class FakeWorkspace:
    """A complete, hash-consistent metadata graph containing no real model."""

    def __init__(self, directory):
        self.workspace = Path(directory)
        self.session = self.workspace / "dga-training" / "experiments" / "v3-learning-20261013-01"
        self.session.mkdir(parents=True)
        self.protocol_path = self.session / "holdout_protocol_v3.json"
        self.evaluator_path = self.session / "evaluate_holdout_v3.py"
        self.evaluator_path.write_text("# Synthetic evaluator artifact; never executed\n", encoding="utf-8")
        self.helper_path = self.session / "select_policy_v3.py"
        self.helper_path.write_text(
            "from holdout_policy_helpers_under_test import (extract_encoder, metrics_at_threshold,\n"
            "    counts, record_identity, write_json, write_jsonl, validate_scores)\n"
            "def collect_versions(expected):\n"
            "    return dict(expected)  # Synthetic metadata only; no package/runtime import\n",
            encoding="utf-8",
        )
        self.encoder_path = self.workspace / "fake" / "predictDGA.py"
        self.encoder_path.parent.mkdir()
        self.encoder_path.write_text(
            "\n".join(f"{key} = {value!r}" for key, value in ENCODER.items())
            + "\nraise RuntimeError('Encoder source must never execute')\n",
            encoding="utf-8",
        )
        self.model_path = self.workspace / "fake" / "candidate_model.h5"
        self.model_path.write_bytes(b"Synthetic opaque checkpoint; this is not a model")
        self.data = self.workspace / "fake" / "data"
        self.data.mkdir()
        self.holdout_path = self.data / "locked_holdout.jsonl"
        self.rows = fake_rows()
        text = "".join(json.dumps(row) + "\n" for row in self.rows)
        self.holdout_path.write_text(text, encoding="utf-8", newline="\n")
        # Use known fixture bytes; no project dataset is ever opened.
        holdout_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self.protocol = fake_protocol()
        metadata = {"path": self.relative(self.holdout_path), "sha256": holdout_sha,
                    "counts": expected_counts(self.rows)}
        encoder_hash = hashlib.sha256(json.dumps(
            {key: ENCODER[key] for key in ("CHAR2IDX", "MAX_DOMAIN_LENGTH")},
            sort_keys=True, separators=(",", ":"),
        ).encode()).hexdigest()
        self.protocol.update(
            evaluator_sha256=self.sha(self.evaluator_path),
            helper_path=self.relative(self.helper_path), helper_sha256=self.sha(self.helper_path),
            holdout_metadata=metadata,
        )
        pinned = self.protocol["pinned_winner"]
        pinned.update(
            checkpoint_path=self.relative(self.model_path), checkpoint_sha256=self.sha(self.model_path),
            encoder_source=self.relative(self.encoder_path), encoder_source_sha256=self.sha(self.encoder_path),
            encoder_sha256=encoder_hash,
        )
        self.manifest = {"counts": {"locked_holdout": metadata["counts"]},
                         "files": {"locked_holdout.jsonl": holdout_sha}, "encoder": ENCODER}
        self.checksums = {"locked_holdout.jsonl": holdout_sha}
        self.pin_json("manifest", self.data / "manifest.json", self.manifest)
        self.pin_json("checksums", self.data / "checksums.json", self.checksums)
        self.pin_json("training_protocol", self.workspace / "fake" / "training_protocol_v3.json",
                      {"status": "SYNTHETIC_TRAINING_METADATA"})
        self.policy_protocol = {
            "comparison": ">=", "score_dtype": "float64", "threshold_dtype": "float64",
            "selection_script_sha256": self.protocol["helper_sha256"],
            "holdout_metadata": metadata,
            "models": {pinned["candidate_id"]: {"path": pinned["checkpoint_path"],
                                                "sha256": pinned["checkpoint_sha256"]}},
        }
        self.pin_json("policy_protocol", self.workspace / "fake" / "policy_protocol_v3.json", self.policy_protocol)
        self.protocol["pinned_artifacts"] = [
            {"path": pinned["checkpoint_path"], "sha256": pinned["checkpoint_sha256"]},
            {"path": pinned["encoder_source"], "sha256": pinned["encoder_source_sha256"]},
        ]
        self.freeze = fake_freeze(self.protocol)
        self.freeze["source_and_metadata_sha256"] = {
            item["path"]: item["sha256"] for item in self.protocol["pinned_artifacts"]
        }
        self.pin_json("winner_freeze", self.workspace / "fake" / "winner_freeze.json", self.freeze)
        metrics = helpers.metrics_at_threshold(self.rows, [0.1] * 5 + [1.0, 1.0], THRESHOLD)
        best = {"threshold": THRESHOLD, "threshold_hex": THRESHOLD.hex(), "metrics": metrics,
                "gates": {key: True for key in (
                    "fpr", "character", "dictionary_micro", "dictionary_macro", "eligible")}}
        self.summary = {
            "status": "POLICY_WINNER_SELECTED_HOLDOUT_LOCKED", "fit_performed": False,
            "locked_holdout_records_opened": False, "deployed": False,
            "winner_freeze_sha256": self.protocol["winner_freeze_sha256"],
            "policy_protocol_sha256": self.protocol["policy_protocol_sha256"],
            "winner": {"candidate_id": pinned["candidate_id"], **best},
            "candidates": {pinned["candidate_id"]: best},
        }
        self.pin_json("selection_summary", self.workspace / "fake" / "selection_summary.json", self.summary)
        self.save_protocol()

    def relative(self, path):
        return Path(path).relative_to(self.workspace).as_posix()

    @staticmethod
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def pin_json(self, name, path, value):
        path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        self.protocol[name + "_path"] = self.relative(path)
        self.protocol[name + "_sha256"] = self.sha(path)

    def save_protocol(self):
        self.protocol_path.write_text(json.dumps(self.protocol, indent=2) + "\n", encoding="utf-8")

    @contextlib.contextmanager
    def activated(self):
        with (
            mock.patch.object(runner, "SESSION_ROOT", self.session),
            mock.patch.object(runner, "WORKSPACE", self.workspace),
            mock.patch.object(runner, "PROTOCOL_PATH", self.protocol_path),
            mock.patch.object(runner, "__file__", str(self.evaluator_path)),
            mock.patch.object(sys, "dont_write_bytecode", True),
        ):
            yield self

    def verify_contract(self, protocol=None, freeze=None, summary=None, policy=None, manifest=None, checksums=None):
        return runner.verify_frozen_contract(
            self.protocol if protocol is None else protocol,
            self.freeze if freeze is None else freeze,
            self.summary if summary is None else summary,
            self.policy_protocol if policy is None else policy,
            self.manifest if manifest is None else manifest,
            self.checksums if checksums is None else checksums,
        )


class ProtocolTests(unittest.TestCase):
    def test_valid_protocol_fixed_rules_are_accepted(self):
        self.assertIsNone(runner.validate_protocol(fake_protocol()))

    def test_fixed_holdout_safety_rules_cannot_be_relaxed(self):
        runner.validate_protocol(fake_protocol())
        alternatives = {
            "status": "TRAINING", "split": "policy_validation", "winner_only": False,
            "no_fit": False, "no_threshold_selection": False, "deployment_allowed": True,
            "comparison": ">", "score_dtype": "float32", "threshold_dtype": "float32",
            "device": "GPU", "batch_size": 64, "seed": 0,
            "intra_op_threads": 1, "inter_op_threads": 1,
            "check_only_opens_holdout": True, "single_access_attempt": False,
        }
        for field, value in alternatives.items():
            protocol = fake_protocol()
            protocol[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                runner.validate_protocol(protocol)

    def test_duplicate_json_metadata_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fake.json"
            path.write_text('{"threshold": 0.5, "threshold": 0.9}', encoding="utf-8")
            with self.assertRaises(ValueError):
                runner.read_json(path)


class HoldoutRecordTests(unittest.TestCase):
    def setUp(self):
        self.rows = fake_rows()

    def write_rows(self, directory, rows=None, name="locked_holdout.jsonl"):
        rows = self.rows if rows is None else rows
        path = Path(directory) / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def read(self, path, rows=None, counts=None, bands=None):
        rows = self.rows if rows is None else rows
        return runner.read_holdout_rows(
            path, expected_counts(rows) if counts is None else counts,
            ENCODER, rank_counts(rows) if bands is None else bands,
        )

    def test_valid_fictional_locked_records_are_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.read(self.write_rows(directory))
        self.assertEqual(result, self.rows)

    def test_wrong_filename_is_rejected_before_file_open(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("train.jsonl", "dev.jsonl", "policy_validation.jsonl", "test.jsonl"):
                path = Path(directory) / name
                with self.subTest(name=name), self.assertRaises(ValueError):
                    self.read(path)
                self.assertFalse(path.exists())

    def test_every_record_must_declare_locked_holdout_role(self):
        with tempfile.TemporaryDirectory() as directory:
            for split in ("train", "dev", "policy_validation", None):
                rows = copy.deepcopy(self.rows)
                rows[0]["split"] = split
                with self.subTest(split=split), self.assertRaises(ValueError):
                    self.read(self.write_rows(directory, rows), rows)

    def test_historical_replay_and_wrong_new_origins_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for index, origin in (
                (0, "historical_train_replay"), (5, "historical_train_replay"),
                (0, "new_generation"), (5, "new_proxy_snapshot"),
            ):
                rows = copy.deepcopy(self.rows)
                rows[index]["origin"] = origin
                with self.subTest(index=index, origin=origin), self.assertRaises(ValueError):
                    self.read(self.write_rows(directory, rows), rows)

    def test_all_five_manifest_count_categories_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_rows(directory)
            for field in ("rows", "labels", "kinds", "families", "origins"):
                counts = expected_counts(self.rows)
                if field == "rows":
                    counts[field] += 1
                else:
                    key = next(iter(counts[field]))
                    counts[field][key] += 1
                with self.subTest(field=field), self.assertRaises(ValueError):
                    self.read(path, counts=counts)

    def test_invalid_label_kind_or_boolean_label_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for index, label in ((0, 1), (5, 0), (6, True), (6, "1")):
                rows = copy.deepcopy(self.rows)
                rows[index]["label"] = label
                with self.subTest(index=index, label=label), self.assertRaises(ValueError):
                    # Keep the expected metadata pinned to the valid fixture;
                    # mutated input labels must be rejected by the reader.
                    self.read(self.write_rows(directory, rows))

    def test_noncanonical_or_unsupported_domain_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for domain in (
                "no_suffix", "sample.example.", " sample.example", "Sample.example",
                "sample\u00e9.example", "sample/example", "x" * 83 + ".example", "",
            ):
                rows = copy.deepcopy(self.rows)
                rows[0]["domain"] = domain
                with self.subTest(domain=domain), self.assertRaises(ValueError):
                    self.read(self.write_rows(directory, rows), rows)

    def test_duplicate_domains_are_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[1]["domain"] = rows[0]["domain"]
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            self.read(self.write_rows(directory, rows), rows)

    def test_rank_band_must_be_negative_integer_one_through_five(self):
        with tempfile.TemporaryDirectory() as directory:
            for index, band in ((0, 0), (0, 6), (0, True), (0, "1"), (5, 1)):
                rows = copy.deepcopy(self.rows)
                rows[index]["rank_band"] = band
                with self.subTest(index=index, band=band), self.assertRaises(ValueError):
                    self.read(self.write_rows(directory, rows), rows,
                              bands={str(value): 1 for value in range(1, 6)})

    def test_negative_rank_count_mismatch_is_rejected(self):
        bands = rank_counts(self.rows)
        bands["1"] += 1
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            self.read(self.write_rows(directory), bands=bands)

    def test_generation_group_count_and_source_metadata_are_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            for field, value in (
                ("source_id", "wrong_source"), ("generation_group_id", None),
            ):
                rows = copy.deepcopy(self.rows)
                rows[5][field] = value
                with self.subTest(field=field), self.assertRaises(ValueError):
                    self.read(self.write_rows(directory, rows), rows)
            counts = expected_counts(self.rows)
            counts["known_generation_groups"] += 1
            with self.assertRaises(ValueError):
                self.read(self.write_rows(directory), counts=counts)

    def test_proxy_collection_group_must_match_registrable_domain(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["collection_group_id"] = "registered:other.example"
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            self.read(self.write_rows(directory, rows), rows)


class OutputDirectoryTests(unittest.TestCase):
    def test_new_direct_child_is_validated_without_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            output = session / "holdout" / "new-run"
            with mock.patch.object(runner, "SESSION_ROOT", session):
                result = runner.reserve_output(output, create=False)
            self.assertEqual(result, output.resolve())
            self.assertFalse(output.exists())
            self.assertFalse(output.parent.exists())

    def test_existing_empty_directory_cannot_be_overwritten_or_resumed(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            output = session / "holdout" / "old-run"
            output.mkdir(parents=True)
            with mock.patch.object(runner, "SESSION_ROOT", session), self.assertRaises(FileExistsError):
                runner.reserve_output(output, create=True)
            self.assertTrue(output.is_dir())

    def test_existing_result_content_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            output = session / "holdout" / "old-run"
            output.mkdir(parents=True)
            marker = output / "failure.json"
            marker.write_text('{"preserve_directory": true}', encoding="utf-8")
            before = marker.read_bytes()
            with mock.patch.object(runner, "SESSION_ROOT", session), self.assertRaises(FileExistsError):
                runner.reserve_output(output)
            self.assertEqual(marker.read_bytes(), before)

    def test_outside_nested_and_traversal_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            paths = (
                session / "other-run", session / "policy" / "run", session / "holdout",
                session / "holdout" / "nested" / "run",
                session / "holdout" / ".." / "escaped",
            )
            with mock.patch.object(runner, "SESSION_ROOT", session):
                for path in paths:
                    with self.subTest(path=path), self.assertRaises(ValueError):
                        runner.reserve_output(path)

    def test_broken_symlink_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            base = session / "holdout"
            base.mkdir()
            output, target = base / "linked-run", base / "missing-target"
            try:
                output.symlink_to(target, target_is_directory=True)
            except (OSError, NotImplementedError) as error:
                self.skipTest(f"Symlink creation unavailable on this machine: {error}")
            with mock.patch.object(runner, "SESSION_ROOT", session), self.assertRaises(FileExistsError):
                runner.reserve_output(output)
            self.assertFalse(target.exists())


class FrozenThresholdTests(unittest.TestCase):
    def test_saved_threshold_json_roundtrip_keeps_exact_float64_cut(self):
        restored = json.loads(json.dumps({"threshold": THRESHOLD}))["threshold"]
        self.assertEqual(restored.hex(), "0x1.c45d420000001p-1")
        self.assertGreater(restored, math.nextafter(THRESHOLD, -math.inf))

    def test_frozen_threshold_uses_inclusive_comparison_without_rounding(self):
        rows = fake_rows()
        scores = [math.nextafter(THRESHOLD, -math.inf)] * 5 + [THRESHOLD, 1.0]
        metrics = helpers.metrics_at_threshold(rows, scores, THRESHOLD)
        self.assertEqual(metrics["non_dga_proxy"]["false_positive"], 0)
        self.assertEqual(metrics["character"]["true_positive"], 1)
        self.assertEqual(metrics["dictionary"]["true_positive"], 1)
        rounded = helpers.metrics_at_threshold(rows, scores, math.nextafter(THRESHOLD, -math.inf))
        self.assertEqual(rounded["non_dga_proxy"]["false_positive"], 5)


class FrozenContractTests(unittest.TestCase):
    def test_consistent_synthetic_freeze_contract_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = FakeWorkspace(directory)
            with fixture.activated():
                self.assertIsNone(fixture.verify_contract())

    def test_checkpoint_encoder_threshold_or_code_provenance_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = FakeWorkspace(directory)
            changes = {
                "candidate_id": "original_control", "checkpoint_sha256": "0" * 64,
                "encoder_source_sha256": "0" * 64, "encoder_sha256": "0" * 64,
                "threshold": 0.883524, "threshold_hex": "0x1.0000000000000p-1",
                "selection_script_sha256": "0" * 64, "policy_protocol_sha256": "0" * 64,
                "training_protocol_sha256": "0" * 64,
            }
            with fixture.activated():
                fixture.verify_contract()
                for field, value in changes.items():
                    freeze = copy.deepcopy(fixture.freeze)
                    freeze[field] = value
                    with self.subTest(field=field), self.assertRaises(ValueError):
                        fixture.verify_contract(freeze=freeze)

    def test_prior_access_deployment_or_failed_policy_gate_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = FakeWorkspace(directory)
            with fixture.activated():
                for field in ("holdout_evaluated", "deployed"):
                    freeze = copy.deepcopy(fixture.freeze)
                    freeze[field] = True
                    with self.subTest(field=field), self.assertRaises(ValueError):
                        fixture.verify_contract(freeze=freeze)
                for gate in ("fpr", "character", "dictionary_micro", "dictionary_macro", "eligible"):
                    summary = copy.deepcopy(fixture.summary)
                    summary["winner"]["gates"][gate] = False
                    with self.subTest(gate=gate), self.assertRaises(ValueError):
                        fixture.verify_contract(summary=summary)

    def test_holdout_metadata_or_incomplete_source_pins_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = FakeWorkspace(directory)
            with fixture.activated():
                checksums = {"locked_holdout.jsonl": "0" * 64}
                with self.assertRaises(ValueError):
                    fixture.verify_contract(checksums=checksums)
                manifest = copy.deepcopy(fixture.manifest)
                manifest["counts"]["locked_holdout"]["rows"] += 1
                with self.assertRaises(ValueError):
                    fixture.verify_contract(manifest=manifest)
                protocol = copy.deepcopy(fixture.protocol)
                protocol["pinned_artifacts"] = protocol["pinned_artifacts"][:1]
                with self.assertRaises(ValueError):
                    fixture.verify_contract(protocol=protocol)


class RealCheckOnlyTests(unittest.TestCase):
    def test_real_metadata_check_never_opens_hashes_holdout_or_imports_ml(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = FakeWorkspace(directory)
            original_open = Path.open
            original_digest = runner.digest
            original_import = __import__
            hashes = []

            def guarded_open(path, *args, **kwargs):
                if Path(path).resolve() == fixture.holdout_path.resolve():
                    raise AssertionError("Metadata check opened synthetic holdout records")
                return original_open(path, *args, **kwargs)

            def guarded_digest(path):
                resolved = Path(path).resolve()
                if resolved == fixture.holdout_path.resolve():
                    raise AssertionError("Metadata check hashed synthetic holdout records")
                hashes.append(resolved)
                return original_digest(path)

            def guarded_import(name, *args, **kwargs):
                if name.split(".", 1)[0] in ("numpy", "tensorflow"):
                    raise AssertionError("Metadata check imported ML")
                return original_import(name, *args, **kwargs)

            with (
                fixture.activated(),
                mock.patch.object(Path, "open", new=guarded_open),
                mock.patch.object(runner, "digest", side_effect=guarded_digest),
                mock.patch.object(runner, "infer_scores", side_effect=AssertionError("No inference")) as infer,
                mock.patch.object(runner, "read_holdout_rows", side_effect=AssertionError("No records")) as read,
                mock.patch("builtins.__import__", side_effect=guarded_import),
            ):
                protocol, freeze, encoder, loaded_helpers, audit = runner.check_inputs()
            self.assertEqual(protocol["pinned_winner"]["candidate_id"], "original_balanced_kinds")
            self.assertEqual(freeze["threshold"].hex(), THRESHOLD.hex())
            self.assertEqual(encoder, ENCODER)
            self.assertTrue(callable(loaded_helpers.metrics_at_threshold))
            self.assertEqual(audit["status"], "HOLDOUT_METADATA_CHECK_PASS")
            self.assertFalse(audit["holdout_records_opened"])
            self.assertFalse(audit["holdout_file_hashed"])
            self.assertFalse(audit["model_loaded"])
            self.assertFalse(audit["inference_performed"])
            self.assertNotIn(fixture.holdout_path.resolve(), hashes)
            self.assertFalse((fixture.session / "holdout").exists())
            infer.assert_not_called()
            read.assert_not_called()

    def test_pinned_model_or_encoder_file_change_is_rejected(self):
        for artifact in ("model_path", "encoder_path"):
            with self.subTest(artifact=artifact), tempfile.TemporaryDirectory() as directory:
                fixture = FakeWorkspace(directory)
                path = getattr(fixture, artifact)
                path.write_bytes(path.read_bytes() + b"\nTAMPERED\n")
                with fixture.activated(), self.assertRaises(ValueError):
                    runner.check_inputs()

    def test_helper_hash_is_verified_before_its_source_can_execute(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = FakeWorkspace(directory)
            marker = fixture.workspace / "helper_must_not_execute.txt"
            fixture.helper_path.write_text(
                "from pathlib import Path\n"
                f"Path({str(marker)!r}).write_text('executed', encoding='utf-8')\n",
                encoding="utf-8",
            )
            with fixture.activated(), self.assertRaises(ValueError):
                runner.check_inputs()
            self.assertFalse(marker.exists())

    def test_evaluator_or_protocol_hash_changes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = FakeWorkspace(directory)
            fixture.protocol["evaluator_sha256"] = "0" * 64
            fixture.save_protocol()
            with fixture.activated(), self.assertRaises(ValueError):
                runner.check_inputs()
        with tempfile.TemporaryDirectory() as directory:
            fixture = FakeWorkspace(directory)
            training = fixture.workspace / fixture.protocol["training_protocol_path"]
            training.write_text('{"changed": true}', encoding="utf-8")
            with fixture.activated(), self.assertRaises(ValueError):
                runner.check_inputs()

    def test_accidentally_pinning_holdout_cannot_trigger_its_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = FakeWorkspace(directory)
            fixture.protocol["pinned_artifacts"].append({
                "path": fixture.relative(fixture.holdout_path),
                "sha256": fixture.protocol["holdout_metadata"]["sha256"],
            })
            fixture.save_protocol()
            original_digest = runner.digest

            def guarded_digest(path):
                if Path(path).resolve() == fixture.holdout_path.resolve():
                    raise AssertionError("The holdout hash guard was bypassed")
                return original_digest(path)

            with fixture.activated(), mock.patch.object(runner, "digest", side_effect=guarded_digest):
                with self.assertRaises(ValueError):
                    runner.check_inputs()


class MetadataAliasTests(unittest.TestCase):
    def test_resolved_holdout_alias_is_rejected_before_verify_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "locked_holdout.jsonl"
            path.write_text("synthetic only", encoding="utf-8")
            alias = path.parent / ".." / path.parent.name / path.name
            with mock.patch.object(runner, "verify_hash", side_effect=AssertionError("No hash")) as verify:
                with self.assertRaises(ValueError):
                    runner.metadata_hash(alias, "0" * 64, path)
                verify.assert_not_called()

    def test_hardlink_holdout_alias_is_rejected_before_verify_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "locked_holdout.jsonl"
            alias = Path(directory) / "fake_metadata.json"
            path.write_text("synthetic only", encoding="utf-8")
            try:
                alias.hardlink_to(path)
            except (OSError, NotImplementedError) as error:
                self.skipTest(f"Hardlinks unavailable in this temporary filesystem: {error}")
            with mock.patch.object(runner, "verify_hash", side_effect=AssertionError("No hash")) as verify:
                with self.assertRaises(ValueError):
                    runner.metadata_hash(alias, "0" * 64, path)
                verify.assert_not_called()


class EvaluationLifecycleTests(unittest.TestCase):
    def test_mocked_winner_evaluation_keeps_exact_threshold_and_never_selects_again(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = FakeWorkspace(directory)
            with fixture.activated():
                inputs = runner.check_inputs()
                protocol, freeze, encoder, loaded_helpers, audit = inputs
                scores = [math.nextafter(THRESHOLD, -math.inf)] * 5 + [THRESHOLD, 1.0]
                marker = fixture.session / "holdout" / "winner-holdout-opened.json"
                original_verify = runner.verify_hash
                holdout_hash_calls = []

                def verify_after_marker(path, expected):
                    if Path(path).resolve() == fixture.holdout_path.resolve():
                        self.assertTrue(marker.exists(), "Access must be committed before the first holdout hash")
                        holdout_hash_calls.append(path)
                    return original_verify(path, expected)

                with (
                    mock.patch.object(runner, "infer_scores", return_value=scores) as infer,
                    mock.patch.object(runner, "verify_hash", side_effect=verify_after_marker),
                    mock.patch.object(loaded_helpers, "sweep_thresholds", side_effect=AssertionError("No sweep"), create=True) as sweep,
                    mock.patch.object(loaded_helpers, "select_winner", side_effect=AssertionError("No selection"), create=True) as select,
                    mock.patch.object(loaded_helpers, "gate_results", side_effect=AssertionError("No policy gates"), create=True) as gates,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    report = runner.evaluate_holdout(*inputs)
                infer.assert_called_once_with(fixture.rows, freeze, encoder, protocol)
                sweep.assert_not_called()
                select.assert_not_called()
                gates.assert_not_called()
                self.assertEqual(len(holdout_hash_calls), 3)
                self.assertEqual(report["status"], "HOLDOUT_EVALUATION_COMPLETED_FROZEN_WINNER")
                self.assertEqual(report["candidate_id"], "original_balanced_kinds")
                self.assertEqual(report["threshold_hex"], THRESHOLD.hex())
                self.assertEqual(report["metrics"]["non_dga_proxy"]["false_positive"], 0)
                self.assertEqual(report["metrics"]["character"]["true_positive"], 1)
                self.assertFalse(report["baseline_models_scored_on_holdout"])
                self.assertFalse(report["policy_recall_gates_applied_to_holdout"])
                self.assertFalse(report["fit_performed"])
                self.assertFalse(report["threshold_selected"])
                self.assertFalse(report["candidate_selected"])
                output = fixture.session / "holdout" / protocol["holdout_output_name"]
                payload = [json.loads(line) for line in (output / "holdout_scores.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual([item["prediction"] for item in payload], [0] * 5 + [1, 1])
                self.assertTrue(marker.exists())
                with self.assertRaises(FileExistsError):
                    runner.reserve_output(output.parent / "renamed-retry")

    def test_fpr_above_target_is_reported_without_retuning_frozen_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = FakeWorkspace(directory)
            with fixture.activated():
                inputs = runner.check_inputs()
                with mock.patch.object(runner, "infer_scores", return_value=[1.0] * 7), contextlib.redirect_stdout(io.StringIO()):
                    report = runner.evaluate_holdout(*inputs)
                self.assertFalse(report["fpr_point_estimate_le_one_percent"])
                self.assertEqual(report["threshold_hex"], THRESHOLD.hex())
                self.assertFalse(report["threshold_selected"])
                self.assertFalse(report["candidate_selected"])

    def test_first_holdout_hash_failure_commits_access_and_blocks_all_retry_names(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = FakeWorkspace(directory)
            with fixture.activated():
                inputs = runner.check_inputs()
                # Modify only this synthetic holdout after metadata checks.
                fixture.holdout_path.write_bytes(fixture.holdout_path.read_bytes() + b"TAMPERED")
                with mock.patch.object(runner, "infer_scores", side_effect=AssertionError("No inference")) as infer:
                    with self.assertRaises(ValueError):
                        runner.evaluate_holdout(*inputs)
                infer.assert_not_called()
                output = fixture.session / "holdout" / inputs[0]["holdout_output_name"]
                failure = json.loads((output / "failure.json").read_text(encoding="utf-8"))
                self.assertTrue(failure["holdout_access_committed"])
                self.assertTrue(failure["access_marker_present"])
                self.assertTrue(failure["holdout_hash_attempted"])
                self.assertFalse(failure["holdout_hash_verified"])
                self.assertFalse(failure["holdout_records_opened_or_attempted"])
                self.assertFalse(failure["inference_attempted"])
                self.assertFalse(failure["automatic_retry_allowed"])
                self.assertFalse((output / "evaluation_summary.json").exists())
                with self.assertRaises(FileExistsError):
                    runner.reserve_output(output.parent / "new-output-name")

    def test_inference_failure_preserves_access_marker_and_failure_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = FakeWorkspace(directory)
            with fixture.activated():
                inputs = runner.check_inputs()
                with mock.patch.object(runner, "infer_scores", side_effect=RuntimeError("Synthetic inference failure")):
                    with self.assertRaises(RuntimeError):
                        runner.evaluate_holdout(*inputs)
                output = fixture.session / "holdout" / inputs[0]["holdout_output_name"]
                failure = json.loads((output / "failure.json").read_text(encoding="utf-8"))
                self.assertTrue(failure["holdout_access_committed"])
                self.assertTrue(failure["holdout_hash_attempted"])
                self.assertTrue(failure["holdout_hash_verified"])
                self.assertTrue(failure["holdout_records_opened_or_attempted"])
                self.assertTrue(failure["inference_attempted"])
                self.assertTrue(failure["preserve_directory"])
                self.assertFalse(failure["automatic_retry_allowed"])
                self.assertTrue((output.parent / "winner-holdout-opened.json").exists())


class CliModeTests(unittest.TestCase):
    def fake_inputs(self):
        protocol = fake_protocol()
        audit = {
            "status": "SYNTHETIC_HOLDOUT_INPUT_CHECK", "verified_sha256": {},
            "holdout_records_opened": False, "holdout_file_hashed": False,
            "model_loaded": False, "inference_performed": False, "fit_performed": False,
            "threshold_selected": False, "winner_only": True,
        }
        return protocol, fake_freeze(protocol), ENCODER, helpers, audit

    def test_mode_is_required_before_any_input_check(self):
        with mock.patch.object(runner, "check_inputs") as check, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                runner.main([])
        self.assertEqual(caught.exception.code, 2)
        check.assert_not_called()

    def test_modes_are_mutually_exclusive(self):
        with mock.patch.object(runner, "check_inputs") as check, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                runner.main(["--check-only", "--evaluate-holdout"])
        self.assertEqual(caught.exception.code, 2)
        check.assert_not_called()

    def test_policy_and_training_modes_are_not_available(self):
        for flag in ("--score-policy", "--select-policy", "--train", "--fit"):
            with self.subTest(flag=flag), mock.patch.object(runner, "check_inputs") as check:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    runner.main([flag])
                self.assertEqual(caught.exception.code, 2)
                check.assert_not_called()

    def test_mocked_check_only_does_not_import_ml_read_holdout_or_write(self):
        original_import = __import__

        def forbid_ml(name, *args, **kwargs):
            if name.split(".", 1)[0] in ("numpy", "tensorflow"):
                raise AssertionError("Check-only must not import a model runtime")
            return original_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            before = list(session.rglob("*"))
            captured = io.StringIO()
            with (
                mock.patch.object(runner, "SESSION_ROOT", session),
                mock.patch.object(runner, "check_inputs", return_value=self.fake_inputs()) as check,
                mock.patch.object(runner, "evaluate_holdout", side_effect=AssertionError("No evaluation")) as evaluate,
                mock.patch.object(runner, "infer_scores", side_effect=AssertionError("No inference")) as infer,
                mock.patch.object(runner, "read_holdout_rows", side_effect=AssertionError("No holdout reads")) as read,
                mock.patch.object(runner, "reserve_output", side_effect=AssertionError("No output writes")) as reserve,
                mock.patch("builtins.__import__", side_effect=forbid_ml),
                contextlib.redirect_stdout(captured),
            ):
                runner.main(["--check-only"])
            check.assert_called_once_with()
            evaluate.assert_not_called()
            infer.assert_not_called()
            read.assert_not_called()
            reserve.assert_not_called()
            self.assertEqual(list(session.rglob("*")), before)
            audit = json.loads(captured.getvalue())
            self.assertEqual(audit["status"], "SYNTHETIC_HOLDOUT_INPUT_CHECK")
            self.assertFalse(audit["holdout_records_opened"])
            self.assertFalse(audit["model_loaded"])
            self.assertFalse(audit["inference_performed"])

    def test_explicit_evaluation_mode_dispatches_to_mocked_evaluator_only(self):
        inputs = self.fake_inputs()
        with (
            mock.patch.object(runner, "check_inputs", return_value=inputs) as check,
            mock.patch.object(runner, "evaluate_holdout") as evaluate,
            mock.patch.object(runner, "infer_scores", side_effect=AssertionError("No live inference")) as infer,
        ):
            runner.main(["--evaluate-holdout"])
        check.assert_called_once_with()
        evaluate.assert_called_once_with(*inputs)
        infer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
