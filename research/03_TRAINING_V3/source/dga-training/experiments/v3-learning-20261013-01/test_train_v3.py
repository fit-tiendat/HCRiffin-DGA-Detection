"""Synthetic, standard-library tests for the V3 learning trainer.

These tests never open project datasets or checkpoints, import TensorFlow/NumPy,
train a model, resolve domains, or evaluate any holdout. All test files belong
to TemporaryDirectory fixtures. Run them explicitly before training.
"""

import copy
import importlib.util
import builtins
import contextlib
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch


_SPEC = importlib.util.spec_from_file_location(
    "train_v3_under_test", Path(__file__).with_name("train_v3.py")
)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError("Cannot locate the sibling train_v3.py module")
trainer = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = trainer
_SPEC.loader.exec_module(trainer)


ENCODER = {
    "CHAR2IDX": {char: index for index, char in enumerate(
        "-.0123456789_abcdefghijklmnopqrstuvwxyz"
    )},
    "MAX_DOMAIN_LENGTH": 82,
    "SCORE_THRESHOLD": 0.5,
}


def synthetic_row(number=0, *, split="train", kind="dictionary", family="dict_a"):
    """Create a fictional .example string without network access."""
    negative = kind == "non_dga_proxy"
    return {
        "domain": f"sample{number}.example",
        "label": 0 if negative else 1,
        "kind": kind,
        "family": family,
        "origin": "new_proxy_snapshot" if negative else "new_generation",
        "split": split,
    }


def synthetic_cohort(specification, *, split="train"):
    rows = []
    for kind, family, count in specification:
        for _ in range(count):
            rows.append(synthetic_row(len(rows), split=split, kind=kind, family=family))
    return rows


def expected_counts(rows):
    return {
        "rows": len(rows),
        "labels": dict(Counter(str(row["label"]) for row in rows)),
        "kinds": dict(Counter(row["kind"] for row in rows)),
        "families": dict(Counter(row["family"] for row in rows)),
        "origins": dict(Counter(row["origin"] for row in rows)),
    }


class WeightTests(unittest.TestCase):
    def setUp(self):
        # Unequal row counts make an unweighted or per-row shortcut detectable.
        self.rows = synthetic_cohort([
            ("non_dga_proxy", "tranco", 9),
            ("character", "char_a", 1),
            ("character", "char_b", 3),
            ("dictionary", "dict_a", 2),
            ("dictionary", "dict_b", 5),
        ])

    def mass(self, rows, recipe):
        weights = trainer.build_sample_weights(rows, recipe)
        self.assertEqual(len(weights), len(rows))
        self.assertTrue(all(isinstance(value, float) and value > 0 for value in weights))
        self.assertAlmostEqual(sum(weights) / len(weights), 1.0, places=12)
        return trainer.summarize_weight_mass(rows, weights)

    def test_balanced_kind_and_family_mass_with_unequal_counts(self):
        mass = self.mass(self.rows, "balanced_kinds")
        self.assertAlmostEqual(mass["mean"], 1.0, places=12)
        self.assertAlmostEqual(mass["kinds"]["non_dga_proxy"], 0.5, places=12)
        self.assertAlmostEqual(mass["kinds"]["character"], 0.25, places=12)
        self.assertAlmostEqual(mass["kinds"]["dictionary"], 0.25, places=12)
        for family in ("char_a", "char_b", "dict_a", "dict_b"):
            self.assertAlmostEqual(mass["families"][family], 0.125, places=12)

    def test_variant_control_shares_positive_mass_per_family(self):
        mass = self.mass(self.rows, "v2_variant_control")
        self.assertAlmostEqual(mass["families"]["tranco"], 0.5, places=12)
        for family in ("char_a", "char_b", "dict_a", "dict_b"):
            self.assertAlmostEqual(mass["families"][family], 0.125, places=12)

    def test_control_ten_positive_families_gives_character_ten_percent(self):
        rows = synthetic_cohort(
            [("non_dga_proxy", "tranco", 13)]
            + [("character", f"char_{index}", index + 1) for index in range(2)]
            + [("dictionary", f"dict_{index}", index + 1) for index in range(8)]
        )
        mass = self.mass(rows, "v2_variant_control")
        self.assertAlmostEqual(mass["kinds"]["non_dga_proxy"], 0.5, places=12)
        self.assertAlmostEqual(mass["kinds"]["character"], 0.1, places=12)
        self.assertAlmostEqual(mass["kinds"]["dictionary"], 0.4, places=12)

    def test_balanced_dev_six_dictionary_and_two_character_families(self):
        rows = synthetic_cohort(
            [("non_dga_proxy", "tranco", 15)]
            + [("character", f"char_{index}", index + 1) for index in range(2)]
            + [("dictionary", f"dict_{index}", index + 1) for index in range(6)],
            split="dev",
        )
        mass = self.mass(rows, "balanced_kinds")
        self.assertAlmostEqual(mass["kinds"]["character"], 0.25, places=12)
        self.assertAlmostEqual(mass["kinds"]["dictionary"], 0.25, places=12)
        for index in range(2):
            self.assertAlmostEqual(mass["families"][f"char_{index}"], 0.125, places=12)
        for index in range(6):
            self.assertAlmostEqual(mass["families"][f"dict_{index}"], 0.25 / 6, places=12)

    def test_weighting_does_not_modify_records(self):
        before = copy.deepcopy(self.rows)
        trainer.build_sample_weights(self.rows, "balanced_kinds")
        self.assertEqual(self.rows, before)

    def test_unknown_recipe_is_rejected(self):
        with self.assertRaises(ValueError):
            trainer.build_sample_weights(self.rows, "unknown_recipe")

    def test_empty_rows_are_rejected(self):
        for recipe in ("balanced_kinds", "v2_variant_control"):
            with self.subTest(recipe=recipe), self.assertRaises(ValueError):
                trainer.build_sample_weights([], recipe)

    def test_missing_kind_is_rejected_for_balanced_recipe(self):
        for missing in ("non_dga_proxy", "character", "dictionary"):
            rows = [row for row in self.rows if row["kind"] != missing]
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                trainer.build_sample_weights(rows, "balanced_kinds")

    def test_control_requires_negative_and_positive_examples(self):
        for rows in (
            [row for row in self.rows if row["label"] == 1],
            [row for row in self.rows if row["label"] == 0],
        ):
            with self.subTest(labels=[row["label"] for row in rows]), self.assertRaises(ValueError):
                trainer.build_sample_weights(rows, "v2_variant_control")


class EncoderTests(unittest.TestCase):
    def write_source(self, directory, extra="", constants=None):
        constants = ENCODER if constants is None else constants
        path = Path(directory) / "synthetic_encoder.py"
        source = extra + "\n" + "\n".join(
            f"{name} = {value!r}" for name, value in constants.items()
        ) + "\n"
        path.write_text(source, encoding="utf-8")
        return path

    def test_encoder_preserves_legacy_hyphen_zero_and_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            result = trainer.extract_encoder(self.write_source(directory))
        self.assertEqual(result, ENCODER)
        self.assertEqual(result["CHAR2IDX"]["-"], 0)
        self.assertEqual(result["MAX_DOMAIN_LENGTH"], 82)
        self.assertEqual(result["SCORE_THRESHOLD"], 0.5)

    def test_encoder_extraction_never_executes_source(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "must_not_exist.txt"
            malicious = (
                "from pathlib import Path\n"
                f"Path({str(marker)!r}).write_text('executed', encoding='utf-8')\n"
                "raise RuntimeError('This source must never execute')\n"
            )
            result = trainer.extract_encoder(self.write_source(directory, malicious))
            self.assertEqual(result, ENCODER)
            self.assertFalse(marker.exists())

    def test_dynamic_encoder_expression_is_rejected_without_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_source(directory)
            path.write_text(
                "CHAR2IDX = dict(a=13)\nMAX_DOMAIN_LENGTH = 82\nSCORE_THRESHOLD = 0.5\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                trainer.extract_encoder(path)

    def test_missing_encoder_constant_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            constants = dict(ENCODER)
            constants.pop("MAX_DOMAIN_LENGTH")
            with self.assertRaises(ValueError):
                trainer.extract_encoder(self.write_source(directory, constants=constants))


class RecordTests(unittest.TestCase):
    def test_valid_record_preserves_optional_alias_and_group_fields(self):
        row = synthetic_row()
        row.update({
            "registrable_domain": row["domain"],
            "host_without_psl_suffix": "sample0",
            "generation_group_id": "fictional-group-0",
            "collection_group_id": None,
            "unneeded_annotation": "do not carry into learning rows",
        })
        result = trainer.validate_record(row, "train", ENCODER)
        for field in (
            "domain", "label", "kind", "family", "origin", "split",
            "registrable_domain", "host_without_psl_suffix",
            "generation_group_id", "collection_group_id",
        ):
            self.assertEqual(result[field], row[field])
        self.assertNotIn("unneeded_annotation", result)

    def test_validation_and_holdout_splits_are_rejected(self):
        for split in ("validation", "test", "policy_validation", "locked_holdout"):
            with self.subTest(split=split), self.assertRaises(ValueError):
                trainer.validate_record(synthetic_row(split=split), split, ENCODER)

    def test_record_declared_split_must_match_requested_split(self):
        with self.assertRaises(ValueError):
            trainer.validate_record(synthetic_row(split="dev"), "train", ENCODER)

    def test_label_and_kind_must_agree(self):
        for kind, label in (
            ("dictionary", 0), ("character", 0), ("non_dga_proxy", 1),
            ("unknown", 1), ("dictionary", True), ("dictionary", "1"),
        ):
            row = synthetic_row(kind=kind)
            row["label"] = label
            with self.subTest(kind=kind, label=label), self.assertRaises(ValueError):
                trainer.validate_record(row, "train", ENCODER)

    def test_invalid_domains_are_rejected(self):
        for domain in (
            "no_suffix", "sample.example.", " sample.example", "Sample.example",
            "sample\u00e9.example", "sample/example", "x" * 83 + ".example", "",
        ):
            row = synthetic_row()
            row["domain"] = domain
            with self.subTest(domain=domain), self.assertRaises(ValueError):
                trainer.validate_record(row, "train", ENCODER)

    def test_historical_replay_is_rejected_from_dev(self):
        row = synthetic_row(split="dev")
        row["origin"] = "historical_train_replay"
        with self.assertRaises(ValueError):
            trainer.validate_record(row, "dev", ENCODER)

    def test_historical_replay_is_permitted_only_in_train(self):
        row = synthetic_row()
        row["origin"] = "historical_train_replay"
        result = trainer.validate_record(row, "train", ENCODER)
        self.assertEqual(result["origin"], "historical_train_replay")

    def test_new_origin_must_match_positive_or_proxy_kind(self):
        for kind, origin in (
            ("dictionary", "new_proxy_snapshot"),
            ("non_dga_proxy", "new_generation"),
        ):
            row = synthetic_row(kind=kind)
            row["origin"] = origin
            with self.subTest(kind=kind, origin=origin), self.assertRaises(ValueError):
                trainer.validate_record(row, "train", ENCODER)


class LearningSplitTests(unittest.TestCase):
    def setUp(self):
        self.rows = synthetic_cohort([
            ("non_dga_proxy", "tranco", 2),
            ("character", "char_a", 1),
            ("dictionary", "dict_a", 1),
        ])

    def write_rows(self, directory, rows=None, name="train.jsonl"):
        path = Path(directory) / name
        rows = self.rows if rows is None else rows
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        return path

    def test_learning_split_accepts_matching_train_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            result = trainer.load_learning_split(
                self.write_rows(directory), "train", expected_counts(self.rows), ENCODER
            )
        self.assertEqual(result, self.rows)

    def test_learning_split_accepts_matching_dev_counts(self):
        rows = [{**row, "split": "dev"} for row in self.rows]
        with tempfile.TemporaryDirectory() as directory:
            result = trainer.load_learning_split(
                self.write_rows(directory, rows, "dev.jsonl"), "dev",
                expected_counts(rows), ENCODER,
            )
        self.assertEqual(result, rows)

    def test_all_manifest_count_categories_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_rows(directory)
            for category in ("rows", "labels", "kinds", "families", "origins"):
                counts = expected_counts(self.rows)
                if category == "rows":
                    counts[category] += 1
                else:
                    key = next(iter(counts[category]))
                    counts[category][key] += 1
                with self.subTest(category=category), self.assertRaises(ValueError):
                    trainer.load_learning_split(path, "train", counts, ENCODER)

    def test_non_learning_split_is_rejected_before_opening_file(self):
        with tempfile.TemporaryDirectory() as directory:
            for split in ("validation", "test", "policy_validation", "locked_holdout"):
                absent_path = Path(directory) / f"{split}.jsonl"
                with self.subTest(split=split), self.assertRaises(ValueError):
                    trainer.load_learning_split(
                        absent_path, split, expected_counts(self.rows), ENCODER
                    )
                self.assertFalse(absent_path.exists())

    def test_wrong_filename_is_rejected_before_opening_file(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("dev.jsonl", "policy_validation.jsonl", "locked_holdout.jsonl"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    trainer.load_learning_split(
                        Path(directory) / name, "train", expected_counts(self.rows), ENCODER
                    )

    def test_dev_file_with_replay_is_rejected(self):
        rows = [{**row, "split": "dev"} for row in self.rows]
        rows[0]["origin"] = "historical_train_replay"
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                trainer.load_learning_split(
                    self.write_rows(directory, rows, "dev.jsonl"), "dev",
                    expected_counts(rows), ENCODER,
                )


class OutputDirectoryTests(unittest.TestCase):
    def test_new_direct_child_of_session_runs_is_accepted_without_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "session"
            path = session / "runs" / "original_control"
            result = trainer.validate_output_dir(path, session)
            self.assertEqual(result, path.resolve())
            self.assertFalse(path.exists())

    def test_existing_empty_run_directory_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "session"
            path = session / "runs" / "original_control"
            path.mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                trainer.validate_output_dir(path, session)
            self.assertTrue(path.is_dir())

    def test_existing_result_file_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "session"
            path = session / "runs" / "original_control"
            path.mkdir(parents=True)
            marker = path / "old_checkpoint.txt"
            marker.write_text("old evidence", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                trainer.validate_output_dir(path, session)
            self.assertEqual(marker.read_text(encoding="utf-8"), "old evidence")

    def test_outside_nested_and_traversal_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = root / "session"
            for path in (
                root / "other_run", session / "other_run", session / "runs",
                session / "runs" / "nested" / "run",
                session / "runs" / ".." / "escaped_run",
            ):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    trainer.validate_output_dir(path, session)

    def test_existing_symlink_run_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "session"
            runs = session / "runs"
            runs.mkdir(parents=True)
            target = runs / "other_run"
            target.mkdir()
            path = runs / "original_control"
            try:
                path.symlink_to(target, target_is_directory=True)
            except (OSError, NotImplementedError) as error:
                self.skipTest(f"Creating a symlink is unavailable on this machine: {error}")
            with self.assertRaises((FileExistsError, ValueError)):
                trainer.validate_output_dir(path, session)
            self.assertTrue(target.is_dir())


class EpochAndModeTests(unittest.TestCase):
    def test_hash_check_detects_changed_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.txt"
            path.write_text("original", encoding="utf-8")
            original_hash = trainer.digest(path)
            self.assertEqual(trainer.verify_hash(path, original_hash), original_hash)
            path.write_text("changed", encoding="utf-8")
            with self.assertRaises(ValueError):
                trainer.verify_hash(path, original_hash)

    def test_approved_protocol_and_rejection_of_changed_settings(self):
        # This reads only the session config, never project datasets/models.
        approved = trainer.read_json(Path(__file__).with_name("training_protocol_v3.json"))
        trainer.validate_protocol(approved)
        for field, value in (("batch_size", 64), ("patience", 4),
                             ("seed", 20261016), ("from_logits", True),
                             ("initial_optimizer_state_reused", True),
                             ("fine_tuning", "head_only"), ("device", "GPU")):
            changed = copy.deepcopy(approved)
            changed["training"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                trainer.validate_protocol(changed)

    def test_threshold_is_unset_and_baselines_are_frozen(self):
        approved = trainer.read_json(Path(__file__).with_name("training_protocol_v3.json"))
        for v3_threshold, legacy_threshold in ((0.5, 0.5), (None, 0.6)):
            changed = copy.deepcopy(approved)
            changed["v3_threshold"] = v3_threshold
            changed["baseline_thresholds"]["legacy"] = legacy_threshold
            with self.subTest(v3_threshold=v3_threshold), self.assertRaises(ValueError):
                trainer.validate_protocol(changed)

    def test_epoch_metrics_must_be_finite(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaises(RuntimeError):
                trainer.validate_epoch_logs({"loss": 0.2, "val_loss": value})

    def test_epoch_requires_both_train_and_dev_loss(self):
        for logs in (None, {}, {"loss": 0.2}, {"val_loss": 0.2}):
            with self.subTest(logs=logs), self.assertRaises(RuntimeError):
                trainer.validate_epoch_logs(logs)

    def test_best_checkpoint_uses_dev_loss_and_earliest_tie(self):
        rows = [
            {"epoch": 3, "loss": 0.01, "val_loss": 0.4},
            {"epoch": 2, "loss": 0.8, "val_loss": 0.3},
            {"epoch": 1, "loss": 0.9, "val_loss": 0.3},
        ]
        self.assertEqual(trainer.choose_best_epoch(rows)["epoch"], 1)

    def test_empty_epoch_history_is_rejected(self):
        with self.assertRaises(ValueError):
            trainer.choose_best_epoch([])

    def test_cli_requires_explicit_mode_and_train_candidate(self):
        for arguments in ([], ["--train"], ["--train", "--check-only"],
                          ["--check-only", "--candidate", "original_control"]):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()):
                with patch.object(trainer, "check_inputs") as inputs:
                    with self.assertRaises(SystemExit) as error:
                        trainer.main(arguments)
                    self.assertEqual(error.exception.code, 2)
                    inputs.assert_not_called()

    def test_check_only_dispatch_never_trains_imports_ml_or_writes(self):
        # The input reader is mocked here; split whitelist/record reading is
        # exercised separately. This checks the CLI dispatch boundary itself.
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name.split(".")[0] in ("tensorflow", "numpy"):
                raise AssertionError("check-only must not import ML libraries")
            return original_import(name, *args, **kwargs)

        report = {"status": "PRETRAIN_CHECK_PASS", "training_started": False}
        output = io.StringIO()
        with patch.object(trainer, "check_inputs", return_value=(
                {"expected_versions": {}}, ENCODER, {}, report)), \
                patch.object(trainer, "collect_versions", return_value={}), \
                patch.object(trainer, "train_one") as fit, \
                patch.object(trainer.Path, "open", side_effect=AssertionError("Unexpected file open")), \
                patch.object(trainer.Path, "mkdir", side_effect=AssertionError("Unexpected directory write")), \
                patch.object(builtins, "__import__", side_effect=guarded_import), \
                contextlib.redirect_stdout(output):
            trainer.main(["--check-only"])
            fit.assert_not_called()
        self.assertEqual(json.loads(output.getvalue())["status"], "PRETRAIN_CHECK_PASS")


if __name__ == "__main__":
    unittest.main()
