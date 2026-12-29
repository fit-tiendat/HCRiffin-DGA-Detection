"""Synthetic numerical tests for V3 policy selection.

No real dataset, checkpoint, TensorFlow/NumPy, training, inference, holdout, or
network access is needed. The sibling selector must import stdlib only.
"""

import copy
import contextlib
import importlib.util
import io
import json
import math
import sys
import tempfile
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path
from unittest import mock


_SPEC = importlib.util.spec_from_file_location(
    "select_policy_v3_under_test", Path(__file__).with_name("select_policy_v3.py")
)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError("Cannot locate the sibling select_policy_v3.py module")
selector = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = selector
_SPEC.loader.exec_module(selector)


ENCODER = {
    "CHAR2IDX": {char: index for index, char in enumerate(
        "-.0123456789_abcdefghijklmnopqrstuvwxyz"
    )},
    "MAX_DOMAIN_LENGTH": 82,
    "SCORE_THRESHOLD": 0.5,
}


def cohort(specification):
    """Return fake .example rows and scores in an explicit, stable order."""
    rows, scores = [], []
    for kind, family, family_scores in specification:
        for score in family_scores:
            rows.append({
                "domain": f"sample{len(rows)}.example",
                "label": 0 if kind == "non_dga_proxy" else 1,
                "kind": kind,
                "family": family,
                "split": "policy_validation",
                "origin": "new_proxy_snapshot" if kind == "non_dga_proxy" else "new_generation",
            })
            scores.append(score)
    return rows, scores


def minimal_cohort():
    return cohort([
        ("non_dga_proxy", "tranco", [0.1]),
        ("character", "char_a", [0.7]),
        ("dictionary", "dict_a", [0.8]),
    ])


def exact_macro(metrics):
    value = metrics["dictionary"]["macro_exact"]
    return Fraction(value["numerator"], value["denominator"])


def expected_counts(rows):
    return {
        "rows": len(rows),
        "labels": dict(Counter(str(row["label"]) for row in rows)),
        "kinds": dict(Counter(row["kind"] for row in rows)),
        "families": dict(Counter(row["family"] for row in rows)),
        "origins": dict(Counter(row["origin"] for row in rows)),
    }


def best_result(rows, scores, threshold=0.5):
    return {
        "threshold": threshold,
        "threshold_hex": threshold.hex(),
        "metrics": selector.metrics_at_threshold(rows, scores, threshold),
        "gates": {
            "fpr": True, "character": True, "dictionary_micro": True,
            "dictionary_macro": True, "eligible": True,
        },
    }


class ScoreValidationTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.scores = minimal_cohort()

    def test_valid_scores_are_normalized_to_floats(self):
        result = selector.validate_scores(self.rows, [0, 1, 0.5])
        self.assertEqual(result, [0.0, 1.0, 0.5])
        self.assertTrue(all(type(value) is float for value in result))

    def test_score_length_must_match_rows(self):
        for scores in ([], self.scores[:-1], self.scores + [0.2]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                selector.validate_scores(self.rows, scores)

    def test_nonfinite_out_of_range_or_nonnumeric_score_is_rejected(self):
        for value in (
            float("nan"), float("inf"), -float("inf"), -0.1, 1.1,
            True, "0.5", None,
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                selector.validate_scores(self.rows, [value, 0.7, 0.8])

    def test_inconsistent_label_kind_and_boolean_label_are_rejected(self):
        for index, value in ((0, 1), (1, 0), (2, True), (2, "1")):
            rows = copy.deepcopy(self.rows)
            rows[index]["label"] = value
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                selector.validate_scores(rows, self.scores)

    def test_every_required_kind_must_be_present(self):
        for missing in ("non_dga_proxy", "character", "dictionary"):
            indexes = [index for index, row in enumerate(self.rows) if row["kind"] != missing]
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                selector.validate_scores(
                    [self.rows[index] for index in indexes],
                    [self.scores[index] for index in indexes],
                )

    def test_family_cannot_be_assigned_to_two_kinds(self):
        rows = copy.deepcopy(self.rows)
        rows[1]["family"] = rows[2]["family"] = "shared_family"
        with self.assertRaises(ValueError):
            selector.validate_scores(rows, self.scores)


class MetricsTests(unittest.TestCase):
    def test_confusion_matrix_uses_inclusive_threshold(self):
        rows, scores = cohort([
            ("non_dga_proxy", "tranco", [0.49, 0.5]),
            ("character", "char_a", [0.5, 0.49]),
            ("dictionary", "dict_a", [0.5, 0.49]),
        ])
        metrics = selector.metrics_at_threshold(rows, scores, 0.5)
        self.assertEqual(metrics["confusion_matrix"], {
            "true_negative": 1, "false_positive": 1,
            "false_negative": 2, "true_positive": 2,
        })
        self.assertEqual(metrics["non_dga_proxy"]["support"], 2)
        self.assertEqual(metrics["character"]["true_positive"], 1)
        self.assertEqual(metrics["dictionary"]["true_positive"], 1)

    def test_zero_tiny_and_one_thresholds_have_distinct_boundaries(self):
        rows, scores = cohort([
            ("non_dga_proxy", "tranco", [0.0]),
            ("character", "char_a", [0.0]),
            ("dictionary", "dict_a", [1.0]),
        ])
        zero = selector.metrics_at_threshold(rows, scores, 0.0)
        tiny = selector.metrics_at_threshold(rows, scores, math.nextafter(0.0, math.inf))
        one = selector.metrics_at_threshold(rows, scores, 1.0)
        above_one = selector.metrics_at_threshold(rows, scores, math.nextafter(1.0, math.inf))
        self.assertEqual(zero["non_dga_proxy"]["false_positive"], 1)
        self.assertEqual(zero["character"]["true_positive"], 1)
        self.assertEqual(tiny["non_dga_proxy"]["false_positive"], 0)
        self.assertEqual(tiny["character"]["true_positive"], 0)
        self.assertEqual(one["dictionary"]["true_positive"], 1)
        self.assertEqual(above_one["dictionary"]["true_positive"], 0)

    def test_dictionary_macro_uses_equal_family_mass_and_exact_fraction(self):
        rows, scores = cohort([
            ("non_dga_proxy", "tranco", [0.1, 0.1]),
            ("character", "char_a", [0.9]),
            ("dictionary", "dict_small", [0.9]),
            ("dictionary", "dict_large", [0.9, 0.1, 0.1]),
        ])
        metrics = selector.metrics_at_threshold(rows, scores, 0.5)
        self.assertEqual(metrics["dictionary"]["support"], 4)
        self.assertEqual(metrics["dictionary"]["true_positive"], 2)
        self.assertEqual(metrics["dictionary"]["micro_recall"], 0.5)
        self.assertEqual(exact_macro(metrics), Fraction(2, 3))
        self.assertAlmostEqual(metrics["dictionary"]["macro_recall"], 2 / 3)
        self.assertEqual(metrics["by_family"]["dict_large"]["support"], 3)
        self.assertEqual(metrics["by_family"]["dict_large"]["true_positive"], 1)

    def test_metrics_are_raw_counts_even_when_training_weight_field_is_present(self):
        rows, scores = minimal_cohort()
        ordinary = selector.metrics_at_threshold(rows, scores, 0.5)
        for index, row in enumerate(rows):
            row["sample_weight"] = 1000.0 if index == 0 else 0.001
        annotated = selector.metrics_at_threshold(rows, scores, 0.5)
        self.assertEqual(annotated, ordinary)
        self.assertEqual(annotated["non_dga_proxy"]["support"], 1)

    def test_threshold_nonfinite_is_rejected(self):
        rows, scores = minimal_cohort()
        for threshold in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                selector.metrics_at_threshold(rows, scores, threshold)


class WilsonIntervalTests(unittest.TestCase):
    def test_zero_and_all_success_intervals_stay_within_probability_range(self):
        zero = selector.wilson_interval(0, 100)
        all_success = selector.wilson_interval(100, 100)
        self.assertAlmostEqual(zero[0], 0.0, places=12)
        self.assertGreater(zero[1], 0.0)
        self.assertLess(all_success[0], 1.0)
        self.assertAlmostEqual(all_success[1], 1.0, places=12)

    def test_one_percent_point_estimate_has_upper_interval_above_one_percent(self):
        lower, upper = selector.wilson_interval(150, 15000)
        self.assertGreater(lower, 0.0)
        self.assertLess(lower, 0.01)
        self.assertGreater(upper, 0.01)
        self.assertLess(upper, 1.0)

    def test_symmetric_half_success_interval(self):
        lower, upper = selector.wilson_interval(50, 100)
        self.assertAlmostEqual(lower + upper, 1.0, places=12)
        self.assertLess(lower, 0.5)
        self.assertGreater(upper, 0.5)


class GateTests(unittest.TestCase):
    def test_all_four_gates_allow_equality(self):
        rows, scores = minimal_cohort()
        metrics = selector.metrics_at_threshold(rows, scores, 0.5)
        self.assertEqual(selector.gate_results(metrics, metrics, metrics), {
            "fpr": True, "character": True, "dictionary_micro": True,
            "dictionary_macro": True, "eligible": True,
        })

    def test_fpr_gate_allows_exactly_150_of_15000_and_rejects_151(self):
        rows, scores = cohort([
            ("non_dga_proxy", "tranco", [0.9] * 150 + [0.1] * 14850),
            ("character", "char_a", [0.9]),
            ("dictionary", "dict_a", [0.9]),
        ])
        baseline = selector.metrics_at_threshold(rows, scores, 0.5)
        allowed = selector.gate_results(baseline, baseline, baseline)
        scores[150] = 0.9
        above = selector.metrics_at_threshold(rows, scores, 0.5)
        rejected = selector.gate_results(above, baseline, baseline)
        self.assertEqual(baseline["non_dga_proxy"]["false_positive"], 150)
        self.assertEqual(baseline["non_dga_proxy"]["fpr"], 0.01)
        self.assertTrue(allowed["fpr"])
        self.assertTrue(allowed["eligible"])
        self.assertEqual(above["non_dga_proxy"]["false_positive"], 151)
        self.assertFalse(rejected["fpr"])
        self.assertFalse(rejected["eligible"])

    def tradeoff(self):
        rows, macro_scores = cohort([
            ("non_dga_proxy", "tranco", [0.1, 0.1]),
            ("character", "char_a", [0.9]),
            ("dictionary", "dict_small", [0.9]),
            ("dictionary", "dict_large", [0.9, 0.1, 0.1]),
        ])
        micro_scores = [0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.9]
        macro = selector.metrics_at_threshold(rows, macro_scores, 0.5)
        micro = selector.metrics_at_threshold(rows, micro_scores, 0.5)
        return rows, macro, micro

    def test_dictionary_micro_pass_does_not_override_macro_failure(self):
        _, macro_baseline, micro_candidate = self.tradeoff()
        gates = selector.gate_results(micro_candidate, macro_baseline, macro_baseline)
        self.assertTrue(gates["dictionary_micro"])
        self.assertFalse(gates["dictionary_macro"])
        self.assertFalse(gates["eligible"])

    def test_dictionary_macro_pass_does_not_override_micro_failure(self):
        _, macro_candidate, micro_baseline = self.tradeoff()
        gates = selector.gate_results(macro_candidate, micro_baseline, micro_baseline)
        self.assertTrue(gates["dictionary_macro"])
        self.assertFalse(gates["dictionary_micro"])
        self.assertFalse(gates["eligible"])

    def test_character_uses_legacy_reference(self):
        rows, baseline_scores = minimal_cohort()
        legacy = selector.metrics_at_threshold(rows, baseline_scores, 0.5)
        candidate = selector.metrics_at_threshold(rows, [0.1, 0.1, 0.8], 0.5)
        gates = selector.gate_results(candidate, legacy, legacy)
        self.assertTrue(gates["fpr"])
        self.assertTrue(gates["dictionary_micro"])
        self.assertTrue(gates["dictionary_macro"])
        self.assertFalse(gates["character"])
        self.assertFalse(gates["eligible"])

    def test_baseline_with_different_cohort_denominators_is_rejected(self):
        rows, scores = minimal_cohort()
        candidate = selector.metrics_at_threshold(rows, scores, 0.5)
        other_rows, other_scores = cohort([
            ("non_dga_proxy", "tranco", [0.1, 0.1]),
            ("character", "char_a", [0.7]),
            ("dictionary", "dict_a", [0.8]),
        ])
        other = selector.metrics_at_threshold(other_rows, other_scores, 0.5)
        with self.assertRaises(ValueError):
            selector.gate_results(candidate, other, candidate)


class SweepTests(unittest.TestCase):
    def test_sweep_removes_whole_score_ties_using_nextafter_and_never_forces_half(self):
        rows, scores = cohort([
            ("non_dga_proxy", "tranco", [0.3, 0.3]),
            ("character", "char_a", [0.7]),
            ("dictionary", "dict_a", [0.8]),
        ])
        baseline = selector.metrics_at_threshold(rows, scores, 0.5)
        best, points = selector.sweep_thresholds(rows, scores, baseline, baseline)
        expected = [0.0] + [math.nextafter(value, math.inf) for value in (0.3, 0.7, 0.8)]
        self.assertEqual([point["threshold"] for point in points], expected)
        self.assertEqual(best["threshold"], math.nextafter(0.3, math.inf))
        self.assertEqual(best["threshold_hex"], best["threshold"].hex())
        self.assertNotEqual(best["threshold"], 0.5)
        self.assertTrue(best["gates"]["eligible"])
        self.assertEqual(best["metrics"]["non_dga_proxy"]["false_positive"], 0)

    def test_positive_negative_tie_is_inseparable_and_produces_no_feasible_policy(self):
        rows, scores = cohort([
            ("non_dga_proxy", "tranco", [0.6, 0.6]),
            ("character", "char_a", [0.6]),
            ("dictionary", "dict_a", [0.6]),
        ])
        reference_scores = [0.0, 0.0, 1.0, 1.0]
        baseline = selector.metrics_at_threshold(rows, reference_scores, 0.5)
        best, points = selector.sweep_thresholds(rows, scores, baseline, baseline)
        self.assertIsNone(best)
        self.assertEqual([point["threshold"] for point in points], [
            0.0, math.nextafter(0.6, math.inf),
        ])

    def test_sweep_keeps_zero_and_one_score_boundaries(self):
        rows, scores = cohort([
            ("non_dga_proxy", "tranco", [0.0]),
            ("character", "char_a", [1.0]),
            ("dictionary", "dict_a", [1.0]),
        ])
        baseline = selector.metrics_at_threshold(rows, scores, 0.5)
        best, points = selector.sweep_thresholds(rows, scores, baseline, baseline)
        self.assertEqual([point["threshold"] for point in points], [
            0.0, math.nextafter(0.0, math.inf), math.nextafter(1.0, math.inf),
        ])
        self.assertEqual(best["threshold"], math.nextafter(0.0, math.inf))

    def test_sweep_selected_metrics_equal_direct_inclusive_evaluation(self):
        rows, scores = minimal_cohort()
        baseline = selector.metrics_at_threshold(rows, scores, 0.5)
        best, _ = selector.sweep_thresholds(rows, scores, baseline, baseline)
        direct = selector.metrics_at_threshold(rows, scores, best["threshold"])
        self.assertEqual(best["metrics"], direct)


class WinnerTests(unittest.TestCase):
    def test_all_failed_candidates_produce_no_winner(self):
        self.assertIsNone(selector.select_winner({
            "original_control": None,
            "original_balanced_kinds": None,
            "v2_balanced_kinds": None,
        }))

    def test_candidate_id_tie_precedes_threshold_tie_break(self):
        rows, scores = minimal_cohort()
        winner = selector.select_winner({
            "z_candidate": best_result(rows, scores, 0.4),
            "a_candidate": best_result(rows, scores, 0.6),
        })
        self.assertEqual(winner["candidate_id"], "a_candidate")
        self.assertEqual(winner["threshold"], 0.6)

    def test_lower_false_positive_count_precedes_candidate_id(self):
        rows, scores = cohort([
            ("non_dga_proxy", "tranco", [0.1] * 100),
            ("character", "char_a", [0.9]),
            ("dictionary", "dict_a", [0.9]),
        ])
        worse_scores = scores.copy()
        worse_scores[0] = 0.9
        winner = selector.select_winner({
            "a_more_fp": best_result(rows, worse_scores),
            "z_zero_fp": best_result(rows, scores),
        })
        self.assertEqual(winner["candidate_id"], "z_zero_fp")

    def test_dictionary_macro_precedes_micro(self):
        rows, macro_scores = cohort([
            ("non_dga_proxy", "tranco", [0.1, 0.1]),
            ("character", "char_a", [0.9]),
            ("dictionary", "dict_small", [0.9]),
            ("dictionary", "dict_large", [0.9, 0.1, 0.1]),
        ])
        micro_scores = [0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.9]
        winner = selector.select_winner({
            "a_higher_micro": best_result(rows, micro_scores),
            "z_higher_macro": best_result(rows, macro_scores),
        })
        self.assertEqual(winner["candidate_id"], "z_higher_macro")
        self.assertEqual(exact_macro(winner["metrics"]), Fraction(2, 3))

    def test_dictionary_micro_breaks_equal_macro_tie(self):
        rows, low_micro_scores = cohort([
            ("non_dga_proxy", "tranco", [0.1]),
            ("character", "char_a", [0.9]),
            ("dictionary", "dict_small", [0.9]),
            ("dictionary", "dict_large", [0.1, 0.1, 0.1]),
        ])
        high_micro_scores = [0.1, 0.9, 0.1, 0.9, 0.9, 0.9]
        low = best_result(rows, low_micro_scores)
        high = best_result(rows, high_micro_scores)
        self.assertEqual(exact_macro(low["metrics"]), exact_macro(high["metrics"]))
        winner = selector.select_winner({"a_low_micro": low, "z_high_micro": high})
        self.assertEqual(winner["candidate_id"], "z_high_micro")


class PairedComparisonTests(unittest.TestCase):
    def test_paired_correctness_counts_include_negative_label_direction(self):
        rows, baseline = cohort([
            ("non_dga_proxy", "tranco", [0.9, 0.1]),
            ("character", "char_a", [0.1, 0.9]),
            ("dictionary", "dict_a", [0.1, 0.9]),
        ])
        candidate = [0.1, 0.9, 0.9, 0.9, 0.1, 0.1]
        counts = selector.paired_counts(rows, baseline, candidate, 0.5, 0.5)
        self.assertEqual(counts["all"], {
            "support": 6, "baseline_wrong_candidate_right": 2,
            "baseline_right_candidate_wrong": 2, "both_correct": 1, "both_wrong": 1,
        })
        self.assertEqual(counts["non_dga_proxy"]["baseline_wrong_candidate_right"], 1)
        self.assertEqual(counts["non_dga_proxy"]["baseline_right_candidate_wrong"], 1)
        self.assertEqual(counts["character"]["both_correct"], 1)
        self.assertEqual(counts["dictionary"]["both_wrong"], 1)

    def test_paired_comparison_uses_each_models_frozen_threshold(self):
        rows, scores = cohort([
            ("non_dga_proxy", "tranco", [0.6]),
            ("character", "char_a", [0.8]),
            ("dictionary", "dict_a", [0.8]),
        ])
        counts = selector.paired_counts(rows, scores, scores, 0.5, 0.7)
        self.assertEqual(counts["all"]["baseline_wrong_candidate_right"], 1)
        self.assertEqual(counts["all"]["both_correct"], 2)
        self.assertEqual(counts["all"]["baseline_right_candidate_wrong"], 0)


class PolicyRecordTests(unittest.TestCase):
    def setUp(self):
        self.rows, _ = minimal_cohort()

    def write_rows(self, directory, rows=None, name="policy_validation.jsonl"):
        path = Path(directory) / name
        rows = self.rows if rows is None else rows
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
        return path

    def test_valid_policy_records_and_negative_rank_band_are_preserved(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["rank_band"] = 5
        with tempfile.TemporaryDirectory() as directory:
            result = selector.read_policy_rows(
                self.write_rows(directory, rows), expected_counts(rows), ENCODER
            )
        self.assertEqual(result, rows)

    def test_non_policy_filename_is_rejected_before_file_open(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("train.jsonl", "dev.jsonl", "test.jsonl", "locked_holdout.jsonl"):
                absent = Path(directory) / name
                with self.subTest(name=name), self.assertRaises(ValueError):
                    selector.read_policy_rows(absent, expected_counts(self.rows), ENCODER)
                self.assertFalse(absent.exists())

    def test_wrong_record_role_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for split in ("train", "dev", "locked_holdout", None):
                rows = copy.deepcopy(self.rows)
                rows[0]["split"] = split
                with self.subTest(split=split), self.assertRaises(ValueError):
                    selector.read_policy_rows(
                        self.write_rows(directory, rows), expected_counts(rows), ENCODER
                    )

    def test_historical_replay_and_mismatched_new_origins_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for index, origin in (
                (0, "historical_train_replay"), (1, "historical_train_replay"),
                (0, "new_generation"), (1, "new_proxy_snapshot"),
            ):
                rows = copy.deepcopy(self.rows)
                rows[index]["origin"] = origin
                with self.subTest(index=index, origin=origin), self.assertRaises(ValueError):
                    selector.read_policy_rows(
                        self.write_rows(directory, rows), expected_counts(rows), ENCODER
                    )

    def test_every_pinned_count_category_is_checked(self):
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
                    selector.read_policy_rows(path, counts, ENCODER)

    def test_noncanonical_or_unsupported_domain_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for domain in (
                "no_suffix", "sample.example.", " sample.example", "Sample.example",
                "sample\u00e9.example", "sample/example", "x" * 83 + ".example", "",
            ):
                rows = copy.deepcopy(self.rows)
                rows[0]["domain"] = domain
                with self.subTest(domain=domain), self.assertRaises(ValueError):
                    selector.read_policy_rows(
                        self.write_rows(directory, rows), expected_counts(rows), ENCODER
                    )

    def test_duplicate_domains_are_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[1]["domain"] = rows[0]["domain"]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                selector.read_policy_rows(
                    self.write_rows(directory, rows), expected_counts(rows), ENCODER
                )

    def test_rank_band_must_be_negative_integer_one_through_five(self):
        with tempfile.TemporaryDirectory() as directory:
            for index, band in ((0, 0), (0, 6), (0, True), (0, "1"), (1, 1)):
                rows = copy.deepcopy(self.rows)
                rows[index]["rank_band"] = band
                with self.subTest(index=index, band=band), self.assertRaises(ValueError):
                    selector.read_policy_rows(
                        self.write_rows(directory, rows), expected_counts(rows), ENCODER
                    )

    def test_extra_annotations_do_not_enter_saved_record_identity(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["comment"] = "synthetic annotation"
        with tempfile.TemporaryDirectory() as directory:
            result = selector.read_policy_rows(
                self.write_rows(directory, rows), expected_counts(rows), ENCODER
            )
        self.assertEqual(result, self.rows)


class PolicyOutputTests(unittest.TestCase):
    def test_checking_new_direct_child_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "session"
            output = session / "policy" / "scores-new"
            self.assertEqual(
                selector.reserve_output(output, session, create=False), output.resolve()
            )
            self.assertFalse(output.exists())
            self.assertFalse(session.exists())

    def test_existing_empty_directory_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "session"
            output = session / "policy" / "scores-old"
            output.mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                selector.reserve_output(output, session)
            self.assertTrue(output.is_dir())

    def test_existing_result_contents_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "session"
            output = session / "policy" / "scores-old"
            output.mkdir(parents=True)
            marker = output / "old_evidence.txt"
            marker.write_text("preserve this", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                selector.reserve_output(output, session, create=True)
            self.assertEqual(marker.read_text(encoding="utf-8"), "preserve this")

    def test_outside_nested_or_traversal_target_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = root / "session"
            for path in (
                root / "other", session / "runs" / "run", session / "policy",
                session / "policy" / "nested" / "result",
                session / "policy" / ".." / "escaped",
            ):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    selector.reserve_output(path, session)

    def test_existing_or_broken_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory) / "session"
            policy = session / "policy"
            policy.mkdir(parents=True)
            target = policy / "target"
            output = policy / "scores-new"
            try:
                output.symlink_to(target, target_is_directory=True)
            except (OSError, NotImplementedError) as error:
                self.skipTest(f"Symlink creation unavailable on this machine: {error}")
            with self.assertRaises(FileExistsError):
                selector.reserve_output(output, session)
            self.assertFalse(target.exists())


class CliModeTests(unittest.TestCase):
    def fake_inputs(self):
        rows, _ = minimal_cohort()
        return (
            {"score_output_name": "scores-new", "selection_output_name": "selection-new"},
            ENCODER, rows,
            {
                "status": "SYNTHETIC_CHECK_ONLY", "verified_sha256": {},
                "model_loaded": False, "inference_performed": False, "fit_performed": False,
                "locked_holdout_records_opened": False, "threshold_selected": False,
            },
        )

    def test_cli_requires_an_explicit_mode_before_checking_inputs(self):
        with mock.patch.object(selector, "check_inputs") as check, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                selector.main([])
            self.assertEqual(caught.exception.code, 2)
            check.assert_not_called()

    def test_cli_modes_are_mutually_exclusive(self):
        with mock.patch.object(selector, "check_inputs") as check, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                selector.main(["--check-only", "--score-policy"])
            self.assertEqual(caught.exception.code, 2)
            check.assert_not_called()

    def test_mocked_check_only_does_not_import_ml_call_scoring_or_create_files(self):
        original_import = __import__

        def refuse_ml_import(name, *args, **kwargs):
            if name.split(".", 1)[0] in ("numpy", "tensorflow"):
                raise AssertionError("Check-only must not import ML runtimes")
            return original_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            before = list(session.rglob("*"))
            captured = io.StringIO()
            with (
                mock.patch.object(selector, "SESSION_ROOT", session),
                mock.patch.object(selector, "check_inputs", return_value=self.fake_inputs()) as check,
                mock.patch.object(selector, "score_policy", side_effect=AssertionError("No scoring")) as score,
                mock.patch.object(selector, "select_policy", side_effect=AssertionError("No selection")) as select,
                mock.patch.object(selector, "reserve_output", side_effect=AssertionError("No output reservation")) as reserve,
                mock.patch.object(selector, "write_json", side_effect=AssertionError("No writes")) as write,
                mock.patch.object(selector, "write_jsonl", side_effect=AssertionError("No writes")) as write_lines,
                mock.patch("builtins.__import__", side_effect=refuse_ml_import),
                contextlib.redirect_stdout(captured),
            ):
                selector.main(["--check-only"])
            check.assert_called_once_with()
            score.assert_not_called()
            select.assert_not_called()
            reserve.assert_not_called()
            write.assert_not_called()
            write_lines.assert_not_called()
            self.assertEqual(list(session.rglob("*")), before)
            audit = json.loads(captured.getvalue())
            self.assertEqual(audit["status"], "SYNTHETIC_CHECK_ONLY")
            self.assertFalse(audit["model_loaded"])
            self.assertFalse(audit["inference_performed"])
            self.assertFalse(audit["fit_performed"])
            self.assertFalse(audit["locked_holdout_records_opened"])
            self.assertFalse(audit["threshold_selected"])
            self.assertFalse(audit["score_output_exists"])
            self.assertFalse(audit["selection_output_exists"])

    def test_explicit_score_mode_dispatches_only_to_mocked_scoring(self):
        inputs = self.fake_inputs()
        with (
            mock.patch.object(selector, "check_inputs", return_value=inputs),
            mock.patch.object(selector, "score_policy") as score,
            mock.patch.object(selector, "select_policy") as select,
        ):
            selector.main(["--score-policy"])
        score.assert_called_once_with(*inputs)
        select.assert_not_called()

    def test_explicit_selection_mode_dispatches_only_to_mocked_selection(self):
        inputs = self.fake_inputs()
        with (
            mock.patch.object(selector, "check_inputs", return_value=inputs),
            mock.patch.object(selector, "score_policy") as score,
            mock.patch.object(selector, "select_policy") as select,
        ):
            selector.main(["--select-policy"])
        score.assert_not_called()
        select.assert_called_once_with(inputs[0], inputs[2], inputs[3])


class SavedScoreAndFreezeTests(unittest.TestCase):
    def fixture(self, session):
        rows, _ = minimal_cohort()
        matrix = {key: [0.0, 1.0, 1.0] if key in ("legacy", "v2") else [0.5, 0.5, 0.5]
                  for key in selector.MODEL_IDS}
        protocol = {
            "score_output_name": "synthetic-scores", "selection_output_name": "synthetic-selection",
            "models": {key: {"sha256": "f" * 64} for key in selector.MODEL_IDS},
            "baseline_thresholds": {"legacy": 0.5, "v2": 0.9293439388275148},
            "limitations": ["Synthetic fixture only"],
        }
        audit = {"record_identity_sha256": selector.record_identity(rows),
                 "policy_sha256": "a" * 64, "encoder_sha256": "b" * 64,
                 "policy_protocol_sha256": "c" * 64, "selection_script_sha256": "d" * 64,
                 "versions": {"python": "synthetic"}}
        score_root = session / "policy" / protocol["score_output_name"]
        score_root.mkdir(parents=True)
        payload = [{"record": row, "scores": {key: matrix[key][index] for key in selector.MODEL_IDS}}
                   for index, row in enumerate(rows)]
        selector.write_jsonl(score_root / "policy_scores.jsonl", payload)
        manifest = {"status": "POLICY_SCORES_SAVED_NOT_SELECTED", "rows": len(rows),
                    "model_sha256": {key: "f" * 64 for key in selector.MODEL_IDS},
                    "comparison": ">=", "score_dtype": "float64", "versions": audit["versions"],
                    "inference_performed": True, "fit_performed": False,
                    "locked_holdout_records_opened": False, "threshold_selected": False,
                    "score_file_sha256": selector.digest(score_root / "policy_scores.jsonl"),
                    **{key: audit[key] for key in ("record_identity_sha256", "policy_sha256", "encoder_sha256",
                                                 "policy_protocol_sha256", "selection_script_sha256")}}
        selector.write_json(score_root / "score_manifest.json", manifest)
        return protocol, rows, audit, matrix, payload, manifest, score_root

    def rewrite_cache(self, score_root, payload, manifest):
        # Mutate ONLY this fake cache. Updating its hash lets tests check semantic
        # validation independently of the earlier byte-level hash guard.
        path = score_root / "policy_scores.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in payload), encoding="utf-8")
        manifest["score_file_sha256"] = selector.digest(path)
        (score_root / "score_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def test_float64_threshold_json_roundtrip_preserves_nextafter_cut(self):
        rows, scores = minimal_cohort()
        threshold = math.nextafter(0.1, math.inf)
        restored = json.loads(json.dumps({"threshold": threshold}))["threshold"]
        self.assertEqual(restored.hex(), threshold.hex())
        self.assertEqual(selector.metrics_at_threshold(rows, scores, restored)["non_dga_proxy"]["false_positive"], 0)
        self.assertEqual(selector.metrics_at_threshold(rows, scores, 0.1)["non_dga_proxy"]["false_positive"], 1)

    def test_duplicate_json_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fake.json"
            path.write_text('{"score": 0.1, "score": 0.9}', encoding="utf-8")
            with self.assertRaises(ValueError):
                selector.read_json(path)

    def test_ineligible_result_is_not_accepted_by_winner_selector(self):
        rows, scores = minimal_cohort()
        best = best_result(rows, scores)
        best["gates"]["eligible"] = False
        with self.assertRaises(ValueError):
            selector.select_winner({"candidate": best})

    def test_saved_matrix_reads_correct_order_labels_and_all_five_models(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            protocol, rows, audit, matrix, _, _, _ = self.fixture(session)
            with mock.patch.object(selector, "SESSION_ROOT", session):
                loaded, hashes = selector.read_saved_scores(protocol, rows, audit)
            self.assertEqual(loaded, matrix)
            self.assertEqual(set(hashes), {"score_file_sha256", "score_manifest_sha256"})

    def test_saved_matrix_rejects_wrong_order_even_when_file_hash_is_updated(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            protocol, rows, audit, _, payload, manifest, root = self.fixture(session)
            self.rewrite_cache(root, list(reversed(payload)), manifest)
            with mock.patch.object(selector, "SESSION_ROOT", session), self.assertRaises(ValueError):
                selector.read_saved_scores(protocol, rows, audit)

    def test_saved_matrix_rejects_missing_or_extra_model(self):
        for extra in (False, True):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as directory:
                session = Path(directory)
                protocol, rows, audit, _, payload, manifest, root = self.fixture(session)
                if extra:
                    payload[0]["scores"]["unexpected_model"] = 0.5
                else:
                    del payload[0]["scores"]["v2"]
                self.rewrite_cache(root, payload, manifest)
                with mock.patch.object(selector, "SESSION_ROOT", session), self.assertRaises(ValueError):
                    selector.read_saved_scores(protocol, rows, audit)

    def test_saved_matrix_rejects_invalid_score_even_when_hash_is_updated(self):
        for score in (float("nan"), True, "0.5"):
            with self.subTest(score=score), tempfile.TemporaryDirectory() as directory:
                session = Path(directory)
                protocol, rows, audit, _, payload, manifest, root = self.fixture(session)
                payload[0]["scores"]["legacy"] = score
                self.rewrite_cache(root, payload, manifest)
                with mock.patch.object(selector, "SESSION_ROOT", session), self.assertRaises(ValueError):
                    selector.read_saved_scores(protocol, rows, audit)

    def test_saved_matrix_rejects_versions_or_provenance_mismatch(self):
        for field, value in (("versions", {"python": "wrong"}), ("policy_sha256", "0" * 64)):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                session = Path(directory)
                protocol, rows, audit, _, _, manifest, root = self.fixture(session)
                manifest[field] = value
                (root / "score_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                with mock.patch.object(selector, "SESSION_ROOT", session), self.assertRaises(ValueError):
                    selector.read_saved_scores(protocol, rows, audit)

    def test_saved_matrix_with_failure_marker_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            protocol, rows, audit, _, _, _, root = self.fixture(session)
            (root / "failure.json").write_text("{}", encoding="utf-8")
            with mock.patch.object(selector, "SESSION_ROOT", session), self.assertRaises(ValueError):
                selector.read_saved_scores(protocol, rows, audit)

    def test_no_eligible_candidate_writes_failure_outcome_without_winner_freeze(self):
        with tempfile.TemporaryDirectory() as directory:
            session = Path(directory)
            protocol, rows, audit, _, _, _, _ = self.fixture(session)
            with mock.patch.object(selector, "SESSION_ROOT", session), \
                    mock.patch.object(selector, "_recheck"), contextlib.redirect_stdout(io.StringIO()):
                summary = selector.select_policy(protocol, rows, audit)
            output = session / "policy" / protocol["selection_output_name"]
            self.assertEqual(summary["status"], "NO_ELIGIBLE_CANDIDATE")
            self.assertIsNone(summary["winner"])
            self.assertFalse((output / "winner_freeze.json").exists())
            self.assertTrue((output / "selection_summary.json").exists())
            self.assertFalse(summary["fit_performed"])
            self.assertFalse(summary["locked_holdout_records_opened"])


if __name__ == "__main__":
    unittest.main()
