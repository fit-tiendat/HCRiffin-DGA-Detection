"""Rev2 handoff tests: actual frozen adapter, synthetic scores and mocked worker.

No TensorFlow import, model inference, DNS, Elasticsearch, or raw research data.
The model file is only hashed by FrozenV3's read-only artifact contract checks.
"""
import argparse
import contextlib
import importlib.util
import io
import json
import math
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('submission_demo_v3_under_test', HERE / 'demo_v3.py')
DEMO = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DEMO)


class DemoContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module, cls.adapter = DEMO.load_adapter()

    def readiness(self):
        return {'ready': True, 'packages': {'tensorflow': '2.13.1', 'keras': '2.13.1',
                'numpy': '1.24.3', 'h5py': '3.8.0'}, 'input_shape': [None, 82],
                'input_dtype': 'int32', 'output_shape': [None, 1], 'score_dtype': 'float64'}

    def result(self, raw, score):
        prepared = self.adapter.prepare(raw)
        supported = prepared['input_status'] == 'supported'
        return {'domain': prepared['normalized_domain'], 'dga_score': score if supported else None,
                'input_status': 'scored' if supported else 'unscored',
                'error_code': prepared['error_code'],
                'label': self.adapter.decision(score) if supported else 'unscored'}

    def stdout(self, rows, ready=None):
        return json.dumps(self.readiness() if ready is None else ready) + '\n' + json.dumps({'results': rows}) + '\n'

    def test_default_check_only_never_starts_worker_or_imports_tensorflow(self):
        before = {name for name in sys.modules if name == 'tensorflow' or name.startswith('tensorflow.')}
        out = io.StringIO()
        with patch.object(DEMO.subprocess, 'run', side_effect=AssertionError('No child allowed in check-only')):
            with patch.object(socket, 'getaddrinfo', side_effect=AssertionError('No DNS allowed')):
                with patch.object(socket.socket, 'connect', side_effect=AssertionError('No socket allowed')):
                    with contextlib.redirect_stdout(out):
                        code = DEMO.main(['--domain', ' Example.COM. '])
        result = json.loads(out.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(result['mode'], 'CHECK_ONLY_NO_MODEL')
        self.assertFalse(result['dns_sent'])
        self.assertEqual(result['candidate'], 'original_balanced_kinds')
        self.assertEqual(result['results'][0]['domain'], 'example.com')
        self.assertIsNone(result['results'][0]['score'])
        self.assertEqual(result['results'][0]['label'], 'NOT_SCORED_CHECK_ONLY')
        self.assertEqual(len(result['results'][0]['token_ids']), 82)
        self.assertEqual(before, {name for name in sys.modules if name == 'tensorflow' or name.startswith('tensorflow.')})

    def test_float64_decision_is_checked_before_display_rounding(self):
        threshold = self.module.THRESHOLD
        below = math.nextafter(threshold, -math.inf)
        self.assertEqual(round(below, 6), round(threshold, 6))
        inputs = ['example.com', 'example.org']
        rows = [self.result(inputs[0], below), self.result(inputs[1], threshold)]
        output = DEMO.validate_response(self.adapter, inputs, self.stdout(rows))
        self.assertEqual(output[0]['label'], 'not_flagged_as_dga')
        self.assertEqual(output[1]['label'], 'dga_suspected')
        self.assertEqual(output[0]['score'], below)
        self.assertEqual(output[1]['threshold'].hex(), '0x1.c45d420000001p-1')

    def test_tampered_model_copy_is_rejected_without_model_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copyfile(DEMO.MODEL_DIR / 'v3_adapter.py', root / 'v3_adapter.py')
            shutil.copytree(DEMO.MODEL_DIR / 'bundle', root / 'bundle')
            model = root / 'bundle' / 'candidate_model.h5'
            with model.open('ab') as stream:
                stream.write(b'changed-copy-only')
            with patch.object(DEMO, 'MODEL_DIR', root):
                with self.assertRaises(ValueError):
                    DEMO.load_adapter()

    def test_fabricated_or_rounded_label_is_rejected(self):
        row = self.result('example.com', math.nextafter(self.module.THRESHOLD, -math.inf))
        row['label'] = 'dga_suspected'
        with self.assertRaises(ValueError):
            DEMO.validate_response(self.adapter, ['example.com'], self.stdout([row]))

    def test_invalid_score_types_are_not_benign_results(self):
        for bad in [True, float('nan'), float('inf'), -0.001, 1.001, '0.9', None]:
            with self.subTest(score=repr(bad)):
                row = self.result('example.com', 0.1)
                row['dga_score'] = bad
                with self.assertRaises(ValueError):
                    DEMO.validate_response(self.adapter, ['example.com'], self.stdout([row]))

    def test_unsupported_input_stays_unscored(self):
        raw = 'https://example.com'
        expected = self.result(raw, 0.9)
        self.assertEqual(expected['input_status'], 'unscored')
        output = DEMO.validate_response(self.adapter, [raw], self.stdout([expected]))
        self.assertEqual(output[0]['label'], 'unscored')
        bad = dict(expected, dga_score=0.0, label='not_flagged_as_dga')
        with self.assertRaises(ValueError):
            DEMO.validate_response(self.adapter, [raw], self.stdout([bad]))

    def test_environment_and_tensor_contract_mismatch_fail_closed(self):
        for field, wrong in [('packages', {'tensorflow': '2.14.0'}),
                             ('input_shape', [None, 81]), ('input_dtype', 'float32'),
                             ('output_shape', [None, 2]), ('score_dtype', 'float32')]:
            with self.subTest(field=field):
                ready = self.readiness(); ready[field] = wrong
                with self.assertRaises(ValueError):
                    DEMO.validate_response(self.adapter, ['example.com'],
                                           self.stdout([self.result('example.com', 0.1)], ready))

    def test_worker_domain_order_or_result_count_mismatch_is_rejected(self):
        for rows in [[], [self.result('example.org', 0.1)],
                     [self.result('example.com', 0.1), self.result('example.org', 0.1)]]:
            with self.subTest(rows=len(rows)):
                with self.assertRaises(ValueError):
                    DEMO.validate_response(self.adapter, ['example.com'], self.stdout(rows))

    def test_non_object_worker_messages_and_rows_are_rejected(self):
        malformed = [
            '[]\n{"results":[]}\n',
            json.dumps(self.readiness()) + '\n[]\n',
            json.dumps(self.readiness()) + '\n{"results":[42]}\n',
            json.dumps(self.readiness()) + '\n{"error":"FAILED","results":[]}\n',
        ]
        for stdout in malformed:
            with self.subTest(stdout=stdout):
                with self.assertRaises(ValueError):
                    DEMO.validate_response(self.adapter, ['example.com'], stdout)

    def test_windows_infer_refuses_before_subprocess(self):
        with patch.object(DEMO.platform, 'system', return_value='Windows'):
            with patch.object(DEMO.subprocess, 'run', side_effect=AssertionError('No worker allowed')):
                with self.assertRaises(ValueError):
                    DEMO.infer(self.adapter, ['example.com'])

    def test_explicit_infer_calls_original_guarded_worker(self):
        # Synthetic score only: this stub replaces the whole worker subprocess.
        fake = subprocess.CompletedProcess([], 0, stdout=self.stdout([self.result('example.com', 0.1)]), stderr='')
        with patch.object(DEMO.platform, 'system', return_value='Linux'):
            with patch.object(DEMO.subprocess, 'run', return_value=fake) as run:
                output = DEMO.infer(self.adapter, ['example.com'])
        command = run.call_args.args[0]
        self.assertEqual(Path(command[2]).name, 'model_process.py')
        self.assertEqual(command[3], '--child')
        self.assertEqual(Path(command[4]), DEMO.MODEL_DIR / 'bundle')
        self.assertNotIn('predictDGA.py', ' '.join(command))
        kwargs = run.call_args.kwargs
        self.assertEqual(kwargs['env']['V3_REAL_EXECUTION_ACK'], 'USER_RUN_FINITE_INTEGRATION')
        self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '-1')
        self.assertEqual(json.loads(kwargs['input']), {'domains': ['example.com']})
        self.assertEqual(output[0]['score'], 0.1)

    def test_worker_failure_returns_no_result(self):
        fake = subprocess.CompletedProcess([], 1, stdout='', stderr='failure')
        with patch.object(DEMO.platform, 'system', return_value='Linux'):
            with patch.object(DEMO.subprocess, 'run', return_value=fake):
                with self.assertRaises(ValueError):
                    DEMO.infer(self.adapter, ['example.com'])

    def test_cli_worker_timeout_is_explicit_failure(self):
        err = io.StringIO()
        with patch.object(DEMO, 'infer', side_effect=subprocess.TimeoutExpired('mock-only-worker', 150)):
            with contextlib.redirect_stderr(err):
                code = DEMO.main(['--domain', 'example.com', '--infer'])
        self.assertEqual(code, 2)
        output = json.loads(err.getvalue())
        self.assertEqual(output['status'], 'FAILED_NO_RESULT')
        self.assertFalse(output['model_result_fabricated'])

    def test_csv_header_and_row_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'samples.csv'
            args = argparse.Namespace(domain=[], csv=str(path))
            path.write_text('name\nexample.com\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                DEMO.collect_domains(args)
            path.write_text('domain\n' + 'example.com\n' * 65, encoding='utf-8')
            with self.assertRaises(ValueError):
                DEMO.collect_domains(args)
            path.write_text('domain\nexample.com\n', encoding='utf-8')
            self.assertEqual(DEMO.collect_domains(args), ['example.com'])


if __name__ == '__main__':
    unittest.main()
