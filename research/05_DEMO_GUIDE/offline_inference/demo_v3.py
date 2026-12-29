"""New Rev2 handoff helper. Default: verify/encode only; --infer is explicit.

Real inference delegates to the ORIGINAL Linux worker and keeps its seccomp,
model/encoder/freeze hashes, parameter checks and float64 comparator unchanged.
No Elasticsearch, Suricata, Kibana or DNS resolver is used.
"""
import argparse
import csv
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / '02_MODEL_AND_INFERENCE' / 'v3'
MAX_DOMAINS = 64


def load_adapter():
    """Import only the stdlib-only frozen adapter, never the Legacy encoder."""
    path = MODEL_DIR / 'v3_adapter.py'
    spec = importlib.util.spec_from_file_location('handoff_frozen_v3', path)
    if spec is None or spec.loader is None:
        raise ValueError('Frozen adapter is missing')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, module.FrozenV3(MODEL_DIR / 'bundle')


def collect_domains(args):
    values = list(args.domain or [])
    if args.csv:
        path = Path(args.csv)
        if not path.is_file() or path.stat().st_size > 1024 * 1024:
            raise ValueError('CSV must be a local file at most 1 MiB')
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or 'domain' not in reader.fieldnames:
                raise ValueError('CSV requires a domain column')
            for row in reader:
                values.append(row['domain'])
                if len(values) > MAX_DOMAINS:
                    raise ValueError('Use at most 64 domains in this small demo')
    if len(values) > MAX_DOMAINS:
        raise ValueError('Use at most 64 domains in this small demo')
    return values


def preview(adapter, domains):
    rows = []
    for raw in domains:
        prepared = adapter.prepare(raw)
        rows.append({'raw_domain': raw, 'domain': prepared['normalized_domain'],
                     'input_status': prepared['input_status'], 'error_code': prepared['error_code'],
                     'input_length': 82, 'token_ids': prepared['token_ids'],
                     'score': None, 'threshold': adapter.manifest['threshold'],
                     'label': 'NOT_SCORED_CHECK_ONLY'})
    return rows


def validate_response(adapter, domains, stdout):
    """Reject malformed results instead of treating worker failure as benign."""
    messages = [json.loads(line) for line in stdout.splitlines() if line.strip()]
    if (len(messages) != 2 or any(not isinstance(m, dict) for m in messages)
            or any('error' in m for m in messages) or messages[0].get('ready') is not True):
        raise ValueError('Invalid worker readiness/protocol')
    packages = messages[0].get('packages', {})
    expected = {'tensorflow': '2.13.1', 'keras': '2.13.1', 'numpy': '1.24.3', 'h5py': '3.8.0'}
    if packages != expected:
        raise ValueError('Worker environment differs from the frozen historical ML stack')
    if (messages[0].get('input_shape') != [None, 82]
            or messages[0].get('input_dtype') != 'int32'
            or messages[0].get('output_shape') != [None, 1]
            or messages[0].get('score_dtype') != 'float64'):
        raise ValueError('Worker tensor contract mismatch')
    rows = messages[1].get('results')
    if not isinstance(rows, list) or len(rows) != len(domains):
        raise ValueError('Invalid worker result count')
    output = []
    for raw, result in zip(domains, rows):
        if not isinstance(result, dict):
            raise ValueError('Invalid worker result object')
        prepared = adapter.prepare(raw)
        if result.get('domain') != prepared['normalized_domain'] or result.get('error_code') != prepared['error_code']:
            raise ValueError('Worker domain/preprocessing mismatch')
        score = result.get('dga_score')
        if prepared['input_status'] != 'supported':
            if score is not None or result.get('label') != 'unscored' or result.get('input_status') != 'unscored':
                raise ValueError('Unsupported input was scored')
        else:
            if (isinstance(score, bool) or not isinstance(score, (int, float))
                    or not math.isfinite(score) or not 0 <= score <= 1
                    or result.get('input_status') != 'scored'
                    or result.get('label') != adapter.decision(float(score))):
                raise ValueError('Worker score/decision mismatch')
        output.append({'raw_domain': raw, 'domain': result['domain'], 'score': score,
                       'threshold': adapter.manifest['threshold'], 'label': result['label'],
                       'input_status': result['input_status'], 'error_code': result['error_code']})
    return output


def infer(adapter, domains):
    if platform.system() != 'Linux':
        raise ValueError('Real inference uses the original Linux/libseccomp worker. Check-only works on Windows.')
    if not domains:
        raise ValueError('--infer requires domains')
    # Deliberately preserve the original explicit opt-in and fail-closed network
    # isolation. No edits, monkeypatches or fallback path in the runtime worker.
    env = os.environ.copy()
    env.update(V3_REAL_EXECUTION_ACK='USER_RUN_FINITE_INTEGRATION',
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1',
               CUDA_VISIBLE_DEVICES='-1', TF_CPP_MIN_LOG_LEVEL='2')
    command = [sys.executable, '-B', str(MODEL_DIR / 'model_process.py'),
               '--child', str(MODEL_DIR / 'bundle')]
    result = subprocess.run(command, input=json.dumps({'domains': domains})+'\n',
                            capture_output=True, text=True, timeout=150, env=env)
    if result.returncode:
        raise ValueError('Original worker failed; no score produced. Check Linux/libseccomp and historical ML dependencies.')
    return validate_response(adapter, domains, result.stdout)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Independent V3 handoff demo: default check-only, no DNS/ES')
    parser.add_argument('--domain', action='append', help='Repeat for multiple domains, maximum 64 total')
    parser.add_argument('--csv', help='Local CSV with domain column, maximum 64 rows')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check-only', action='store_true', help='Verify bundle and preview encoding; this is the default')
    modes.add_argument('--infer', action='store_true', help='Explicit real model execution through original Linux worker')
    args = parser.parse_args(argv)
    try:
        module, adapter = load_adapter()
        domains = collect_domains(args)
        rows = infer(adapter, domains) if args.infer else preview(adapter, domains)
        print(json.dumps({'mode': 'INFERENCE' if args.infer else 'CHECK_ONLY_NO_MODEL',
                          'candidate': 'original_balanced_kinds', 'model_sha256': module.PINS['model'],
                          'input_length': 82, 'threshold': module.THRESHOLD,
                          'threshold_hex': module.THRESHOLD_HEX, 'comparison': 'float64 >= float64',
                          'dns_sent': False, 'results': rows}, ensure_ascii=False, allow_nan=False, indent=2))
        return 0
    except (OSError, ValueError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        print(json.dumps({'status': 'FAILED_NO_RESULT', 'error': str(exc), 'model_result_fabricated': False}), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
