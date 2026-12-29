"""Frozen V3 preprocessing/comparator. Importing this module never loads a model."""
import ast
import hashlib
import json
import math
import numbers
from pathlib import Path

PINS = {
    'model': '918d5d14792a508033f0f22d1acc0ce35da1caba58aae0e28d85acf1ce51a1a2',
    'encoder_source': '92705ef08c11c7c6283b7dad84ff87a9a3adce4dff86ed83dbee1c5eb23f9cd9',
    'freeze': 'b057e0d59a8cb0173ebd6873dadfd9864fd4130ff19af0a29c5fa8c4a9cefd30',
}
ENCODER_SHA = 'e141d56f74641ec77f4b44ec2615428dc3213c7fdfb2d860e0a6e18e7268753a'
THRESHOLD_HEX = '0x1.c45d420000001p-1'
THRESHOLD = float.fromhex(THRESHOLD_HEX)
REFERENCE_SHA = '150592ef179d6ffb558cd831d6d50464fd2a5e9d179aef5c2fe966dba3d2d8a0'
ATOL, RTOL = 1e-5, 0.0


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def child(root, name):
    require(isinstance(name, str) and name not in ('', '.', '..') and '/' not in name and '\\' not in name,
            'Bundle filename must be a basename')
    p = Path(root) / name
    require(not p.is_symlink() and p.resolve().is_relative_to(Path(root).resolve()), 'Unsafe bundle path')
    return p


class FrozenV3:
    def __init__(self, bundle):
        self.root = Path(bundle).resolve()
        self.verify()

    def verify(self):
        manifest = read_json(child(self.root, 'bundle.json'))
        checks = read_json(child(self.root, 'checksums.json'))
        require(set(checks) == {'bundle.json', 'candidate_model.h5', 'encoder_source.py', 'winner_freeze.json'},
                'Unexpected or incomplete bundle checksum set')
        for name, expected in checks.items():
            require(digest(child(self.root, name)) == expected, 'Bundle checksum mismatch: ' + name)
        paths = {k: child(self.root, name) for k, name in {
            'model': 'candidate_model.h5', 'encoder_source': 'encoder_source.py', 'freeze': 'winner_freeze.json'}.items()}
        for name, expected in PINS.items():
            require(digest(paths[name]) == expected, 'Frozen SHA mismatch: ' + name)
        freeze = read_json(paths['freeze'])
        require(freeze['candidate_id'] == 'original_balanced_kinds' and freeze['checkpoint_sha256'] == PINS['model'],
                'Wrong frozen candidate')
        require(freeze['encoder_source_sha256'] == PINS['encoder_source'] and freeze['encoder_sha256'] == ENCODER_SHA,
                'Wrong frozen encoder')
        require(type(freeze['threshold']) is float and freeze['threshold'].hex() == THRESHOLD_HEX
                and freeze['threshold_hex'] == THRESHOLD_HEX and freeze['comparison'] == '>='
                and freeze['score_dtype'] == freeze['threshold_dtype'] == 'float64', 'Wrong frozen decision contract')
        constants = {}
        # Parse literals only; never import/exec the production encoder source.
        tree = ast.parse(paths['encoder_source'].read_text(encoding='utf-8-sig'))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in ('CHAR2IDX', 'MAX_DOMAIN_LENGTH'):
                        require(target.id not in constants, 'Repeated encoder literal')
                        constants[target.id] = ast.literal_eval(node.value)
        canonical = json.dumps(constants, sort_keys=True, separators=(',', ':')).encode()
        require(hashlib.sha256(canonical).hexdigest() == ENCODER_SHA, 'Encoder literal hash mismatch')
        require(constants['MAX_DOMAIN_LENGTH'] == 82, 'Wrong encoder length')
        require(manifest['schema'] == 'hcriffin_v3_parity_bundle_v1'
                and manifest['hashes'] == PINS and manifest['encoder_constants_sha256'] == ENCODER_SHA
                and manifest['threshold'].hex() == THRESHOLD_HEX and manifest['threshold_hex'] == THRESHOLD_HEX
                and manifest['input_dtype'] == 'int32' and manifest['input_length'] == 82
                and manifest['comparison'] == '>=' and manifest['score_dtype'] == 'float64', 'Wrong bundle manifest')
        self.manifest, self.freeze, self.constants = manifest, freeze, constants
        self.model_path = paths['model']
        # No mutable per-request threshold, path or model selection API.
        return self

    def prepare(self, raw):
        if not isinstance(raw, str):
            return {'normalized_domain': None, 'input_status': 'unscored', 'error_code': 'INVALID_TYPE',
                    'token_ids': None, 'input_dtype': None, 'input_shape': None}
        domain = raw.strip().lower().rstrip('.')
        error = None
        if not domain:
            error = 'EMPTY'
        elif '.' not in domain:
            error = 'MISSING_DOT'
        elif len(domain) > 82:
            error = 'TOO_LONG'
        elif any(c not in self.constants['CHAR2IDX'] for c in domain):
            error = 'UNSUPPORTED_CHARACTER'
        tokens = None if error else [self.constants['CHAR2IDX'][c] for c in domain] + [0] * (82 - len(domain))
        return {'normalized_domain': domain, 'input_status': 'unscored' if error else 'supported',
                'error_code': error, 'token_ids': tokens, 'input_dtype': None if error else 'int32',
                'input_shape': None if error else [82]}

    def encode_batch(self, prepared):
        import numpy as np  # No TensorFlow here, including unit tests/check-only.
        require(all(r['input_status'] == 'supported' for r in prepared), 'Do not score unsupported input')
        x = np.zeros((len(prepared), 82), dtype=np.int32)
        for i, row in enumerate(prepared):
            tokens = row['token_ids']
            require(len(tokens) == 82 and all(type(v) is int and 0 <= v < 39 for v in tokens), 'Invalid token IDs')
            x[i, :] = tokens
        return x

    def decision(self, score):
        require(not isinstance(score, bool) and isinstance(score, numbers.Real), 'Score is not numeric')
        promoted = float(score)  # binary64; threshold is NEVER converted to float32.
        require(math.isfinite(promoted) and 0 <= promoted <= 1, 'Score must be finite and in [0,1]')
        return 'dga_suspected' if promoted >= THRESHOLD else 'not_flagged_as_dga'


def compare_score_label(adapter, reference_score, reference_label, actual_score):
    label = adapter.decision(actual_score)
    actual = float(actual_score)
    delta = abs(actual - reference_score)
    return {'windows_score': reference_score, 'ubuntu_score': actual, 'absolute_delta': delta,
            'atol': ATOL, 'rtol': RTOL, 'score_pass': math.isclose(actual, reference_score, abs_tol=ATOL, rel_tol=RTOL),
            'windows_label': reference_label, 'ubuntu_label': label, 'label_pass': label == reference_label}
