"""Submission helper: verify the frozen contract without model execution or DNS."""
import json
from pathlib import Path
from v3_adapter import ENCODER_SHA, PINS, THRESHOLD, FrozenV3


def main():
    adapter = FrozenV3(Path(__file__).resolve().parent / 'bundle')
    print(json.dumps({
        'status': 'BUNDLE_VERIFIED_NO_INFERENCE',
        'candidate_id': adapter.freeze['candidate_id'],
        'model_sha256': PINS['model'],
        'encoder_source_sha256': PINS['encoder_source'],
        'encoder_constants_sha256': ENCODER_SHA,
        'threshold': THRESHOLD,
        'threshold_hex': THRESHOLD.hex(),
        'input_length': adapter.constants['MAX_DOMAIN_LENGTH'],
        'model_loaded': False, 'dns_sent': False,
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
