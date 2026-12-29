"""Explicitly authorized, separate inference child; never imported by the legacy monitor."""
import json
import logging
import logging.handlers
import os
import selectors
import subprocess
import sys
import time
import threading
from pathlib import Path
from v3_adapter import FrozenV3, require


def deny_network(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'socket.gethostbyname', 'socket.gethostbyaddr'):
        raise RuntimeError('Inference process has no network permission')


class Scorer:
    def __init__(self, bundle, state):
        require(os.environ.get('V3_REAL_EXECUTION_ACK') == 'USER_RUN_FINITE_INTEGRATION'
                and os.environ.get('V3_NO_MODEL') != '1', 'Real inference not authorized')
        self.log = logging.handlers.RotatingFileHandler(Path(state) / 'scorer.stderr.log',
                    maxBytes=5 * 1024 ** 2, backupCount=2)
        self.process = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()),
            '--child', str(bundle)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1)
        def drain():
            for line in iter(lambda: self.process.stderr.readline(8192), ''):
                record = logging.LogRecord('v3-scorer', logging.INFO, '', 0, line.rstrip(), (), None)
                self.log.emit(record)
        self.drain = threading.Thread(target=drain, daemon=True)
        self.drain.start()
        try:
            self.ready = self.receive(90)
            require(self.ready.get('ready') is True, 'Inference child not ready')
        except Exception:
            self.close()
            raise

    def receive(self, timeout):
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            require(bool(selector.select(timeout)), 'Inference child timeout')
            line = self.process.stdout.readline()
        require(bool(line), 'Inference child exited; see scorer.stderr.log')
        response = json.loads(line)
        require('error' not in response, 'Inference child failed: ' + str(response.get('error')))
        return response

    def score(self, domains, timeout):
        require(0 < len(domains) <= 64, 'Inference batch outside bounds')
        self.process.stdin.write(json.dumps({'domains': domains}, ensure_ascii=True) + '\n')
        self.process.stdin.flush()
        return self.receive(timeout)['results']

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill(); self.process.wait(timeout=5)
        self.drain.join(timeout=2)
        self.log.close()


def child(bundle):
    require(os.environ.get('V3_REAL_EXECUTION_ACK') == 'USER_RUN_FINITE_INTEGRATION'
            and os.environ.get('V3_NO_MODEL') != '1', 'Real model execution is not authorized')
    sys.addaudithook(deny_network)
    # Deployment-only hardening. Arithmetic, encoder and model calls below are unchanged.
    from kernel_no_network import install
    install()
    adapter = FrozenV3(bundle)
    import tensorflow as tf
    import numpy as np
    import importlib.metadata
    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.keras.utils.set_random_seed(20261015)
    tf.config.experimental.enable_op_determinism()
    model = tf.keras.models.load_model(str(adapter.model_path), compile=False)
    require(model.count_params() == 103745, 'Frozen model parameter count changed')
    require(model.input_shape == (None, 82) and model.output_shape == (None, 1), 'Model shape changed')
    require(model.inputs[0].dtype.name == 'int32' and str(model.compute_dtype) == 'float32', 'Model dtype changed')
    print(json.dumps({'ready': True, 'packages': {k: importlib.metadata.version(k)
        for k in ('tensorflow', 'keras', 'numpy', 'h5py')}, 'input_shape': [None, 82],
        'input_dtype': 'int32', 'output_shape': [None, 1], 'score_dtype': 'float64'}), flush=True)
    for line in sys.stdin:
        try:
            raws = json.loads(line)['domains']
            require(0 < len(raws) <= 64, 'Inference batch outside bounds')
            prepared = [adapter.prepare(raw) for raw in raws]
            supported = [p for p in prepared if p['input_status'] == 'supported']
            scores = iter([])
            if supported:
                tensor = adapter.encode_batch(supported)
                output = model(tensor, training=False).numpy()
                require(output.shape == (len(supported), 1) and output.dtype == np.dtype('float32'),
                        'Native model output contract changed')
                scores = iter(output[:, 0].astype(np.float64))
            results = []
            for row in prepared:
                score = float(next(scores)) if row['input_status'] == 'supported' else None
                results.append({'domain': row['normalized_domain'], 'dga_score': score,
                    'input_status': 'scored' if score is not None else 'unscored',
                    'error_code': row['error_code'], 'label': adapter.decision(score) if score is not None else 'unscored'})
            print(json.dumps({'results': results}, allow_nan=False), flush=True)
        except Exception as exc:
            # Failure is fatal, never a fabricated not_flagged result.
            print(json.dumps({'error': type(exc).__name__}), flush=True)
            return 1
    return 0


if __name__ == '__main__':
    require(len(sys.argv) == 3 and sys.argv[1] == '--child', 'Only the explicit child entrypoint is supported')
    raise SystemExit(child(sys.argv[2]))
