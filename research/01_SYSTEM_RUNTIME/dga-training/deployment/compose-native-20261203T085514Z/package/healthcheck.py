import json,os,sys
from pathlib import Path
from session_rules import evaluate
from shadow_core import utc_now
def alive(pid):
    try:
        if not isinstance(pid,int) or pid<=0:return False
        os.kill(pid,0);return True
    except OSError:return False
def probe(config,state):
    def load(name):
        f=Path(state)/name
        return json.loads(f.read_text()) if f.exists() else None
    try:return evaluate(load('live-health.json'),load('checkpoint.json'),config,utc_now(),alive)
    except Exception as e:return dict(status='ERROR',ready=False,reason='Invalid health state:'+type(e).__name__)
if __name__=='__main__':
    result=probe(json.loads(Path(sys.argv[1]).read_text()),sys.argv[2])
    print(json.dumps(result));raise SystemExit(0 if result['ready'] else 1)
