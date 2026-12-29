"""Pure rules: exact T0, session identity and scheduling. No model/ES/lifecycle."""
from datetime import timedelta
from shadow_core import POLICY, POLICY_HASH, LIVE_INDEX, BudgetError, dt, stamp
from v3_adapter import PINS, require

def new_t0(value):
    floor=value.replace(microsecond=(value.microsecond//1000)*1000)
    return stamp(floor+timedelta(milliseconds=1) if value.microsecond%1000 else floor)

def identity(config):
    return dict(index=LIVE_INDEX,policy_sha256=POLICY_HASH,model_sha256=PINS['model'],
        initial_start=config['t0'],session_t0=config['t0'],session_id=config['session_id'])

def eligible_end(t0,now):
    origin=dt(t0)
    seconds=(now-timedelta(seconds=POLICY['settle_seconds'])-origin).total_seconds()
    return origin+timedelta(seconds=max(0,int(seconds//60))*60)

def choose_job(cp,t0,now,pending,replay_due):
    cursor,origin=dt(cp),dt(t0);eligible=eligible_end(t0,now)
    require(cursor>=origin,'Checkpoint before session T0')
    require(now>=origin-timedelta(seconds=1),'Clock moved behind T0')
    backlog=max(0,(eligible-cursor).total_seconds())
    if backlog>600:raise BudgetError('Active session backlog>600; stop this session, never skip its checkpoint')
    if cursor<eligible:
        return dict(kind='forward',start=stamp(cursor),end=stamp(cursor+timedelta(seconds=60))),pending,backlog
    if not pending and replay_due and cursor>origin:
        first=max(origin,cursor-timedelta(seconds=300))
        pending=[dict(kind='replay',start=stamp(first+timedelta(seconds=n*60)),
                      end=stamp(first+timedelta(seconds=(n+1)*60)))
                 for n in range(int((cursor-first).total_seconds()//60))]
    pending=[j for j in pending if dt(j['start'])>=max(origin,cursor-timedelta(seconds=300))]
    return (pending[0],pending[1:],backlog) if pending else (None,[],backlog)

def evaluate(h,cp,config,now,alive):
    if h is None:
        return dict(status='STARTING' if (now-dt(config['created_at'])).total_seconds()<=150 else 'ERROR',
                    ready=False,reason='NO_HEARTBEAT_YET')
    if h.get('status') in ('ERROR','STOPPING','STOPPED'):
        return dict(status=h['status'],ready=False,reason=h.get('error') or h.get('phase'))
    age=(now-dt(h['heartbeat_at'])).total_seconds()
    if not 0<=age<=20:return dict(status='ERROR',ready=False,reason='STALE_HEARTBEAT_OR_CLOCK')
    if h['status']=='STARTING':
        return dict(status='STARTING' if now<=dt(h['startup_deadline_at']) else 'ERROR',
                    ready=False,reason='SCORER_STARTING')
    if h.get('status')!='READY' or h.get('error') or not h.get('scorer_alive') or not alive(h.get('scorer_pid')) or not alive(h.get('worker_pid')):
        return dict(status='ERROR',ready=False,reason='SCORER_OR_WORKER_NOT_READY')
    if not cp or cp['identity']!=identity(config):
        return dict(status='ERROR',ready=False,reason='SESSION_CHECKPOINT_IDENTITY')
    if h.get('operation_deadline_at') and now>dt(h['operation_deadline_at']):
        return dict(status='ERROR',ready=False,reason='WINDOW_TIMEOUT')
    lag=(dt(cp['committed_end'])-dt(h['committed_end'])).total_seconds()
    if lag!=0 and not (lag==60 and h['phase']=='COMMIT_MARKER_CHECKPOINT'):
        return dict(status='ERROR',ready=False,reason='CHECKPOINT_HEARTBEAT_MISMATCH')
    if (eligible_end(config['t0'],now)-dt(cp['committed_end'])).total_seconds()>600:
        return dict(status='ERROR',ready=False,reason='ACTIVE_BACKLOG_LIMIT')
    return dict(status='READY',ready=True,heartbeat_age_seconds=age,committed_end=cp['committed_end'])
