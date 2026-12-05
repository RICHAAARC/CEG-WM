"""Copy-on-resume; freeze method, retain abandoned attempts and source files."""
import argparse,json,os,platform,shutil,time,uuid
from pathlib import Path
import torch
import run_confirmation as w
import spatial_writer as sw
a=w.a;m=w.m
HERE=Path(__file__).resolve().parent
COPY_DIRS=('sources','optimization','AB_local','ABC_spatial','public','conditions')
POLICY='16 committed updates; interrupted attempts separately retained; not equal total compute'

def snapshot(source):
    return {str(p.relative_to(source)):a.sha(p) for p in sorted(source.rglob('*')) if p.is_file()}

def verify_source(root,source):
    expected=a.read(root/'source_snapshot.json')
    if snapshot(source)!=expected:raise ValueError('Original interrupted run changed; stop, do not mix snapshots')

def initialize(base,source,calibration,synthetic):
    if base.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(base.resolve()):
        raise ValueError('Resume output must be separate from source')
    old=a.read(source/'run.json')
    if old['stage']!=w.design()['stage']:raise ValueError('Unexpected source stage')
    if not synthetic and (old['mode']!='sd35_real' or source.name!='36525b7a5b461ec1a827'):
        raise ValueError('Wrong interrupted run')
    code={str(p.relative_to(HERE)):a.sha(p) for p in sorted(HERE.rglob('*')) if p.suffix in ('.py','.json') and 'venv' not in p.relative_to(HERE).parts}
    # Exclude hardware from result identity so a new runtime can resume the same files.
    identity={**old,'stage':'calibrated_twelve_source_checkpoint_resume_v1',
        'source_root':str(source),'source_run_sha256':a.sha(source/'run.json'),
        'calibration_root':str(calibration),'resume_policy':POLICY,'resume_code':code}
    root=base/'runs'/a.digest(identity)[:20];root.mkdir(parents=True,exist_ok=True)
    p=root/'run.json'
    if p.exists() and a.read(p)!=identity:raise ValueError('Resume identity changed')
    a.atomic_json(p,identity);a.atomic_json(base/'latest_run.json',{'root':str(root)})
    torch.set_num_threads(2 if synthetic else 4);torch.manual_seed(w.f.configuration()['seed'])
    return root,identity

def inspect(root,source,calibration,identity,synthetic):
    old=a.read(source/'run.json')
    for name,sha in old['code'].items():
        if Path(name).parts[0]=='venv':continue
        if a.sha(HERE/name)!=sha:raise ValueError('Original method changed: '+name)
    w.inspect(root,calibration,identity,synthetic)
    missing=[s['id'] for s in w.sources() if not (source/'sources'/s['id']/'cache.pt').exists() or not (source/'sources'/s['id']/'complete.json').exists()]
    if missing:raise ValueError('Missing source caches; regeneration prohibited: '+str(missing))
    current=snapshot(source);p=root/'source_snapshot.json'
    if p.exists() and a.read(p)!=current:raise ValueError('Source snapshot changed')
    a.atomic_json(p,current)
    a.atomic_json(root/'resume_inspection.json',{'status':'completed','source_files':len(current),
        'source_read_only':True,'regeneration':False,'policy':POLICY})

def restore(root,source):
    verify_source(root,source)
    if (root/'restore_complete.json').exists():return
    manifest=a.read(root/'source_snapshot.json');copied=0
    for name,sha in manifest.items():
        if Path(name).parts[0] not in COPY_DIRS:continue
        target=root/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if a.sha(target)!=sha:raise ValueError('Incomplete restore contains changed file: '+name)
        else:
            temp=target.with_name(target.name+'.copying');shutil.copyfile(source/name,temp)
            if a.sha(temp)!=sha:raise ValueError('Copy verification failed: '+name)
            os.replace(temp,target)
        copied+=1
    verify_source(root,source)
    a.atomic_json(root/'restore_complete.json',{'copied_and_verified_files':copied,'source_read_only':True})

def reconcile(dest):
    """Reset only the copied active ledger; immutable history retains lost attempts."""
    ck=dest/'checkpoint.pt';ledger=dest/'attempts.json';journal=dest/'resume_events.json'
    state=m.load_tensor(ck) if ck.exists() else None
    done=state['completed'] if state else []
    if done!=list(range(len(done))):raise ValueError('Nonconsecutive committed updates')
    if state and (len(state['logs'])!=len(done) or len(state['costs'])!=len(done)):
        raise ValueError('Checkpoint logs/costs mismatch')
    if state and not torch.isfinite(state['parameters']).all():raise ValueError('Invalid saved parameters')
    reserved=a.read(ledger)['reserved'] if ledger.exists() else 0
    if not 0<=len(done)<=reserved<=16:raise ValueError('Invalid reserved/committed counts')
    events=a.read(journal) if journal.exists() else []
    pending=[e for e in events if e['status']=='pending_ledger_reconcile']
    if len(pending)>1:raise ValueError('Ambiguous recovery journal')
    if pending:
        event=pending[0]
        if event['committed']!=len(done) or reserved not in (event['reserved_before'],len(done)):
            raise ValueError('Recovery journal/checkpoint mismatch')
    elif reserved>len(done):
        if (dest/'failure.json').exists():raise ValueError('Recorded optimization failure requires review; no automatic retry')
        event={'id':uuid.uuid4().hex,'status':'pending_ledger_reconcile','reserved_before':reserved,
            'committed':len(done),'abandoned_attempts':reserved-len(done),
            'checkpoint_sha256':a.sha(ck) if state else None,'ledger_before':a.read(ledger),
            'lost_attempt_seconds':None,'lost_attempt_calls':None,
            'reason':'runtime disconnected before checkpoint commit; no outcome-based selection'}
        events.append(event);a.atomic_json(journal,events)
    else:event=None
    if event:
        a.atomic_json(ledger,{'reserved':len(done),'limit':16})
        event['status']='applied_to_copied_ledger';a.atomic_json(journal,events)
    # A hard disconnect may precede optimization.json. Preserve known checkpoint cost.
    costpath=dest/'optimization.json';old=a.read(costpath) if costpath.exists() else {}
    if state:
        old['cumulative_seconds']=max(old.get('cumulative_seconds',0),sum(c['seconds'] for c in state['costs']))
        a.atomic_json(costpath,old)
    return events

ORIGINAL_OPTIMIZE=w.prior.optimize
def recovery_optimize(runtime,cache,assets,assignment,objective,cfg,dest):
    dest.mkdir(parents=True,exist_ok=True);events=reconcile(dest)
    try:return ORIGINAL_OPTIMIZE(runtime,cache,assets,assignment,objective,cfg,dest)
    finally:
        p=dest/'optimization.json'
        if p.exists():
            cost=a.read(p);lost=sum(e['abandoned_attempts'] for e in events)
            cost.update(abandoned_attempts=lost,total_attempts_including_abandoned=lost+cost.get('reserved_updates',0),
                interrupted_cost_unknown=bool(lost),resume_policy=POLICY,
                equal_original_total_compute_budget=(lost==0))
            a.atomic_json(p,cost)

def report(root,source,calibration,identity):
    w.report(root,calibration,identity)
    events=[]
    for p in sorted((root/'optimization').glob('*/*/resume_events.json')):
        for e in a.read(p):events.append({'config':p.parent.parent.name,'source':p.parent.name,**e})
    s=a.read(root/'summary.json');s['stage']=identity['stage'];s['resume_policy']=POLICY
    s['abandoned_attempts']=sum(e['abandoned_attempts'] for e in events)
    s['interrupted_units']=sorted({e['config']+'/'+e['source'] for e in events})
    s['source_unchanged']=snapshot(source)==a.read(root/'source_snapshot.json') if (root/'source_snapshot.json').exists() else None
    s['total_attempts_at_least']=s['completed_updates']+s['abandoned_attempts']
    s['lost_compute_seconds']='unknown; retained interruption count, not fabricated as zero' if events else 0
    for name,g in s['route_gates'].items():
        g['equal_original_total_compute_budget']=not any(e['config']==name for e in events)
        g['frozen_budget_confirmation_pass']=g['numerical_gate'] and g['equal_original_total_compute_budget']
    s['scientific_scope']+='; interruption recovery has separately reported excess attempts'
    a.atomic_json(root/'resume_accounting.json',events);a.atomic_json(root/'summary.json',s)
    print('RESUME SUMMARY',json.dumps({k:v for k,v in s.items() if k!='missing_or_failed'},ensure_ascii=False,indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['inspect','restore','write','read','report','gallery'])
    p.add_argument('--base',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True);p.add_argument('--synthetic',action='store_true');args=p.parse_args()
    root,identity=initialize(args.base,args.source,args.calibration,args.synthetic)
    env={'stage':args.stage,'time':time.time(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none',
        'torch':torch.__version__,'python':platform.python_version()}
    with (root/'runtime_attempts.jsonl').open('a') as f:f.write(json.dumps(env)+'\n')
    try:
        if args.stage=='inspect':inspect(root,args.source,args.calibration,identity,args.synthetic)
        else:
            if not (root/'resume_inspection.json').exists():raise ValueError('Resume inspection required')
            verify_source(root,args.source)
            if args.stage=='restore':restore(root,args.source)
            elif args.stage=='report':pass
            else:
                if not (root/'restore_complete.json').exists():raise ValueError('Restore not complete')
                if args.stage=='write':
                    old=w.prior.optimize
                    try:w.prior.optimize=recovery_optimize;w.write(root,args.synthetic)
                    finally:w.prior.optimize=old
                elif args.stage=='read':w.read(root,args.synthetic)
                elif args.stage=='gallery':w.gallery(root)
    finally:report(root,args.source,args.calibration,identity)

if __name__=='__main__':main()
