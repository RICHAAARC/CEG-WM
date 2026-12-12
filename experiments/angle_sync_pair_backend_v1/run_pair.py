"""Saved RGB only; all70 physical /140 key conditions; resume without writing models."""
import argparse,json,time,traceback,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent

def setup(worker,frozen):
    global base,a,c,r,b,m,w,p
    import run21 as base
    base.setup(worker,frozen);a,c,r,b,m,w=base.a,base.c,base.r,base.b,base.m,base.w
    import pair_backend as p

def cases():return [x for x in base.cases() if x['angle'] in c.BACKEND_ANGLES]
def terminal(path):return path.exists() and a.read(path).get('status') in ('completed','failed')

def initialize(args):
    if args.base.resolve().is_relative_to(args.input.resolve()) or args.input.resolve().is_relative_to(args.base.resolve()):raise ValueError('Independent output required')
    original=a.read(args.input/'run.json')
    if not args.synthetic:
        if a.sha(args.input/'run.json')!=a.read(HERE/'input_expected.json')['run_sha256']:raise ValueError('Unexpected input run')
        for group,path in [('code',HERE),('worker_code',args.worker),('frozen_code',args.frozen)]:
            for name,sha in original[group].items():
                if a.sha(path/name)!=sha:raise ValueError('Frozen runtime mismatch '+name)
    identity=dict(stage=p.CONFIG['stage'],input=str(args.input),input_sha256=a.sha(args.input/'run.json'),
        mode='engineering_only' if args.synthetic else 'sd35_saved_RGB',config=p.CONFIG,
        code={name:a.sha(HERE/name) for name in ('run_pair.py','pair_backend.py','pair_report.py')},
        planned_physical=len(cases()),planned_key_conditions=2*len(cases()),
        primary='final content identity acceptance; strict geometry diagnostic separately',
        cache='old scalar scores reused per pose/key; missing keys evaluated together; baseline scores never overwritten',
        new_images=0,optimization_updates=0,front_end_encodes=0)
    identity=json.loads(json.dumps(identity));root=args.base/'runs'/a.digest(identity)[:20];root.mkdir(parents=True,exist_ok=True)
    if (root/'run.json').exists() and a.read(root/'run.json')!=identity:raise ValueError('Run identity changed')
    a.atomic_json(root/'run.json',identity);a.atomic_json(args.base/'latest_run.json',dict(root=str(root)))
    w.torch.set_num_threads(2 if args.synthetic else 4)
    return root

def inspect(root,args):
    original=a.read(args.input/'run.json');source=Path(original['source']);plan=[]
    protected={str(args.input/'run.json'):a.sha(args.input/'run.json')}
    for case in cases():
        row={**case,'status':'ready'}
        try:
            cap=args.input/'capture'/case['case_id']/'result.json';old=args.input/'closure'/case['case_id']/'result.json'
            cr=a.read(cap);rec=a.read(old)
            if cr['status']!='completed' or rec['status']!='completed':raise ValueError('Input incomplete')
            image=base.base.old_image(source,case['source']) if case['arm']=='unmarked' else args.input/'images'/case['source']/case['arm']/'image.png'
            if str(image) not in protected:protected[str(image)]=a.sha(image)
            if protected[str(image)]!=cr['image_sha256']:raise ValueError('Input image changed')
            pairs={}
            for key in ('main','wrong'):
                proposals=cr['scans'][key]['proposals']
                if proposals!=rec['detections'][key]['blind']['proposals']:raise ValueError('Archived front/backend top2 differs')
                pairs[key]=p.pair_fit(proposals)
            protected[str(cap)]=a.sha(cap);protected[str(old)]=a.sha(old)
            row.update(capture_path=str(cap),capture_sha256=protected[str(cap)],baseline_path=str(old),baseline_sha256=protected[str(old)],
                image_path=str(image),image_sha256=protected[str(image)],pair_eligibility=pairs)
        except Exception as e:row.update(status='failed_input',message=str(e))
        plan.append(row)
    if (root/'plan.json').exists() and a.read(root/'plan.json')!=plan:raise ValueError('Frozen source changed')
    a.atomic_json(root/'plan.json',plan);a.atomic_json(root/'source_snapshot.json',protected)
    eligible=sum(v['eligible'] for row in plan for v in row.get('pair_eligibility',{}).values())
    result=dict(planned_physical=len(plan),ready=sum(x['status']=='ready' for x in plan),planned_keys=2*len(plan),
        eligible_pair_branches=eligible,max_new_encodes_without_cache=eligible*257,
        cost_bound='81 coarse +175 fine reference points +1 selected content view; bounds/dedup/cache reduce actual cost',
        missing_or_failed=[x for x in plan if x['status']!='ready'])
    a.atomic_json(root/'inspection.json',result);print(json.dumps(result,ensure_ascii=False))

def execute(root,args):
    plan=a.read(root/'plan.json');todo=[x for x in plan if not terminal(root/'readout'/x['case_id']/'result.json')]
    if not todo:return
    rt=None;banks=None
    try:
        for n,row in enumerate(todo):
            path=root/'readout'/row['case_id']/'result.json';tick=time.perf_counter();cache=None;meter=None
            if path.exists():base.append(root/'interrupted_reads.jsonl',dict(case_id=row['case_id'],previous=a.read(path)))
            result={k:row[k] for k in ('source','arm','angle','case_id')};result['status']='started_unresolved';a.atomic_json(path,result)
            try:
                if row['status']!='ready':raise ValueError(row['message'])
                for name in ('image','capture','baseline'):
                    if a.sha(Path(row[name+'_path']))!=row[name+'_sha256']:raise ValueError('Changed source '+name)
                old=a.read(Path(row['baseline_path']));cap=a.read(Path(row['capture_path']))
                if rt is None:
                    t=time.perf_counter();rt=m.ToyRuntime(w.f.configuration(),transformer=False) if args.synthetic else m.Runtime(w.f.configuration(),transformer=False)
                    banks=base.bank_for_case(rt,row)
                    base.append(root/'model_load_history.jsonl',dict(seconds=time.perf_counter()-t,device=str(rt.device),dtype=str(rt.dtype),loaded=['VAE encoder only']))
                if w.torch.cuda.is_available():w.torch.cuda.reset_peak_memory_stats()
                meter=c.CountedRuntime(rt)
                with w.torch.no_grad():
                    with w.loop.Image.open(row['image_path']) as im:rgb=w.core.from_image(im,rt.device)
                    received=c.observed(rgb,row['angle'])
                    ident=dict(run=a.sha(root/'run.json'),image=row['image_sha256'],baseline=row['baseline_sha256'],case_id=row['case_id'])
                    cache=p.CachedViews(meter,banks,received,root/'view_cache'/row['case_id']/'scores.json',ident,a.read,a.atomic_json)
                    cache.seed(old['detections']);routes={}
                    for key in banks:
                        routes[key]=p.detect(cache,key,cap['scans'][key]['proposals'],old['detections'][key]['blind'])
                    # Truth audit strictly follows both final blind decisions.
                    attack=dict(name='angle',angle=row['angle'],crop=[0,0,768,768])
                    audits={key:b.audit(route,{**cap['scans'][key],'all_candidates':[]},c.assignment(row['source']),attack,768,768,base.has_markers(row,key)) for key,route in routes.items()}
                cache.flush();result.update(status='completed',routes=routes,audits=audits,
                    baseline_path=row['baseline_path'],baseline_sha256=row['baseline_sha256'],fixed_top2_unchanged=all(routes[k]['proposals']==cap['scans'][k]['proposals'] for k in banks))
                del rgb,received
            except Exception as e:result.update(status='failed',message=str(e));traceback.print_exc()
            finally:
                if cache is not None:cache.flush()
            result.update(seconds=time.perf_counter()-tick,new_encodes=cache.new_encodes if cache else 0,cache_hits=cache.hits if cache else 0,
                encode_seconds=cache.seconds if cache else 0,logical_calls=meter.counts if meter else {},
                peak_allocated_bytes=w.torch.cuda.max_memory_allocated() if w.torch.cuda.is_available() else 0)
            a.atomic_json(path,result);base.append(root/'cost_history.jsonl',{k:result[k] for k in ('case_id','status','seconds','new_encodes','cache_hits','encode_seconds','logical_calls','peak_allocated_bytes')})
            print('Backend',n+1,'/',len(todo),row['case_id'],result['status'],'remaining seconds',round(result['seconds']*(len(todo)-n-1)),'last-case extrapolation; pair eligibility varies',flush=True)
    finally:
        if rt is not None:rt.close()

def report(root,args):
    from pair_report import report as build
    build(root,a,c,base,cases())

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['inspect','run','report'])
    for name in ('worker','frozen','input','base'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--synthetic',action='store_true');args=parser.parse_args();setup(args.worker,args.frozen);root=initialize(args)
    import fcntl
    with (root/'execution.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);tick=time.perf_counter()
        try:{'inspect':inspect,'run':execute,'report':report}[args.stage](root,args)
        finally:base.append(root/'execution_history.jsonl',dict(stage=args.stage,seconds=time.perf_counter()-tick))

if __name__=='__main__':main()
