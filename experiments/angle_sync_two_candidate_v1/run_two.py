"""Saved RGB only. Independent CAL first; old 12-source TEST becomes diagnostic."""
import argparse,csv,hashlib,json,os,platform,shutil,sys,time,traceback,uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent

def setup(worker):
    sys.path.insert(0,str(worker))
    global w,t,a,m
    import run_confirmation as w
    import two_candidate as t
    a,m=w.a,w.m

def roster(split):
    if split=='cal':return [{**c,'split':'cal','primary':False,'is_null':True} for c in w.cal.cases()]
    return [{**w.meta(c),'split':'diagnostic','pose':c[3]} for c in w.cases()]

def record_path(root,c):return root/c['split']/c['case_id']/'result.json'
def records(root,split):return [a.read(record_path(root,c)) if record_path(root,c).exists() else {**c,'status':'missing'} for c in roster(split)]

def inputs(cal,diag):
    image_paths={w.prior.image_path(cal if split=='cal' else diag,c['config'],c['source'],c['arm']) for split in ('cal','diagnostic') for c in roster(split)}
    paths=image_paths|{cal/'run.json',cal/'frozen_acceptance.json',diag/'run.json',diag/'summary.json',diag/'readout.csv'}
    return {str(p):a.sha(p) for p in sorted(paths)}

def init(args):
    ci,di=a.read(args.cal/'run.json'),a.read(args.diag/'run.json')
    policy={'stage':'saved_RGB_fixed_top2_reference_content_v1','mode':'synthetic_engineering_only' if args.synthetic else 'sd35_saved_RGB',
        'cal_root':str(args.cal),'diagnostic_root':str(args.diag),'cal_identity':a.sha(args.cal/'run.json'),
        'diagnostic_identity':a.sha(args.diag/'run.json'),'policy':t.POLICY,
        'driver_code':{p.name:a.sha(p) for p in HERE.glob('*.py')},'frozen_worker':di.get('resume_code',{}),
        'old_content_threshold':w.design()['threshold']}
    root=args.base/'runs'/a.digest(policy)[:20];root.mkdir(parents=True,exist_ok=True)
    p=root/'run.json'
    if p.exists() and a.read(p)!=policy:raise ValueError('Output identity changed')
    a.atomic_json(p,policy);a.atomic_json(args.base/'latest_run.json',{'root':str(root)})
    m.clear();w.torch.set_num_threads(2 if args.synthetic else 4);w.torch.manual_seed(w.f.configuration()['seed'])
    return root,policy

def inspect(root,args):
    cali,di=a.read(args.cal/'run.json'),a.read(args.diag/'run.json')
    if not args.synthetic:
        if args.cal.name!='f29f630dc2d397b57f5f' or args.diag.name!='11d258d9f4175b307e9f':raise ValueError('Wrong saved runs')
        if a.read(args.diag/'summary.json')['completed_conditions']!=720:raise ValueError('Old run must be complete')
        if not w.integrity(args.cal,di):raise ValueError('Original CAL assets changed')
        for name,sha in di['resume_code'].items():
            if a.sha(args.worker/name)!=sha:raise ValueError('Frozen code changed: '+name)
        if len(roster('cal'))!=720 or len(roster('diagnostic'))!=720:raise ValueError('Roster changed')
    cs,ds=w.cal.sources(),w.sources()
    for field in ('seed','prompt'):
        if {s[field] for s in cs}&{s[field] for s in ds}:raise ValueError('CAL/diagnostic overlap: '+field)
    if cali['sources']!=cs or di['sources']!=ds:raise ValueError('Saved source roster mismatch')
    if cali['writer']!=di['writer']:raise ValueError('Writer configuration differs')
    snap=inputs(args.cal,args.diag);dest=root/'source_snapshot.json'
    if dest.exists() and a.read(dest)!=snap:raise ValueError('Saved RGB or assets changed')
    a.atomic_json(dest,snap)
    a.atomic_json(root/'inspection.json',{'status':'completed','source_files_hashed':len(snap),
        'cal_sources':len(cs),'diagnostic_sources':len(ds),'source_disjoint_by_seed_prompt':True,
        'scope':'existing CAL reused as calibration, not independent new validation; old TEST now diagnostic',
        'old_results_read_only':True,'new_generation':False,'optimization_updates':0})

def unchanged(root):return all(Path(p).exists() and a.sha(Path(p))==sha for p,sha in a.read(root/'source_snapshot.json').items())

def pending(root,split):
    todo=[]
    for c in roster(split):
        p=record_path(root,c)
        if not p.exists():todo.append(c);continue
        old=a.read(p)
        if old['case_id']!=c['case_id'] or old['split']!=split:raise ValueError('Record identity changed')
        if old['status'] in ('completed','failed'):continue
        if old['status']!='started_unresolved':raise ValueError('Unknown saved status')
        dest=root/'interrupted_attempts'/uuid.uuid4().hex;dest.mkdir(parents=True)
        shutil.copyfile(p,dest/'result.json')
        if a.sha(p)!=a.sha(dest/'result.json'):raise ValueError('Archive failed')
        a.atomic_json(dest/'event.json',{'case_id':c['case_id'],'split':split,'lost_seconds':None,'reason':'resume interrupted read, no outcome-based retry'})
        p.unlink();todo.append(c)
    return todo

def asset(root):
    f=a.read(root/'frozen_acceptance.json')
    if f['run_identity']!=a.sha(root/'run.json'):raise ValueError('Calibration identity mismatch')
    for name,sha in f['records_sha256'].items():
        if a.sha(root/name)!=sha:raise ValueError('CAL result changed')
    return f

def evaluate(result,decision,c,assets):
    selected=decision['selected_index']
    rr=result['candidates'][selected] if selected is not None else {'pose':None,'proposals':result['proposals'],'content_accept':False}
    # All truth is applied AFTER blind pose selection and acceptance.
    x=next(x for x in w.assignments() if x['source']==c['source'])
    ev=w.prior.frozen.assess(rr,x,c['pose'],c['variant'])
    code=bool(rr.get('pose') and rr['pose'].get('marker_index')==assets.identity_index(x['site'],x['channel']))
    return {**ev,'code_identity_correct':code,'strict_full_chain':bool(decision['accepted'] and ev['joint_chain_success'] and code)}

def read_split(root,args,split):
    frozen=asset(root) if split=='diagnostic' else None
    todo=pending(root,split)
    if not todo:return
    rt=(m.ToyRuntime if args.synthetic else m.Runtime)(w.f.configuration(),transformer=False)
    snapshot=a.read(root/'source_snapshot.json');before=sum(r['status']=='completed' for r in records(root,split))
    historical={}
    if split=='diagnostic':
        with (args.diag/'readout.csv').open(newline='') as f:historical={r['case_id']:r for r in csv.DictReader(f)}
    try:
        for c in todo:
            dest=record_path(root,c);row={**c,'status':'started_unresolved'};a.atomic_json(dest,row);start=time.perf_counter()
            try:
                source=args.cal if split=='cal' else args.diag
                path=w.prior.image_path(source,c['config'],c['source'],c['arm'])
                if a.sha(path)!=snapshot[str(path)]:raise ValueError('Saved RGB changed')
                with w.loop.Image.open(path) as im:rgb=w.core.from_image(im,rt.device)
                # Attack harness is outside detector; no assignment/angle passed to scan/refine.
                rgb=w.core.quantize_ste(w.geo.attack(rgb,c['pose']['angle'],c['pose']['crop']))
                namespace=(w.cal.design() if split=='cal' else w.design())['wrong_key_namespace']
                key=w.MASTER if c['detector_key']=='main' else namespace+'/'+c['source']
                assets=w.Assets(rt.device,c['variant'],key)
                scan,lattices=w.ObjectiveScanner(rt,assets).scan(rgb)
                detection=t.detect(rt,assets,rgb,scan)
                row.update(status='completed',detection=detection,image_sha256=snapshot[str(path)])
                if split=='diagnostic':
                    decision=t.decide(detection['candidates'],frozen['threshold'])
                    baseline=detection['baseline'];old_accept=w.accept(baseline,w.design()['threshold'])
                    bi=detection['baseline_index'];bd={'selected_index':bi,'accepted':old_accept}
                    row.update(dual=decision,dual_evaluation=evaluate(detection,decision,c,assets),
                        baseline_accept=old_accept,baseline_evaluation=evaluate(detection,bd,c,assets),
                        baseline_at_dual_threshold=w.accept(baseline,frozen['threshold']))
                    row['candidate_evaluations']=[evaluate(detection,{'selected_index':i,'accepted':w.accept(candidate,frozen['threshold'])},c,assets)
                        for i,candidate in enumerate(detection['candidates'])]
                    x=next(x for x in w.assignments() if x['source']==c['source'])
                    loc=w.audit(scan,lattices,x,c['pose'],assets)
                    row['localization']={k:loc[k] for k in ('top1','top2','true_candidate_margin','highest_false_location_margin')}
                    previous=historical[c['case_id']]
                    if previous['status']!='completed':raise ValueError('Historical baseline incomplete')
                    pa=previous['calibrated_accept']=='True';pj=previous['joint_pass']=='True'
                    pm=float(previous['content_margin']) if previous['content_margin'] else None
                    row['historical_baseline']={'accept':pa,'strict_full_chain':pj,
                        'cost':{'seconds':float(previous['seconds']),'vae_encodes':int(previous['vae_encodes'])},
                        'decisions_equal':old_accept==pa,'full_chain_equal':row['baseline_evaluation']['strict_full_chain']==pj,
                        'content_margin_delta':(w.statistic(baseline)-pm) if w.statistic(baseline) is not None and pm is not None else None}
                del rgb,lattices,assets,scan
            except Exception as e:
                row.update(status='failed',message=str(e)[:1000]);traceback.print_exc();m.clear()
            row['attempt_seconds']=time.perf_counter()-start;a.atomic_json(dest,row)
            before+=int(row['status']=='completed')
            a.atomic_json(root/(split+'_progress.json'),{'completed':before,'planned':len(roster(split)),'last_case':c['case_id'],'last_status':row['status'],'time':time.time()})
            print(split,c['case_id'],row['status'],f'{before}/{len(roster(split))}',flush=True)
    finally:rt.close()

def freeze(root):
    rr=records(root,'cal');f=t.calibrate(rr,[c['case_id'] for c in roster('cal')])
    f.update(run_identity=a.sha(root/'run.json'),records_sha256={str(record_path(root,c).relative_to(root)):a.sha(record_path(root,c)) for c in roster('cal')},
        source_count=len(w.cal.sources()),independent_unit='source, not condition',diagnostic_used=False)
    path=root/'frozen_acceptance.json'
    if path.exists() and a.read(path)!=f:raise ValueError('Frozen acceptance immutable')
    a.atomic_json(path,f);print('Frozen dual threshold:',f['threshold'],flush=True)

def report(root):
    rr=records(root,'diagnostic');cal=records(root,'cal');rows=[];groups=[]
    for r in rr:
        v={k:r[k] for k in ('case_id','config','source','arm','pose_id','detector_key','primary','is_null','status')}
        if r['status']=='completed':
            ev=r['dual_evaluation'];d=r['dual'];i=d['selected_index'];selected=r['detection']['candidates'][i] if i is not None else None
            v.update(baseline_accept=r['baseline_accept'],baseline_joint=r['baseline_evaluation']['strict_full_chain'],
                baseline_at_dual_threshold=r['baseline_at_dual_threshold'],dual_accept=d['accepted'],dual_status=d['status'],
                dual_joint=ev['strict_full_chain'],top2=r['localization']['top2'],code_identity_correct=ev['code_identity_correct'],
                angle_error=ev.get('angle_error'),origin_error_px=ev.get('origin_error_px'),marker_error_px=ev.get('marker_error_px'),
                content_rank=selected['content']['rank'] if selected else None,content_margin=selected['content']['margin'] if selected else None,
                baseline_replay_equal=r['historical_baseline']['decisions_equal'],baseline_chain_replay_equal=r['historical_baseline']['full_chain_equal'],
                seconds=r['detection']['cost']['seconds'],vae_encodes=r['detection']['cost']['vae_encodes'],
                historical_baseline_seconds=r['historical_baseline']['cost']['seconds'],historical_baseline_encodes=r['historical_baseline']['cost']['vae_encodes'])
        rows.append(v)
    w.b.write_csv(root/'paired_readout.csv',rows)
    for route in ('AB_local','ABC_spatial'):
        for arm in w.prior.frozen.ARMS:
            for key in ('main','wrong'):
                for scope in ('all_poses','core'):
                    z=[r for r in rows if r['config']==route and r['arm']==arm and r['detector_key']==key and (scope!='core' or r['primary'])]
                    groups.append({'route':route,'arm':arm,'key':key,'scope':scope,'planned':len(z),'completed':sum(x['status']=='completed' for x in z),
                        **{k:sum(bool(x.get(k)) for x in z) for k in ('baseline_accept','baseline_joint','dual_accept','dual_joint')},
                        'ambiguous':sum(x.get('dual_status')=='ambiguous' for x in z),
                        'gains':sum(x.get('dual_accept',False) and not x.get('baseline_accept',False) for x in z),
                        'losses':sum(x.get('baseline_accept',False) and not x.get('dual_accept',False) for x in z)})
    w.b.write_csv(root/'comparison.csv',groups)
    complete=sum(r['status']=='completed' for r in rr);null=[r for r in rows if r['is_null']];gates={}
    for route in ('AB_local','ABC_spatial'):
        route_rows=[r for r in rows if r['config']==route]
        core=[r for r in route_rows if r['arm']=='combined' and r['detector_key']=='main' and r['primary']]
        negatives=[r for r in route_rows if r['is_null']]
        cover={arm:sum(r.get('top2',False) for r in route_rows if r['arm']==arm and r['detector_key']=='main' and r['primary']) for arm in ('marker_only','combined')}
        joint=sum(r.get('dual_joint',False) for r in core);n=sum(r.get('dual_accept',False) for r in negatives)
        gates[route]={'core_planned':len(core),'core_content_accepted':sum(r.get('dual_accept',False) for r in core),
            'core_strict_full_chain':joint,'core_top2':cover,'null_planned':len(negatives),'null_accepted':n,
            'strict_numerical_gate':len(core)==12 and all(r['status']=='completed' for r in route_rows) and joint==12 and all(v==12 for v in cover.values()) and n==0,
            'core_content_gains':sum(r.get('dual_accept',False) and not r.get('baseline_accept',False) for r in core),
            'core_content_losses':sum(r.get('baseline_accept',False) and not r.get('dual_accept',False) for r in core),
            'quality_gate':'separate prior-image review still required'}
    s={'stage':'saved_RGB_fixed_top2_reference_content_v1','status':'completed' if complete==len(rr) and (root/'frozen_acceptance.json').exists() else 'incomplete',
       'cal_completed':sum(r['status']=='completed' for r in cal),'cal_planned':len(cal),'diagnostic_completed':complete,'diagnostic_planned':len(rr),
       'threshold':a.read(root/'frozen_acceptance.json')['threshold'] if (root/'frozen_acceptance.json').exists() else None,
       'baseline_replay_decisions_equal':all(r.get('baseline_replay_equal',False) and r.get('baseline_chain_replay_equal',False) for r in rows) if complete==len(rr) else None,
       'null_accepts':sum(r.get('dual_accept',False) for r in null),'null_planned':len(null),
       'new_null_accepts':sum(r.get('dual_accept',False) and not r.get('baseline_accept',False) for r in null),
       'route_gates':gates,
       'source_unchanged':unchanged(root),'newly_generated_images':0,'optimization_updates':0,
       'quality_scope':'saved RGB unchanged; prior naturalness review remains pending',
       'scientific_status':'diagnostic only; former TEST is now used for method diagnosis, not independent confirmation',
       'automatic_expansion':False,'missing_or_failed':[r['case_id'] for r in rr if r['status']!='completed']}
    a.atomic_json(root/'summary.json',s);print(json.dumps({k:v for k,v in s.items() if k!='missing_or_failed'},ensure_ascii=False,indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['inspect','cal_read','freeze','diagnostic_read','report'])
    for name in ('worker','base','cal','diag'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--synthetic',action='store_true');args=p.parse_args();setup(args.worker)
    if any(args.base.resolve().is_relative_to(x.resolve()) or x.resolve().is_relative_to(args.base.resolve()) for x in (args.cal,args.diag)):raise ValueError('Output must be separate')
    root,identity=init(args)
    with (root/'runtime_attempts.jsonl').open('a') as f:
        f.write(json.dumps({'stage':args.stage,'time':time.time(),'torch':w.torch.__version__,'python':platform.python_version(),'gpu':w.torch.cuda.get_device_name(0) if w.torch.cuda.is_available() else 'none'})+'\n')
    if args.stage=='inspect':inspect(root,args);return
    if not (root/'inspection.json').exists():raise ValueError('Inspect first')
    if not unchanged(root):raise ValueError('Read-only inputs changed')
    if args.stage=='cal_read':read_split(root,args,'cal')
    elif args.stage=='freeze':freeze(root)
    elif args.stage=='diagnostic_read':read_split(root,args,'diagnostic')
    if args.stage in ('report','diagnostic_read'):report(root)

if __name__=='__main__':main()
