"""Saved candidate -> frozen reference/content backend, all arms and keys."""
import argparse,copy,gzip,json,sys,time,traceback,uuid
from pathlib import Path
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent

def setup(worker,frozen):
    sys.path[:0]=[str(frozen),str(worker)]
    global caprun,w,a,m,c,r,s,cap,b
    import run_capture as caprun
    caprun.setup(worker,frozen);w,a,m,c,r,s,cap=caprun.w,caprun.a,caprun.m,caprun.c,caprun.r,caprun.s,caprun.cap
    import backend as b

def cases():return caprun.cases()
def record(root,case,key,order):return root/'readout'/case['case_id']/key/(order+'.json')
def source_record(args,case):return args.source/'readout'/case['case_id']/'result.json'
def image_path(args,case):
    return caprun.image_path(SimpleNamespace(source=Path(a.read(args.source/'run.json')['source'])),case)
def append(path,value):
    with path.open('a',encoding='utf-8') as f:f.write(json.dumps(value,allow_nan=False)+'\n')
def unchanged(root):return caprun.unchanged(root)

def initialize(args):
    origin=a.read(args.source/'run.json')
    if not args.synthetic and (args.source.name!=b.CONFIG['source_capture_run'] or origin['mode']!='sd35_saved_RGB'):raise ValueError('Wrong capture run')
    for n,h in {**origin['code'],**origin['frozen_code']}.items():
        if a.sha(args.frozen/n)!=h:raise ValueError('Frozen capture/backend code changed: '+n)
    for n,h in origin['worker_code'].items():
        if a.sha(args.worker/n)!=h:raise ValueError('Frozen worker changed: '+n)
    for src in (args.source,Path(origin['source'])):
        if args.base.resolve().is_relative_to(src.resolve()) or src.resolve().is_relative_to(args.base.resolve()):raise ValueError('Independent output required')
    identity=dict(stage=b.CONFIG['stage'],mode='synthetic_engineering_only' if args.synthetic else 'sd35_saved_RGB',
        config=b.CONFIG,source=str(args.source),source_sha256=a.sha(args.source/'run.json'),
        code={p.name:a.sha(p) for p in HERE.glob('*.py')},
        expected_manifest_sha256=a.sha(HERE/'expected_inputs.json'),
        frozen_code={p.name:a.sha(p) for p in args.frozen.glob('*.py')},worker_code={p.name:a.sha(p) for p in args.worker.glob('*.py')})
    identity=json.loads(json.dumps(identity));root=args.base/'runs'/s.digest(identity)[:20];root.mkdir(parents=True,exist_ok=True)
    if (root/'run.json').exists() and a.read(root/'run.json')!=identity:raise ValueError('Output identity changed')
    a.atomic_json(root/'run.json',identity);a.atomic_json(args.base/'latest_run.json',dict(root=str(root)))
    w.torch.set_num_threads(2 if args.synthetic else 4);w.torch.manual_seed(w.f.configuration()['seed']);return root

def inspect(root,args):
    tick=time.perf_counter();inputs=[args.source/'run.json'];plans=[];expected=a.read(HERE/'expected_inputs.json');pair_types={}
    for case in cases():
        p=source_record(args,case);z=p.with_name('candidates.json.gz');rgb=image_path(args,case)
        inputs.extend([p,z,rgb]);rec=a.read(p)
        if rec['status']!='completed' or rec['case_id']!=case['case_id']:raise ValueError('Incomplete capture '+case['case_id'])
        if a.sha(z)!=rec['candidate_artifact_sha256'] or a.sha(rgb)!=rec['image_sha256']:raise ValueError('Saved input changed')
        if not args.synthetic:
            for f in (p,z):
                rel=str(f.relative_to(args.source)).replace('\\','/')
                if a.sha(f)!=expected['files'][rel]:raise ValueError('Input differs from full offline analysis: '+rel)
        banks=json.loads(gzip.decompress(z.read_bytes()));plan=dict(case_id=case['case_id'],image_sha256=a.sha(rgb),keys={})
        for key in ('main','wrong'):
            scan=banks[key]
            if len(scan['phase_counts'])!=16 or any(v['scan_view_angle']!=0 for v in scan['all_candidates']):raise ValueError('Scan protocol changed')
            old=b.reorder(scan,'margin');new=b.reorder(scan,'score')
            if old!=scan['proposals'] or old!=rec['scans'][key]['proposals']:raise ValueError('Archived top2 replay failed')
            if not args.synthetic and s.digest(new)!=expected['new_top2'][case['case_id']+'/'+key]:raise ValueError('Full offline new-top2 replay failed')
            plan['keys'][key]=dict(margin=old,score=new)
            for order,pp in plan['keys'][key].items():
                fit=r.pair_fit(pp);kind='pair' if fit['eligible'] else 'independent';pair_types[kind]=pair_types.get(kind,0)+1
        a.atomic_json(root/'plans'/case['case_id']/'proposals.json',plan);plans.append(plan)
    snap={str(p):a.sha(p) for p in sorted(set(inputs))}
    if (root/'source_snapshot.json').exists() and a.read(root/'source_snapshot.json')!=snap:raise ValueError('Source snapshot changed')
    a.atomic_json(root/'source_snapshot.json',snap)
    # Identical per-key proposal sequences can reuse the whole frozen backend result.
    unique=sum(len({s.digest(pp) for pp in v.values()}) for p in plans for v in p['keys'].values())
    info=dict(status='completed',physical_conditions=78,key_conditions=156,planned_backend_paths=312,
        old_top2_replay=156,new_top2_offline_replay=156 if not args.synthetic else None,
        unique_proposal_paths=unique,pair_types=pair_types,
        conservative_backend_encode_upper_bound=unique*(2*(81+175)+2),
        bound_scope='upper bound before label/visibility checks and exact-view cache; not time estimate',
        no_frontend_scan=True,source_cache_read=False,newly_generated_images=0,optimization_updates=0,seconds=time.perf_counter()-tick)
    a.atomic_json(root/'inspection.json',info);print(json.dumps(info,indent=2),flush=True)

def todo(root):
    pending=[]
    for case in cases():
        paths=[record(root,case,key,order) for key in ('main','wrong') for order in b.CONFIG['orders']]
        if any(not p.exists() or a.read(p)['status']=='started_unresolved' for p in paths):pending.append(case)
    return pending

def execute(root,args):
    if not unchanged(root):raise ValueError('Saved source changed')
    pending=todo(root)
    if not pending:return
    rt=None;start=time.perf_counter()
    try:
        for index,case in enumerate(pending):
            plan=a.read(root/'plans'/case['case_id']/'proposals.json');cache=None;received=None;tick=time.perf_counter();complete=0
            for key in ('main','wrong'):
                for order in b.CONFIG['orders']:
                    p=record(root,case,key,order)
                    if p.exists() and a.read(p)['status'] in ('completed','failed'):continue
                    if p.exists():a.atomic_json(root/'interrupted'/uuid.uuid4().hex/'record.json',a.read(p))
                    row=dict(**case,key=key,order=order,status='started_unresolved');a.atomic_json(p,row);begin=time.perf_counter()
                    try:
                        pp=plan['keys'][key][order]
                        alternative=record(root,case,key,'margin')
                        if order=='score' and pp==plan['keys'][key]['margin'] and alternative.exists() and a.read(alternative)['status']=='completed':
                            prior=a.read(alternative);row.update(copy.deepcopy(prior));row.update(order=order,reused_exact_path='margin',this_attempt_vae_encodes=0)
                        else:
                            if cache is None:
                                if rt is None:
                                    load=time.perf_counter();rt=m.ToyRuntime(w.f.configuration(),transformer=False) if args.synthetic else m.Runtime(w.f.configuration(),transformer=False)
                                    assets={'main':c.Assets(rt.device),'wrong':c.Assets(rt.device,master=c.WRONG_MASTER)}
                                    append(root/'model_load_history.jsonl',dict(seconds=time.perf_counter()-load,transformer_loaded=False,model_calls='VAE encoder only',device=str(rt.device)))
                                with w.loop.Image.open(image_path(args,case)) as im:rgb=w.core.from_image(im,rt.device)
                                received=cap.observed(rgb,case['angle'])
                                if w.torch.cuda.is_available():w.torch.cuda.reset_peak_memory_stats()
                                identity=dict(run_sha256=a.sha(root/'run.json'),case_id=case['case_id'],image_sha256=plan['image_sha256'])
                                cache=b.ViewCache(rt,assets,received,root/'view_cache'/case['case_id']/'scores.json',identity,a.read,a.atomic_json)
                            before=cache.new_encodes
                            route=b.detect(cache,key,pp);cache.flush()
                            # Truth starts HERE, after pose selection, visibility and final decisions.
                            assignment=next(x for x in c.CONFIG['assignments'] if x['source']==case['source'])
                            archived=json.loads(gzip.decompress(source_record(args,case).with_name('candidates.json.gz').read_bytes()))[key]['all_candidates']
                            ranked=archived if order=='margin' else sorted(archived,key=lambda x:-x['winner_score'])
                            audit=b.audit(route,dict(proposals=pp,all_candidates=ranked),assignment,
                                dict(angle=case['angle'],crop=[0,0,768,768]),768,768,key=='main' and case['arm']!='unmarked')
                            row.update(status='completed',route=route,audit=audit,image_sha256=plan['image_sha256'],
                                this_attempt_vae_encodes=cache.new_encodes-before,reused_exact_path=None)
                        complete+=1
                    except Exception as e:
                        row.update(status='failed',message=str(e));traceback.print_exc()
                    finally:
                        if cache is not None:cache.flush()
                    row['attempt_seconds']=time.perf_counter()-begin;a.atomic_json(p,row)
                    append(root/'path_attempts.jsonl',dict(case_id=case['case_id'],key=key,order=order,status=row['status'],seconds=row['attempt_seconds'],new_encodes=row.get('this_attempt_vae_encodes')))
                    print('Backend',case['case_id'],key,order,row['status'],flush=True)
            if cache:
                stats=dict(case_id=case['case_id'],seconds=time.perf_counter()-tick,new_encodes=cache.new_encodes,cache_hits=cache.hits,
                    encode_seconds=cache.seconds,committed_reference_views=len(cache.data['reference']),committed_content_views=len(cache.data['content']),
                    peak_allocated_bytes=w.torch.cuda.max_memory_allocated() if w.torch.cuda.is_available() else 0)
                append(root/'cost_history.jsonl',stats)
            print('Condition complete',index+1,'/',len(pending),'remaining estimate seconds',round((time.perf_counter()-tick)*(len(pending)-index-1)),
                  'measured current-condition extrapolation; negatives and cache may differ',flush=True)
            del cache,received
    finally:
        if rt is not None:rt.close()
        append(root/'execution_history.jsonl',dict(seconds=time.perf_counter()-start))
    if not unchanged(root):raise ValueError('Saved source changed')

def report(root,args):
    if not unchanged(root):raise ValueError('Saved source changed')
    rows=[];regions=[];missing=[];paths=[]
    for case in cases():
        for key in ('main','wrong'):
            pair={}
            for order in b.CONFIG['orders']:
                p=record(root,case,key,order);rec=a.read(p) if p.exists() else dict(status='missing')
                row=dict(**case,key=key,order=order,status=rec['status'],null=key=='wrong' or case['arm']!='nine')
                if rec['status']!='completed':missing.append(dict(**row,message=rec.get('message')))
                else:
                    route=rec['route'];audit=rec['audit'];decision=route['decisions']['nine'];selected=audit['modes']['nine']['selected']
                    row.update(captured=audit['top2'],accepted=decision['accepted'],decision=decision['status'],acceptance_type=decision['acceptance_type'],
                        strict_full_chain=audit['modes']['nine']['strict_full_chain'],angle_error=selected.get('angle_error') if selected else None,
                        origin_error_px=selected.get('origin_error_px') if selected else None,marker_error_px=selected.get('marker_error_px') if selected else None,
                        support_visibility_correct=selected.get('support_readable_set_correct') if selected else None)
                    for ci,(candidate,diag) in enumerate(zip(route['candidates'],audit['candidates'])):
                        paths.append(dict(**row,candidate=ci,pose=candidate.get('pose'),**{('candidate_'+k):v for k,v in diag.items()},
                            content_decision=decision['candidate_decisions'][ci]))
                        for slot in range(1,10):
                            score=candidate['copies'].get(str(slot));tv=audit['true_support_visibility'][slot-1]
                            regions.append(dict(**row,candidate=ci,slot=slot,predicted_readable=slot in candidate['predicted_readable_copies'],
                                true_readable=tv['readable'],read=score is not None,score=score))
                pair[order]=row
            old,new=pair['margin'],pair['score'];row={k:v for k,v in old.items() if k not in ('order','status')}
            row={k:v for k,v in row.items() if k in ('source','arm','angle','case_id','key','null')}
            for order,x in pair.items():row.update({order+'_'+k:v for k,v in x.items() if k not in row})
            row.update(content_gain=bool(new.get('accepted') and not old.get('accepted')),content_loss=bool(old.get('accepted') and not new.get('accepted')),
                strict_loss=bool(old.get('strict_full_chain') and not new.get('strict_full_chain')),
                paired_complete=all(x['status']=='completed' for x in pair.values()))
            rows.append(row)
    groups=[]
    for arm in cap.CONFIG['arms']:
        for key in ('main','wrong'):
            q=[x for x in rows if x['arm']==arm and x['key']==key]
            groups.append(dict(arm=arm,key=key,planned=26,completed=sum(x['paired_complete'] for x in q),
                old_capture=sum(x.get('margin_captured',False) for x in q),new_capture=sum(x.get('score_captured',False) for x in q),
                old_content=sum(x.get('margin_accepted',False) for x in q),new_content=sum(x.get('score_accepted',False) for x in q),
                old_strict=sum(x.get('margin_strict_full_chain',False) for x in q),new_strict=sum(x.get('score_strict_full_chain',False) for x in q),
                gains=sum(x['content_gain'] and x['paired_complete'] for x in q),losses=sum(x['content_loss'] and x['paired_complete'] for x in q)))
    pos=[x for x in rows if not x['null']];null=[x for x in rows if x['null']]
    markerpos=[x for x in rows if x['key']=='main' and x['arm']!='unmarked']
    checks=dict(all_paths_completed=not missing,source_unchanged=True,
        marker_capture_52=sum(x.get('score_captured',False) for x in markerpos)==52,
        multi_copy_content_26=sum(x.get('score_accepted',False) and x.get('score_acceptance_type')=='multi_copy' for x in pos)==26,
        strict_full_chain_26=sum(x.get('score_strict_full_chain',False) for x in pos)==26,
        no_content_losses=not any(x['content_loss'] for x in pos),no_strict_losses=not any(x['strict_loss'] for x in pos),
        null_zero_130=len(null)==130 and not any(x.get('score_accepted',False) for x in null),
        restored_angles_read_content=all(x.get('score_accepted',False) for x in pos if x['source']=='test03' and x['angle'] in (45.5,45.75)))
    cached=[]
    for p in (root/'view_cache').glob('*/*/*/scores.json'):
        d=a.read(p);cached.append(len(d['reference'])+len(d['content']))
    content_gate=all(v for k,v in checks.items() if k!='strict_full_chain_26') and not args.synthetic
    strict_gate=content_gate and checks['strict_full_chain_26']
    summary=dict(stage=b.CONFIG['stage'],mode='synthetic_engineering_only' if args.synthetic else 'sd35_saved_RGB',
        status='completed' if not missing else 'incomplete_with_failures_retained',planned_conditions=78,planned_key_conditions=156,planned_backend_paths=312,
        completed_backend_paths=312-len(missing),completed_paired_conditions=sum(x['paired_complete'] for x in rows),
        comparison=groups,decision_checks=checks,numerical_content_closure_gate_pass=content_gate,
        numerical_strict_full_chain_gate_pass=strict_gate,
        positive_planned=26,null_planned=130,old_null_accepts=sum(x.get('margin_accepted',False) for x in null),
        new_null_accepts=sum(x.get('score_accepted',False) for x in null),new_null_events=sum(x['content_gain'] and x['paired_complete'] for x in null),
        source_unchanged=True,missing_or_failed=missing,frontend_encodes=0,committed_cached_backend_encodes=sum(cached),
        newly_generated_images=0,optimization_updates=0,models_called=['VAE encoder only'],
        quality_review='prior saved-image review still separate; no new naturalness claim',
        threshold=c.THRESHOLD,threshold_status='unchanged development scalar; new full acceptance rule uncalibrated',
        scientific_status='two-source post-selection development comparison, not independent confirmation',
        automatic_expansion=False,twenty_one_channel_stage_executed=False)
    for name,data in [('paired_readout',rows),('comparison',groups),('candidate_paths',paths),('region_readout',regions)]:caprun.old.write_csv(root/(name+'.csv'),data)
    a.atomic_json(root/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('inspect','read','report'))
    for key in ('worker','frozen','source','base'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--synthetic',action='store_true');args=parser.parse_args();setup(args.worker,args.frozen);root=initialize(args)
    {'inspect':inspect,'read':execute,'report':report}[args.stage](root,args);print('Results:',root,flush=True)

if __name__=='__main__':main()
