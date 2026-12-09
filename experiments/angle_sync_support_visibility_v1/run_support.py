"""Reader-only continuation from immutable RGB and selected poses; resumable per view."""
import argparse
import copy
import csv
import json
import sys
import time
import traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent


def setup(worker,frozen):
    sys.path.insert(0,str(worker));sys.path.insert(0,str(frozen))
    global base,w,a,m,c,r,s
    import run_nine as base
    base.setup(worker,frozen);w,a,m,c,r=base.w,base.a,base.m,base.c,base.r
    import support_reader as s


def cases():return base.cases()
def output(root,case):return root/'readout'/case['case_id']/'result.json'
def source_record(args,case):return args.source/'readout'/case['case_id']/'result.json'
def image_path(args,case):
    origin=a.read(args.source/'run.json')
    return base.image_path(args.source,Path(origin['source_run']),case)


def initialize(args):
    if args.base.resolve().is_relative_to(args.source.resolve()) or args.source.resolve().is_relative_to(args.base.resolve()):
        raise ValueError('Independent output directory required')
    source=a.read(args.source/'run.json')
    if not args.synthetic:
        if args.source.name!='ed8e5de512aea702b3ab' or source['mode']!='sd35_real':raise ValueError('Unexpected saved run')
    for name,sha in source['code'].items():
        if a.sha(args.frozen/name)!=sha:raise ValueError('Nine-region frozen code mismatch: '+name)
    for name,sha in source['frozen_code'].items():
        if a.sha(args.frozen/name)!=sha:raise ValueError('Dependency mismatch: '+name)
    identity=dict(config=s.CONFIG,source_run=str(args.source),source_sha256=a.sha(args.source/'run.json'),
        mode='synthetic_engineering_only' if args.synthetic else 'sd35_saved_RGB',
        code={p.name:a.sha(p) for p in HERE.glob('*.py')},
        frozen_code={p.name:a.sha(p) for p in args.frozen.glob('*.py')},
        worker_code={p.name:a.sha(p) for p in args.worker.glob('*.py')})
    root=args.base/'runs'/s.digest(identity)[:20];root.mkdir(parents=True,exist_ok=True)
    if (root/'run.json').exists() and a.read(root/'run.json')!=identity:raise ValueError('Output identity changed')
    a.atomic_json(root/'run.json',identity);a.atomic_json(args.base/'latest_run.json',dict(root=str(root)))
    w.torch.set_num_threads(2 if args.synthetic else 4)
    return root


def snapshot(args):
    paths=[args.source/'run.json']
    for case in cases():
        p=source_record(args,case);paths.extend([p,image_path(args,case)])
        if image_path(args,case).with_name('complete.json').exists():paths.append(image_path(args,case).with_name('complete.json'))
    return {str(p):a.sha(p) for p in sorted(set(paths))}


def inspect(root,args):
    tick=time.perf_counter();snap=snapshot(args)
    if (root/'source_snapshot.json').exists() and snap!=a.read(root/'source_snapshot.json'):raise ValueError('Saved inputs changed')
    rows=[];planned_views=0
    for case in cases():
        rec=a.read(source_record(args,case))
        if rec['status']!='completed' or rec['case_id']!=case['case_id']:raise ValueError('Missing/failed source condition '+case['case_id'])
        if rec['image_sha256']!=a.sha(image_path(args,case)):raise ValueError('RGB identity changed')
        views=set()
        for key in ('main','wrong'):
            for route in ('direct','blind','oracle'):
                data=rec['detections'][key][route];s.replay(data)
                planned=s.prepare(data,*rec['observed_size'])
                for i,new in enumerate(planned):
                    if new['additional_slots']:views.add(s.pose_token(new['pose']))
                    rows.append(dict(case_id=case['case_id'],key=key,route=route,candidate=i,
                        old_readable=data['candidates'][i]['predicted_readable_copies'],new_readable=new['predicted_readable_copies'],
                        additional=new['additional_slots'],removed=new['removed_slots']))
        planned_views+=len(views)
    a.atomic_json(root/'source_snapshot.json',snap)
    a.atomic_json(root/'inspection.json',dict(status='completed',physical_conditions=32,key_mode_conditions=128,paths=384,
        planned_null_conditions=96,planned_unique_additional_views=planned_views,eligibility=rows,
        baseline_decisions_replayed=True,source_cache_read=False,seconds=time.perf_counter()-tick))
    print('Inspection: 32 physical /128 key-mode /384 paths; additional exact saved views:',planned_views,flush=True)


def ensure_unchanged(root,args):
    if snapshot(args)!=a.read(root/'source_snapshot.json'):raise ValueError('Saved inputs changed')


def execute(root,args):
    ensure_unchanged(root,args);rt=None;assets=None;tick_all=time.perf_counter()
    try:
        for index,case in enumerate(cases()):
            dest=output(root,case)
            if dest.exists() and a.read(dest)['status'] in ('completed','failed'):continue
            if dest.exists():
                a.atomic_json(root/'interrupted'/str(time.time_ns())/'record.json',a.read(dest))
            row={**case,'status':'started_unresolved'};a.atomic_json(dest,row);tick=time.perf_counter();calls=0
            try:
                old=a.read(source_record(args,case));prepared={};view_cache={};received=None;overlap=[];view_cost=[]
                # Freeze all sets, including controls, before any new score. No truth in this step.
                for key in ('main','wrong'):
                    prepared[key]={}
                    for route in ('direct','blind','oracle'):
                        original=old['detections'][key][route];s.replay(original)
                        prepared[key][route]=s.prepare(original,*old['observed_size'])
                for route in ('direct','blind','oracle'):
                    for key in ('main','wrong'):
                        for ci,new in enumerate(prepared[key][route]):
                            if not new['additional_slots']:continue
                            token=s.pose_token(new['pose']);cachefile=root/'view_scores'/case['case_id']/(token+'.json')
                            if token not in view_cache:
                                if cachefile.exists():
                                    cached=a.read(cachefile)
                                    if cached['pose']!=new['pose'] or cached['image_sha256']!=old['image_sha256']:raise ValueError('View cache identity mismatch')
                                    view_cache[token]=cached
                                else:
                                    if rt is None:
                                        load=time.perf_counter();rt=m.ToyRuntime(w.f.configuration(),transformer=False) if args.synthetic else m.Runtime(w.f.configuration(),transformer=False)
                                        assets={'main':c.Assets(rt.device),'wrong':c.Assets(rt.device,master=c.WRONG_MASTER)}
                                        with (root/'model_load_history.jsonl').open('a') as f:f.write(json.dumps(dict(seconds=time.perf_counter()-load,transformer_loaded=False,model='VAE encoder calls only'))+'\n')
                                    if received is None:
                                        with w.loop.Image.open(image_path(args,case)) as im:rgb=w.core.from_image(im,rt.device)
                                        received=c.observed(rgb,case['attack'])
                                        if list(received.shape[-2:][::-1])!=old['observed_size']:raise ValueError('Received dimensions mismatch')
                                    # Encode once per exact view; score both keys at the predetermined eligible slots.
                                    slots=sorted({slot for k in prepared for rr in prepared[k].values() for cand in rr
                                        if cand.get('pose') and s.pose_token(cand['pose'])==token
                                        for slot in cand['predicted_readable_copies']})
                                    start=time.perf_counter()
                                    if w.torch.cuda.is_available():w.torch.cuda.reset_peak_memory_stats()
                                    with w.torch.no_grad():
                                        field=r.old.encode(rt,r.geo.rectify(received,new['pose']['angle'],new['pose']['translation']))
                                        scores={k:s.score_field(field,bank,slots) for k,bank in assets.items()}
                                    c.synchronize();calls+=1
                                    cached=dict(pose=new['pose'],image_sha256=old['image_sha256'],scores=scores,
                                        seconds=time.perf_counter()-start,vae_encodes=1,
                                        peak_allocated_bytes=w.torch.cuda.max_memory_allocated() if w.torch.cuda.is_available() else 0)
                                    a.atomic_json(cachefile,cached);view_cache[token]=cached;del field
                            cached=view_cache[token]
                            for slot in new['additional_slots']:
                                new['copies'][str(slot)]=cached['scores'][key][str(slot)];new['score_origin'][str(slot)]='additional_saved_pose_encode'
                            original=old['detections'][key][route]['candidates'][ci]
                            for slot,prior in original['copies'].items():
                                fresh=cached['scores'][key].get(slot)
                                if fresh is not None:
                                    overlap.append(dict(key=key,route=route,candidate=ci,slot=int(slot),
                                        max_score_error=max(abs(x-y) for x,y in zip(fresh['scores'],prior['scores'])),
                                        decisions_equal=all(fresh[k]==prior[k] for k in ('accepted','credible_conflict','rank'))))
                detections={}
                for key in ('main','wrong'):
                    detections[key]={route:s.finish(old['detections'][key][route],prepared[key][route]) for route in ('direct','blind','oracle')}
                # Truth auditing AFTER all detector decisions: no feedback into eligibility or content selection.
                angle,t=c.pose_truth(case['attack']);truth=s.visibility(dict(angle=angle,translation=t),*old['observed_size'])
                row.update(status='completed',detections=detections,source_result_sha256=a.sha(source_record(args,case)),
                    image_sha256=old['image_sha256'],truth_support_visibility=truth,
                    overlap_replay=overlap,view_cost=[dict(token=k,seconds=v['seconds'],vae_encodes=v['vae_encodes'],peak_allocated_bytes=v['peak_allocated_bytes']) for k,v in view_cache.items()],
                    this_attempt_vae_encodes=calls,geometry_and_archived_scores_unchanged=True)
                del received,view_cache,prepared
            except Exception as e:
                row.update(status='failed',message=str(e));traceback.print_exc()
            row['attempt_seconds']=time.perf_counter()-tick;a.atomic_json(dest,row)
            print('Read',case['case_id'],row['status'],'new encodes',calls,'remaining estimate seconds',round(row['attempt_seconds']*(31-index),1),'condition extrapolation; resume cache changes cost',flush=True)
    finally:
        if rt is not None:rt.close()
        with (root/'execution_history.jsonl').open('a') as f:f.write(json.dumps(dict(seconds=time.perf_counter()-tick_all))+'\n')
    ensure_unchanged(root,args)


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def report(root,args):
    ensure_unchanged(root,args);rows=[];regions=[];candidates=[];errors=[];overlap=[];cost=[]
    for case in cases():
        p=output(root,case);rec=a.read(p) if p.exists() else {**case,'status':'missing'}
        old=a.read(source_record(args,case))
        if rec['status']!='completed':errors.append(dict(case_id=case['case_id'],status=rec['status'],message=rec.get('message')))
        overlap.extend(rec.get('overlap_replay',[]));cost.extend(rec.get('view_cost',[]))
        for key in ('main','wrong'):
            for mode in ('single','nine'):
                null=key=='wrong' or case['arm'] in ('no_content','unmarked')
                for route in ('direct','blind','oracle'):
                    row=dict(source=case['source'],arm=case['arm'],attack=case['attack']['name'],case_id=case['case_id'],key=key,mode=mode,route=route,null=null,status=rec['status'])
                    if rec['status']=='completed':
                        before=old['detections'][key][route]['decisions'][mode];after=rec['detections'][key][route]['decisions'][mode]
                        row.update(old_accept=before['accepted'],new_accept=after['accepted'],gain=not before['accepted'] and after['accepted'],loss=before['accepted'] and not after['accepted'],
                            old_status=before['status'],new_status=after['status'],old_type=before['acceptance_type'],new_type=after['acceptance_type'],old_selected=before['selected_index'],new_selected=after['selected_index'])
                        if route=='blind':
                            idx=after['selected_index'];audit=old['detections'][key]['audit']
                            selected=audit['candidates'][idx] if idx is not None else None
                            row.update(old_strict_full_chain=audit['modes'][mode]['strict_full_chain'],new_strict_full_chain=bool(selected and after['accepted'] and selected['strict_geometry'] and selected['visible_set_correct']))
                        for ci,info in enumerate(after['candidate_decisions']):candidates.append({**row,'candidate':ci,**info})
                    rows.append(row)
            if rec['status']=='completed':
                for route in ('direct','blind','oracle'):
                    for ci,new in enumerate(rec['detections'][key][route]['candidates']):
                        prior=old['detections'][key][route]['candidates'][ci]
                        for slot in range(1,10):
                            sv=next((v for v in new['support_visibility'] if v['slot']==slot),{})
                            ov=next((v for v in prior['region_visibility'] if v['slot']==slot),{})
                            score=new['copies'].get(str(slot));tv=rec['truth_support_visibility'][slot-1]
                            regions.append(dict(case_id=case['case_id'],key=key,route=route,candidate=ci,slot=slot,
                                pose=new.get('pose'),old_window_clearance=ov.get('clearance_px'),support_clearance=sv.get('clearance_px'),
                                old_readable=slot in prior['predicted_readable_copies'],new_readable=slot in new['predicted_readable_copies'],
                                true_support_readable=tv['readable'],true_support_clearance=tv['clearance_px'],
                                score_origin=new['score_origin'].get(str(slot),'archived_excluded' if score else 'not_read'),
                                rank=score['rank'] if score else None,margin=score['margin'] if score else None,
                                accepted=score['accepted'] if score else None,credible_conflict=score['credible_conflict'] if score else None))
    groups=[]
    for arm in ('single','nine','no_content','unmarked'):
        for attack in c.CASES:
            for mode in c.CONFIG['modes']:
                for route in ('direct','blind','oracle'):
                    q=[x for x in rows if x['arm']==arm and x['attack']==attack['name'] and x['mode']==mode and x['route']==route and x['key']=='main']
                    groups.append(dict(arm=arm,attack=attack['name'],mode=mode,route=route,planned=len(q),completed=sum(x['status']=='completed' for x in q),old_accept=sum(x.get('old_accept',False) for x in q),new_accept=sum(x.get('new_accept',False) for x in q),gain=sum(x.get('gain',False) for x in q),loss=sum(x.get('loss',False) for x in q)))
    nulls={route:dict(planned=96,completed=sum(x['status']=='completed' for x in rows if x['null'] and x['route']==route),
        old_accept=sum(x.get('old_accept',False) for x in rows if x['null'] and x['route']==route),
        new_accept=sum(x.get('new_accept',False) for x in rows if x['null'] and x['route']==route),
        new_accept_events=sum(x.get('gain',False) for x in rows if x['null'] and x['route']==route)) for route in ('direct','blind','oracle')}
    summary=dict(stage=s.CONFIG['stage'],mode='synthetic_engineering_only' if args.synthetic else 'sd35_saved_RGB',status='completed' if not errors else 'incomplete_with_failures_retained',
        planned_physical_conditions=32,completed_physical_conditions=32-len(errors),planned_key_mode_conditions=128,planned_paths=384,completed_paths=sum(x['status']=='completed' for x in rows),
        source_unchanged=True,baseline_decisions_equal=True,geometry_and_archived_scores_unchanged=not errors,
        null_comparison=nulls,missing_or_failed=errors,newly_generated_images=0,optimization_updates=0,
        new_view_encodes_recorded=len(cost),new_view_encoding_seconds=sum(v['seconds'] for v in cost),peak_allocated_bytes=max((v['peak_allocated_bytes'] for v in cost),default=0),
        overlap_replay=dict(count=len(overlap),max_abs_error=max((v['max_score_error'] for v in overlap),default=None),decisions_equal=all(v['decisions_equal'] for v in overlap),scope='diagnostic only; old scores never overwritten; includes ranking'),
        threshold=c.THRESHOLD,threshold_status='unchanged development scalar; new aggregate rule not calibrated',
        quality_scope='saved RGB unchanged; prior quality review remains pending',scientific_status='two-source development diagnosis only',automatic_expansion=False)
    for name,data in [('paired_readout',rows),('comparison',groups),('region_comparison',regions),('candidate_paths',candidates),('overlap_replay',overlap)]:write_csv(root/(name+'.csv'),data)
    a.atomic_json(root/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('inspect','read','report'))
    for key in ('worker','frozen','source','base'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--synthetic',action='store_true');args=p.parse_args();setup(args.worker,args.frozen);root=initialize(args)
    if args.stage=='inspect':inspect(root,args)
    elif args.stage=='read':execute(root,args)
    else:report(root,args)
    print('Results:',root,flush=True)


if __name__=='__main__':main()
