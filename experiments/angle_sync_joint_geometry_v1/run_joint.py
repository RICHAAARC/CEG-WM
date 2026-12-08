"""Read-only saved-RGB experiment; archived top2 reused, VAE encoder only."""
import argparse, copy, csv, json, sys, time, traceback, uuid, shutil
from pathlib import Path
HERE = Path(__file__).resolve().parent

def setup(worker, frozen):
    sys.path.insert(0, str(worker)); sys.path.insert(0, str(frozen))
    global run, w, a, m, c, j
    import run_closure as run
    run.setup(worker); w,a,m,c = run.w,run.a,run.m,run.c
    import joint_reader as j

def image_path(source, case):
    parent = Path(a.read(source/'run.json')['source_run'])
    return run.image_path(source, parent, case)

def initialize(args):
    if args.base.resolve().is_relative_to(args.source.resolve()) or args.source.resolve().is_relative_to(args.base.resolve()):
        raise ValueError('Output and source must be independent')
    identity = {'stage': j.CONFIG['stage'], 'mode': 'synthetic_engineering_only' if args.synthetic else 'sd35_saved_RGB',
                'source_run': str(args.source), 'source_run_sha256': a.sha(args.source/'run.json'), 'config': j.CONFIG,
                'new_code': {n: a.sha(HERE/n) for n in ('joint_reader.py','run_joint.py')},
                'frozen_code': {n: a.sha(args.frozen/n) for n in ('coexist.py','joint_closure.py','closure_reader.py','run_closure.py')}}
    root = args.base/'runs'/a.digest(identity)[:20]; root.mkdir(parents=True,exist_ok=True)
    if (root/'run.json').exists() and a.read(root/'run.json') != identity: raise ValueError('Identity mismatch')
    a.atomic_json(root/'run.json',identity); a.atomic_json(args.base/'latest_run.json',{'root':str(root)})
    w.torch.set_num_threads(2 if args.synthetic else 4)
    return root

def inspect(root,args):
    tick=time.perf_counter(); source=a.read(args.source/'run.json'); parent=Path(source['source_run'])
    inputs=[args.source/'run.json',args.source/'summary.json',args.source/'paired_readout.csv',parent/'run.json']
    if not args.synthetic:
        if args.source.name!=j.CONFIG['source_run_id'] or source['mode']!='sd35_real': raise ValueError('Wrong source run')
        for name,sha in a.read(parent/'run.json')['resume_code'].items():
            if a.sha(args.worker/name)!=sha: raise ValueError('Frozen worker changed: '+name)
        for name in ('coexist.py','joint_closure.py','closure_reader.py','run_closure.py'):
            if a.sha(args.frozen/name)!=source['code'][name]: raise ValueError('Frozen driver changed: '+name)
    if source['config']!=c.CONFIG: raise ValueError('Source configuration mismatch')
    for case in run.cases():
        p=run.path(args.source,case); old=a.read(p); im=image_path(args.source,case)
        if old['status']!='completed' or any(old[k]!=case[k] for k in case): raise ValueError('Incomplete/mismatched saved condition: '+str(p))
        if a.sha(im)!=old['image_sha256']: raise ValueError('Saved RGB changed')
        for key in ('main','wrong'):
            scan=old['scan'][key]; blind=old['detections'][key]['blind']
            if len(scan['proposals'])>2 or scan['proposals']!=blind['proposals']: raise ValueError('Saved top2 mismatch')
            if not args.synthetic and any(p['scan_view_angle']!=0 for p in scan['proposals']): raise ValueError('Not original-view proposals')
        inputs.extend([p,im])
        if case['arm']!='unmarked':
            meta=im.with_name('complete.json')
            if a.read(meta)['image_sha256']!=old['image_sha256']: raise ValueError('Marked image metadata mismatch')
            inputs.append(meta)
    snapshot={str(p):a.sha(p) for p in sorted(set(inputs))}
    if (root/'source_snapshot.json').exists() and a.read(root/'source_snapshot.json')!=snapshot: raise ValueError('Source snapshot changed')
    a.atomic_json(root/'source_snapshot.json',snapshot)
    a.atomic_json(root/'inspection.json',{'status':'completed','protected_files':len(snapshot),'planned_physical_conditions':30,
        'planned_key_conditions':60,'null_key_conditions':50,'newly_generated_images':0,'optimization_updates':0,
        'baseline':'archived exact records, no fresh replay claim','seconds':time.perf_counter()-tick})

def unchanged(root):
    return all(Path(p).is_file() and a.sha(Path(p))==sha for p,sha in a.read(root/'source_snapshot.json').items())

def pending(root):
    out=[]
    for case in run.cases():
        p=run.path(root,case)
        if not p.exists(): out.append(case); continue
        row=a.read(p)
        if row['case_id']!=case['case_id']: raise ValueError('Case mismatch')
        if row['status'] in ('completed','failed'): continue
        if row['status']!='started_unresolved': raise ValueError('Unknown status')
        dest=root/'interrupted_reads'/uuid.uuid4().hex; dest.mkdir(parents=True)
        shutil.copyfile(p,dest/'result.json')
        a.atomic_json(dest/'event.json',{'case_id':case['case_id'],'lost_seconds':None,'scope':'unfinished read replay; no write or optimization'})
        p.unlink();out.append(case)
    return out

def execute(root,args):
    todo=pending(root)
    if not todo:return
    # Skip model loading entirely if every pending pair is ineligible.
    needs_vae=any(j.pair_fit(a.read(run.path(args.source,x))['scan'][key]['proposals'])['eligible'] for x in todo for key in ('main','wrong'))
    rt=None; assets={};started=time.perf_counter()
    if needs_vae:
        rt=m.ToyRuntime(w.f.configuration(),transformer=False) if args.synthetic else m.Runtime(w.f.configuration(),transformer=False)
        assets={'main':c.Assets(rt.device),'wrong':c.Assets(rt.device,master=c.WRONG_MASTER)}
    with (root/'model_load_history.jsonl').open('a') as f:f.write(json.dumps({'seconds':time.perf_counter()-started,'loaded':'VAE encoder only' if needs_vae else 'none'})+'\n')
    try:
        for index,case in enumerate(todo):
            tick=time.perf_counter();dest=run.path(root,case);row={**case,'status':'started_unresolved'};a.atomic_json(dest,row)
            try:
                archived=a.read(run.path(args.source,case));p=image_path(args.source,case)
                if a.sha(p)!=archived['image_sha256']:raise ValueError('RGB changed')
                eligible=any(j.pair_fit(archived['scan'][key]['proposals'])['eligible'] for key in ('main','wrong'))
                received=None;meter=c.CountedRuntime(rt) if rt is not None else None
                if w.torch.cuda.is_available():w.torch.cuda.reset_peak_memory_stats()
                if eligible:
                    with w.loop.Image.open(p) as im:rgb=w.core.from_image(im,rt.device)
                    with w.torch.no_grad():received=c.dual.observed(rgb,case['angle'])
                    del rgb
                detections={}
                for key in ('main','wrong'):
                    before=meter.counts['encode'] if meter else 0;begin=time.perf_counter()
                    baseline=archived['detections'][key]
                    result=j.detect(meter,assets.get(key),received,archived['scan'][key]['proposals'],baseline['blind'])
                    c.synchronize()
                    result['cost']={'vae_encodes':meter.counts['encode']-before if meter else 0,'seconds':time.perf_counter()-begin}
                    detections[key]={'baseline':baseline,'new':result}
                # Evaluation truth is accessed only AFTER both detector decisions.
                assignment=next(x for x in c.CONFIG['assignments'] if x['source']==case['source'])
                for det in detections.values():det['geometry_audit']=j.assess(det['new'],assignment,case['angle'])
                row.update(status='completed',detections=detections,image_sha256=archived['image_sha256'],
                    baseline_sha256=a.sha(run.path(args.source,case)),cost={'vae_encodes':meter.counts['encode'] if meter else 0,
                    'seconds':time.perf_counter()-tick,'peak_allocated_bytes':w.torch.cuda.max_memory_allocated() if w.torch.cuda.is_available() else 0})
                del received
            except Exception as e:
                row.update(status='failed',message=str(e));traceback.print_exc();m.clear()
            row['attempt_seconds']=time.perf_counter()-tick;a.atomic_json(dest,row)
            a.atomic_json(root/'progress.json',{'case':case['case_id'],'completed_this_attempt':index+1,'remaining':len(todo)-index-1,'status':row['status']})
            print('Read',case['case_id'],row['status'],'elapsed',round(row['attempt_seconds'],2),'seconds',flush=True)
            if index==0:print('Remaining estimate seconds',round(row['attempt_seconds']*(len(todo)-1),1),'first-condition extrapolation; pair eligibility changes cost',flush=True)
    finally:
        if rt is not None:rt.close()

def report(root,args):
    records=run.read_records(root);rows=[];paths=[];pairs=[]
    for rec in records:
        for key in ('main','wrong'):
            meta={k:rec[k] for k in ('case_id','source','arm','angle','status')};meta['key']=key;row=dict(meta)
            if rec['status']=='completed':
                det=rec['detections'][key];base=det['baseline'];new=det['new'];blind=new['blind'];selected=blind['selected'] or {}
                audit=det['geometry_audit'];geo=audit['selected'] or {}
                row.update(old_accept=base['blind']['accepted'],new_accept=blind['accepted'],direct_accept=base['direct']['accepted'],
                    oracle_accept=base['oracle']['accepted'],old_strict=base['geometry_audit']['strict_full_chain'],new_strict=audit['strict_full_chain'],
                    old_status=base['blind']['status'],new_status=blind['status'],top2=base['capture_audit']['any_active_top2'],
                    mode=new['mode'],pair_eligible=new['pair']['eligible'],gain=blind['accepted'] and not base['blind']['accepted'],
                    loss=base['blind']['accepted'] and not blind['accepted'],**geo,**new['cost'])
                pairs.append({**meta,'eligible':new['pair']['eligible'],'reason':new['pair']['reason'],
                    'fit_angle':new['pair'].get('fit_pose',{}).get('angle'),'length_mismatch_px':new['pair'].get('length_mismatch_px'),
                    'max_fit_residual_px':max(new['pair']['anchor_residuals_px']) if 'anchor_residuals_px' in new['pair'] else None})
                for name,value,accepted in [('direct',base['direct'],base['direct']['accepted']),('old_blind',base['blind']['selected'] or {},base['blind']['accepted']),
                    ('joint_blind',selected,blind['accepted']),('oracle',base['oracle'],base['oracle']['accepted'])]:
                    paths.append({**meta,'route':name,**run.content_fields(value),'accepted':accepted,
                        'estimated_angle':(value.get('pose') or {}).get('angle'),'reference_margin':(value.get('reference') or {}).get('margin')})
            else:
                row['message']=rec.get('message','missing');pairs.append({**meta,'reason':row['message']})
                for name in ('direct','old_blind','joint_blind','oracle'):paths.append({**meta,'route':name,'message':row['message']})
            rows.append(row)
    for name,data in [('paired_readout',rows),('content_paths',paths),('joint_pairs',pairs)]:run.write_csv(root/(name+'.csv'),data)
    metrics=('direct_accept','old_accept','new_accept','oracle_accept','old_strict','new_strict','top2','gain','loss')
    def tally(q):return {'planned':len(q),'completed':sum(x['status']=='completed' for x in q),**{k:sum(bool(x.get(k)) for x in q) for k in metrics},
        'ambiguous':sum(x.get('new_status')=='ambiguous' for x in q),'joint_pair_conditions':sum(bool(x.get('pair_eligible')) for x in q)}
    groups=[]
    for arm in c.CONFIG['arms']:
        for key in ('main','wrong'):
            for angle in c.CONFIG['angles']:groups.append({'arm':arm,'key':key,'angle':angle,**tally([x for x in rows if x['arm']==arm and x['key']==key and x['angle']==angle])})
    run.write_csv(root/'comparison.csv',groups)
    core=[x for x in rows if x['arm']=='combined' and x['key']=='main' and x['angle']!=0]
    zero=[x for x in rows if x['arm']=='combined' and x['key']=='main' and x['angle']==0]
    nulls=[x for x in rows if x['arm']!='combined' or x['key']!='main']
    controls=[x for x in rows if x['source']=='test03' and x['arm']=='combined' and x['key']=='main' and x['angle']==45.5]
    summary={'stage':j.CONFIG['stage'],'status':'completed' if all(x['status']=='completed' for x in records) else 'incomplete',
        'planned_physical_conditions':30,'completed_physical_conditions':sum(x['status']=='completed' for x in records),
        'planned_key_conditions':60,'completed_key_conditions':sum(x['status']=='completed' for x in rows),
        'core_rotated':tally(core),'zero_angle':tally(zero),'nulls':tally(nulls),'preserved_45_5_case':controls,
        'new_null_accepts':sum(bool(x.get('gain')) for x in nulls),'newly_generated_images':0,'optimization_updates':0,
        'source_unchanged':unchanged(root),'threshold':c.THRESHOLD,'threshold_status':j.CONFIG['threshold_status'],
        'baseline_scope':'archived exact top2, direct/oracle and original blind records; no fresh score replay',
        'incremental_vae_encodes':sum(x.get('cost',{}).get('vae_encodes',0) for x in records),
        'read_attempt_seconds':sum(x.get('attempt_seconds',0) for x in records),'content_path_rows':len(paths),
        'missing_or_failed':[x['case_id'] for x in records if x['status']!='completed'],
        'quality_scope':'saved source RGB unchanged; prior sky texture concern and quality review retained',
        'scientific_status':'two-source development diagnostic, not independent validation or calibrated FPR',
        'automatic_expansion':False}
    a.atomic_json(root/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for i,sid in enumerate(c.CONFIG['sources']):
        for route in ('direct','old_blind','joint_blind','oracle'):
            q=[x for x in paths if x['source']==sid and x['arm']=='combined' and x['key']=='main' and x['route']==route]
            axes[i,0].plot(range(5),[int(x['accepted']) if x['status']=='completed' else float('nan') for x in q], 'o-', label=route)
            axes[i,1].plot(range(5),[x.get('content_margin',float('nan')) if x.get('content_margin') is not None else float('nan') for x in q], 'o-',label=route)
        axes[i,0].set_title(sid+' accepted');axes[i,0].set_yticks([0,1]);axes[i,0].set_ylim(-.05,1.05)
        axes[i,1].set_title(sid+' selected content margin');axes[i,1].axhline(c.THRESHOLD,color='grey',linestyle='--')
        for ax in axes[i]:ax.set_xticks(range(5),c.CONFIG['angles']);ax.set_xlabel('Attack angle (categorical grid)');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(root/'comparison.png',dpi=140);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['inspect','read','report'])
    for name in ('worker','frozen','source','base'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--synthetic',action='store_true');args=p.parse_args();setup(args.worker,args.frozen);root=initialize(args)
    if args.stage=='inspect':inspect(root,args);return
    if not (root/'inspection.json').exists() or not unchanged(root):raise ValueError('Inspect first; source must stay unchanged')
    if args.stage=='read':execute(root,args)
    report(root,args)
if __name__=='__main__':main()
