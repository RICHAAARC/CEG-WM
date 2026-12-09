"""Fixed fractional-angle grid on archived nine-region RGB; no write/backend."""
import argparse,gzip,json,sys,time,traceback,uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent


def setup(worker,frozen):
    sys.path.insert(0,str(worker));sys.path.insert(0,str(frozen))
    global old,w,a,m,c,r,s,cap
    import run_support as old
    old.setup(worker,frozen);w,a,m,c,r,s=old.w,old.a,old.m,old.c,old.r,old.s
    import capture as cap


def cases():
    return [dict(source=sid,arm=arm,angle=angle,case_id=f'{sid}/{arm}/{angle:g}')
            for sid in cap.CONFIG['sources'] for arm in cap.CONFIG['arms'] for angle in cap.ANGLES]
def path(root,case):return root/'readout'/case['case_id']/'result.json'
def image_path(args,case):return old.image_path(args,case)
def unchanged(root):return all(Path(p).exists() and a.sha(Path(p))==v for p,v in a.read(root/'source_snapshot.json').items())


def initialize(args):
    if args.base.resolve().is_relative_to(args.source.resolve()) or args.source.resolve().is_relative_to(args.base.resolve()):raise ValueError('Independent output required')
    original=a.read(args.source/'run.json')
    if not args.synthetic and (args.source.name!=cap.CONFIG['source_run'] or original['mode']!='sd35_real'):raise ValueError('Unexpected saved RGB run')
    for n,h in {**original['code'],**original['frozen_code']}.items():
        if a.sha(args.frozen/n)!=h:raise ValueError('Frozen source code changed: '+n)
    identity=dict(stage=cap.CONFIG['stage'],mode='synthetic_engineering_only' if args.synthetic else 'sd35_saved_RGB',config=cap.CONFIG,
        source=str(args.source),source_identity_sha256=a.sha(args.source/'run.json'),
        code={p.name:a.sha(p) for p in HERE.glob('*.py')},frozen_code={p.name:a.sha(p) for p in args.frozen.glob('*.py')},
        worker_code={p.name:a.sha(p) for p in args.worker.glob('*.py')})
    root=args.base/'runs'/s.digest(identity)[:20];root.mkdir(parents=True,exist_ok=True)
    if (root/'run.json').exists() and a.read(root/'run.json')!=identity:raise ValueError('Identity changed')
    a.atomic_json(root/'run.json',identity);a.atomic_json(args.base/'latest_run.json',dict(root=str(root)))
    w.torch.set_num_threads(2 if args.synthetic else 4);w.torch.manual_seed(w.f.configuration()['seed'])
    return root


def inspect(root,args):
    tick=time.perf_counter();inputs=[args.source/'run.json'];images=[]
    for sid in cap.CONFIG['sources']:
        for arm in cap.CONFIG['arms']:
            p=image_path(args,dict(source=sid,arm=arm));inputs.append(p)
            if arm!='unmarked':
                complete=p.with_name('complete.json');inputs.append(complete);meta=a.read(complete)
                if a.sha(p)!=meta['image_sha256'] or meta['updates']!=16:raise ValueError('Saved image/write identity mismatch')
                if meta['budget']['relative_l2_old_union']>.04800005:raise ValueError('Unexpected original budget')
            images.append(dict(source=sid,arm=arm,path=str(p),sha256=a.sha(p)))
    snap={str(p):a.sha(p) for p in sorted(set(inputs))}
    if (root/'source_snapshot.json').exists() and a.read(root/'source_snapshot.json')!=snap:raise ValueError('Source inputs changed')
    geometry=cap.support_geometry();a.atomic_json(root/'source_snapshot.json',snap)
    a.atomic_json(root/'inspection.json',dict(status='completed',images=images,support_geometry=geometry,
        planned_physical_conditions=78,planned_key_conditions=156,planned_channel_rows=312,planned_vae_encodes=1248,
        frozen_support_rule_sha256=a.sha(args.frozen/'support_reader.py'),content_backend_executed=False,
        source_cache_read=False,newly_generated_images=0,optimization_updates=0,seconds=time.perf_counter()-tick))
    print('78 physical conditions /156 key reads /312 channel rows; 1248 shared VAE encodes. No backend or new images.',flush=True)


def pending(root):
    out=[]
    for case in cases():
        p=path(root,case)
        if not p.exists():out.append(case);continue
        record=a.read(p)
        if record['case_id']!=case['case_id']:raise ValueError('Case identity mismatch')
        if record['status']=='completed':
            if a.sha(p.with_name('candidates.json.gz'))!=record['candidate_artifact_sha256']:raise ValueError('Candidate artifact changed')
            continue
        if record['status']=='failed':continue
        if record['status']!='started_unresolved':raise ValueError('Unknown status')
        a.atomic_json(root/'interrupted_reads'/uuid.uuid4().hex/'record.json',record);out.append(case)
    return out


def execute(root,args):
    if not unchanged(root):raise ValueError('Source changed')
    todo=pending(root)
    if not todo:return
    rt=None;cache={};begin=time.perf_counter()
    try:
        tick=time.perf_counter();rt=m.ToyRuntime(w.f.configuration(),transformer=False) if args.synthetic else m.Runtime(w.f.configuration(),transformer=False)
        assets={'main':c.Assets(rt.device),'wrong':c.Assets(rt.device,master=c.WRONG_MASTER)}
        with (root/'model_load_history.jsonl').open('a') as f:f.write(json.dumps(dict(seconds=time.perf_counter()-tick,transformer_loaded=False,vae_calls='encode only'))+'\n')
        for index,case in enumerate(todo):
            dest=path(root,case);tick=time.perf_counter();row={**case,'status':'started_unresolved'};a.atomic_json(dest,row)
            meter=c.CountedRuntime(rt)
            try:
                p=image_path(args,case);expected=a.read(root/'source_snapshot.json')[str(p)]
                if str(p) not in cache:
                    if a.sha(p)!=expected:raise ValueError('RGB changed')
                    with w.loop.Image.open(p) as im:cache[str(p)]=w.core.from_image(im,rt.device)
                if w.torch.cuda.is_available():w.torch.cuda.reset_peak_memory_stats()
                with w.torch.no_grad():
                    received=cap.observed(cache[str(p)],case['angle'])
                    # The scanner sees neither source/arm/angle nor the embedded identity/position.
                    scans,lattices,cost=cap.scan(meter,received,assets)
                    if meter.counts['encode']!=16 or any(len(v['proposals'])>2 for v in scans.values()):raise ValueError('Frozen scan budget/top2 changed')
                    tick_audit=time.perf_counter();assignment=next(x for x in c.CONFIG['assignments'] if x['source']==case['source'])
                    audit={key:cap.audit(scans[key],lattices[key],assignment,case['angle'],asset,key=='main' and case['arm']!='unmarked') for key,asset in assets.items()}
                    audit_seconds=time.perf_counter()-tick_audit
                persist=time.perf_counter();artifact=dest.with_name('candidates.json.gz');tmp=artifact.with_suffix('.tmp')
                tmp.write_bytes(gzip.compress(json.dumps(scans,separators=(',',':'),allow_nan=False).encode(),compresslevel=6));tmp.replace(artifact)
                row.update(status='completed',image_sha256=expected,audit=audit,
                    scans={k:{n:v for n,v in scan.items() if n!='all_candidates'} for k,scan in scans.items()},
                    candidate_artifact_sha256=a.sha(artifact),cost={**cost,'audit_seconds':audit_seconds,'candidate_persist_seconds':time.perf_counter()-persist,
                        'peak_allocated_bytes':w.torch.cuda.max_memory_allocated() if w.torch.cuda.is_available() else 0})
                del received,scans,lattices,audit
            except Exception as e:row.update(status='failed',message=str(e));traceback.print_exc();m.clear()
            row['attempt_seconds']=time.perf_counter()-tick;row['attempt_calls']=dict(meter.counts)
            a.atomic_json(dest,row)
            with (root/'read_attempts.jsonl').open('a') as f:f.write(json.dumps(dict(case_id=case['case_id'],status=row['status'],seconds=row['attempt_seconds'],calls=row['attempt_calls']))+'\n')
            print('Read',case['case_id'],row['status'],'remaining estimate seconds',round(row['attempt_seconds']*(len(todo)-index-1),1),'measured per-condition extrapolation',flush=True)
    finally:
        if rt is not None:rt.close()
        with (root/'execution_history.jsonl').open('a') as f:f.write(json.dumps(dict(seconds=time.perf_counter()-begin))+'\n')
    if not unchanged(root):raise ValueError('Source changed during reading')


def report(root,args):
    if not unchanged(root):raise ValueError('Source changed')
    rows=[];channels=[];records=[];costs=[];missing=[]
    for case in cases():
        p=path(root,case);rec=a.read(p) if p.exists() else {**case,'status':'missing'};records.append(rec)
        if rec['status']!='completed':missing.append(dict(case_id=case['case_id'],status=rec['status'],message=rec.get('message')))
        else:costs.append(rec['cost'])
        for key in cap.CONFIG['keys']:
            row={**case,'key':key,'status':rec['status'],'has_matching_markers':key=='main' and case['arm']!='unmarked'}
            if rec['status']=='completed':
                audit=rec['audit'][key];scan=rec['scans'][key]
                row.update({k:v for k,v in audit.items() if k not in ('channels','null_scope')})
                row.update(raw_candidate_count=scan['raw_candidate_count'],proposals=scan['proposals'])
                for item in audit['channels']:
                    channels.append({**case,'key':key,'status':rec['status'],**{k:v for k,v in item.items() if k not in ('nearest_phase_diagnostics','diagnostic_scope')}})
            else:
                for ch in (45,47):channels.append({**case,'key':key,'status':rec['status'],'channel':ch,'captured':False,'failure_stage':'missing_or_failed_read'})
            rows.append(row)
    curves={}
    for arm in ('nine','no_content'):
        curves[arm]={}
        for sid in cap.CONFIG['sources']:
            rr=[x for x in rows if x['source']==sid and x['arm']==arm and x['key']=='main']
            cc=[x for x in channels if x['source']==sid and x['arm']==arm and x['key']=='main']
            curves[arm][sid]=dict(completed=sum(x['status']=='completed' for x in rr),planned=13,
                any_top2_points=[x['angle'] for x in rr if x.get('any_captured',False)],
                any_top2_runs=cap.sampled_runs({x['angle']:x.get('any_captured',False) for x in rr}),
                both_top2_points=[x['angle'] for x in rr if x.get('both_captured',False)],
                per_channel={str(ch):dict(center_captured=any(x['angle']==ch and x.get('captured',False) for x in cc if x['channel']==ch),
                    runs=cap.sampled_runs({x['angle']:x.get('captured',False) for x in cc if x['channel']==ch})) for ch in (45,47)})
        common={angle:all(angle in curves[arm][sid]['any_top2_points'] for sid in cap.CONFIG['sources']) for angle in cap.ANGLES}
        curves[arm]['common_any_top2_points']=[x for x in cap.ANGLES if common[x]]
        curves[arm]['common_any_top2_runs']=cap.sampled_runs(common)
    controls=[]
    for arm in cap.CONFIG['arms']:
        for key in cap.CONFIG['keys']:
            q=[x for x in rows if x['arm']==arm and x['key']==key]
            controls.append(dict(arm=arm,key=key,planned=26,completed=sum(x['status']=='completed' for x in q),
                any_capture=sum(x.get('any_captured',False) for x in q),nominal_coordinate_matches=sum(x.get('nominal_any_top2',False) for x in q),
                conditions_with_proposals=sum(bool(x.get('proposals')) for x in q),
                maximum_legal_margin=max((x['maximum_legal_margin'] for x in q if x.get('maximum_legal_margin') is not None),default=None),
                meaning='marker-positive control without payload' if key=='main' and arm=='no_content' else 'geometry discovery, not content acceptance'))
    for name,data in [('capture_curves',rows),('channel_curves',channels),('controls',controls)]:old.write_csv(root/(name+'.csv'),data)
    summary=dict(stage=cap.CONFIG['stage'],mode='synthetic_engineering_only' if args.synthetic else 'sd35_saved_RGB',status='completed' if not missing else 'incomplete_with_failures_retained',
        planned_conditions=78,completed_conditions=78-len(missing),planned_key_conditions=156,completed_key_conditions=2*(78-len(missing)),
        planned_channel_rows=312,channel_rows=len(channels),attack_angles=list(cap.ANGLES),reader_rotation_angles=[0],spatial_phases=16,top2=2,
        curves=curves,controls=controls,planned_vae_encodes=1248,completed_scan_vae_encodes=sum(x['vae_encodes'] for x in costs),
        scan_seconds=sum(x['seconds'] for x in costs),audit_seconds=sum(x['audit_seconds'] for x in costs),candidate_persist_seconds=sum(x['candidate_persist_seconds'] for x in costs),
        peak_allocated_bytes=max((x['peak_allocated_bytes'] for x in costs),default=0),source_unchanged=True,
        newly_generated_images=0,optimization_updates=0,source_cache_read=False,backend_executed=False,
        boundary_and_content_rules='frozen, not invoked in discovery-only experiment',
        missing_or_failed=missing,scientific_status='two-source front-end capture diagnosis; no continuous coverage, payload, geometry precision or FPR claim',
        quality_scope='saved RGB unchanged; prior review remains pending',automatic_expansion=False,
        spacing_decision='report sampled gaps first; no automatic channel count or new multi-channel write; shared-budget coverage must be tested')
    a.atomic_json(root/'summary.json',summary);plot(root,channels);print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


def plot(root,channels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,6),sharex=True)
    for i,sid in enumerate(cap.CONFIG['sources']):
        for ch in (45,47):
            q=[x for x in channels if x['source']==sid and x['arm']=='nine' and x['key']=='main' and x['channel']==ch]
            axes[i,0].plot([x['angle'] for x in q],[int(x.get('captured',False)) for x in q],'o-',label=str(ch)+' label')
            axes[i,1].plot([x['angle'] for x in q],[x.get('margin_gap') if x.get('margin_gap') is not None else float('nan') for x in q],'o-',label=str(ch)+' label')
        axes[i,0].set_title(sid+' / sampled top2 capture');axes[i,0].set_yticks([0,1]);axes[i,0].legend()
        axes[i,1].set_title(sid+' / true-minus-false margin');axes[i,1].axhline(0,color='gray',lw=.8);axes[i,1].legend()
    for ax in axes.flat:ax.set_xticks(cap.ANGLES);ax.tick_params(axis='x',rotation=75,labelsize=7);ax.grid(alpha=.2)
    axes[1,0].set_xlabel('Attack angle, degrees (sampling only)');axes[1,1].set_xlabel('Attack angle, degrees')
    fig.tight_layout();fig.savefig(root/'capture_curves.png',dpi=140);plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('inspect','read','report'))
    for key in ('worker','frozen','source','base'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--synthetic',action='store_true');args=p.parse_args();setup(args.worker,args.frozen);root=initialize(args)
    {'inspect':inspect,'read':execute,'report':report}[args.stage](root,args)
    print('Results:',root,flush=True)


if __name__=='__main__':main()
