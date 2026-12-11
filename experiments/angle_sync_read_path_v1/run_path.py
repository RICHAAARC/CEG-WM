"""Read-only saved-RGB path diagnostic. No writer or content backend is invoked."""
import argparse,csv,gzip,json,time,traceback,sys,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent

def setup(worker,frozen):
    global base,a,c,r,p,m,w
    import run21 as base
    base.setup(worker,frozen);a,c,r,m,w=base.a,base.c,base.r,base.m,base.w
    import path_reader as p

def cases():return base.cases()
def terminal(path):return path.exists() and a.read(path).get('status') in ('completed','failed')
def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)

def initialize(args):
    if args.base.resolve().is_relative_to(args.input.resolve()) or args.input.resolve().is_relative_to(args.base.resolve()):
        raise ValueError('Output must be independent')
    run=a.read(args.input/'run.json')
    if not args.synthetic:
        expected=a.read(HERE/'input_expected.json')
        if a.sha(args.input/'run.json')!=expected['run_sha256']:raise ValueError('Unexpected source run')
        for group,path in [('code',HERE),('worker_code',args.worker),('frozen_code',args.frozen)]:
            for name,sha in run[group].items():
                if a.sha(path/name)!=sha:raise ValueError('Frozen runtime mismatch '+name)
    identity=dict(stage='saved_RGB_padding_phase_path_diagnostic_v1',input=str(args.input),
        input_sha256=a.sha(args.input/'run.json'),mode='engineering_only' if args.synthetic else 'sd35_saved_RGB',
        code={n:a.sha(HERE/n) for n in ('run_path.py','path_reader.py','path_report.py')},variants=p.VARIANTS,
        phases=r.PHASES,top2=2,common_center_bounds='[48,width-48] x [48,height-48]',
        planned_physical=len(cases()),planned_key_records=2*len(cases()),planned_new_encodes=2*len(cases()),
        source_generation=False,optimization_updates=0,backend=False,
        protocol='same-runtime pad0/pad32 phase0; archived16 and archived phase0 replay; EVAL32 fixed for all paths; not TRAIN-loss replay')
    identity=json.loads(json.dumps(identity));root=args.base/'runs'/a.digest(identity)[:20];root.mkdir(parents=True,exist_ok=True)
    if (root/'run.json').exists() and a.read(root/'run.json')!=identity:raise ValueError('Identity drift')
    a.atomic_json(root/'run.json',identity);a.atomic_json(args.base/'latest_run.json',dict(root=str(root)))
    w.torch.set_num_threads(2 if args.synthetic else 4)
    return root

def inspect(root,args):
    origin=a.read(args.input/'run.json');old_source=Path(origin['source']);plan=[]
    protected={str(args.input/'run.json'):a.sha(args.input/'run.json')}
    for case in cases():
        cap=args.input/'capture'/case['case_id']/'result.json';row={**case,'status':'ready'}
        try:
            rec=a.read(cap)
            if rec['status']!='completed':raise ValueError('Source capture not completed')
            image=base.base.old_image(old_source,case['source']) if case['arm']=='unmarked' else args.input/'images'/case['source']/case['arm']/'image.png'
            if str(image) not in protected:protected[str(image)]=a.sha(image)
            if protected[str(image)]!=rec['image_sha256']:raise ValueError('Saved image changed')
            candidates=Path(rec.get('archived_candidates_path',cap.with_name('candidates.json.gz')))
            if not candidates.exists():raise FileNotFoundError(str(candidates))
            # Candidate compressed bytes are verified against this frozen hash at use.
            # Hash at inspect would double the large Drive read without new evidence.
            row.update(capture_path=str(cap),capture_sha256=a.sha(cap),candidates_path=str(candidates),
                       candidates_sha256=rec['candidates_sha256'],image_path=str(image),image_sha256=rec['image_sha256'])
            protected[str(cap)]=row['capture_sha256']
        except Exception as e:row.update(status='failed_input',message=str(e))
        plan.append(row)
    if (root/'plan.json').exists() and a.read(root/'plan.json')!=plan:raise ValueError('Frozen inputs changed')
    a.atomic_json(root/'plan.json',plan);a.atomic_json(root/'source_snapshot.json',protected)
    a.atomic_json(root/'inspection.json',dict(planned=len(plan),ready=sum(x['status']=='ready' for x in plan),
        missing_or_failed=[x for x in plan if x['status']!='ready'],new_encodes_at_most=2*len(plan),
        source_payload_hashes_checked_during_use=True,new_images=0,updates=0,backend=0))
    print(json.dumps(a.read(root/'inspection.json'),ensure_ascii=False))

def saved_scans(row):
    raw=Path(row['candidates_path']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=row['candidates_sha256']:raise ValueError('Archived candidates changed')
    scans=json.loads(gzip.decompress(raw))
    if 'main' not in scans:scans={k:scans['large_'+k] for k in ('main','wrong')}
    return scans

def execute(root,args):
    plan=a.read(root/'plan.json');todo=[x for x in plan if not terminal(root/'readout'/x['case_id']/'result.json')]
    if not todo:return
    rt=None;banks=None
    try:
        for n,row in enumerate(todo):
            path=root/'readout'/row['case_id']/'result.json';tick=time.perf_counter();meter=None
            if path.exists():
                base.append(root/'interrupted_reads.jsonl',dict(case_id=row['case_id'],previous=a.read(path)))
            result=dict(**{k:row[k] for k in ('source','arm','angle','case_id')},status='started_unresolved')
            a.atomic_json(path,result)
            try:
                if row['status']!='ready':raise ValueError(row['message'])
                if a.sha(Path(row['capture_path']))!=row['capture_sha256'] or a.sha(Path(row['image_path']))!=row['image_sha256']:
                    raise ValueError('Input changed')
                archive=saved_scans(row);cap=a.read(Path(row['capture_path']))
                if rt is None:
                    t=time.perf_counter();rt=m.ToyRuntime(w.f.configuration(),transformer=False) if args.synthetic else m.Runtime(w.f.configuration(),transformer=False)
                    banks=base.bank_for_case(rt,row)
                    base.append(root/'model_load_history.jsonl',dict(seconds=time.perf_counter()-t,device=str(rt.device),dtype=str(rt.dtype),loaded=['VAE encoder only']))
                meter=c.CountedRuntime(rt)
                if w.torch.cuda.is_available():w.torch.cuda.reset_peak_memory_stats()
                with w.torch.no_grad():
                    with w.loop.Image.open(row['image_path']) as im:rgb=w.core.from_image(im,rt.device)
                    received=c.observed(rgb,row['angle']);t=time.perf_counter()
                    unpad,ul=p.scan_single(meter,received,banks,0)
                    padded,pl=p.scan_single(meter,received,banks,32)
                    r.synchronize();encode_scan_seconds=time.perf_counter()-t
                # Freeze all blind pools/proposals before truth-only diagnostics.
                variants={k:dict(writer_common=p.select(unpad[k],common=True),
                    padded_single_common=p.select(padded[k],common=True),padded_single_deployment=p.select(padded[k]),
                    padded16_common=p.select(archive[k],common=True),padded16_deployment=p.select(archive[k]),
                    archived_single_common=p.select(archive[k],phase=(0,0),common=True),
                    archived_single_deployment=p.select(archive[k],phase=(0,0))) for k in banks}
                result.update(audits={},local={},replay={})
                for key in banks:
                    local_u=p.local_diagnostics(ul[key],row['angle'],row['source'])
                    local_p=p.local_diagnostics(pl[key],row['angle'],row['source'])
                    local_a=p.archived_local(cap['audits'][key]);local_a0=p.archived_local(cap['audits'][key],(0,0))
                    result['local'][key]=dict(writer_single=local_u,padded_single=local_p,archived16=local_a)
                    result['replay'][key]=p.replay(padded[key],p.select(archive[key],phase=(0,0)),local_p,local_a0)
                    result['audits'][key]={name:p.summarize(scan,row['angle'],base.has_markers(row,key),row['source'],
                        local_u if name=='writer_common' else local_p if name.startswith('padded_single') else local_a0 if name.startswith('archived_single') else local_a,
                        common=name.endswith('common'),historical_audit=cap['audits'][key] if name=='padded16_deployment' else None) for name,scan in variants[key].items()}
                    # Explicitly keep historical phase0 capture for replay/cost attribution.
                    result['replay'][key]['archive_phase0_common']=p.summarize(p.select(archive[key],phase=(0,0),common=True),row['angle'],base.has_markers(row,key),row['source'],local_a0,True)['pose_compatible_top2']
                    result['replay'][key]['archive_phase0_deployment']=p.summarize(p.select(archive[key],phase=(0,0)),row['angle'],base.has_markers(row,key),row['source'],local_a0)['pose_compatible_top2']
                    if variants[key]['padded16_deployment']['proposals']!=cap['scans'][key]['proposals']:
                        raise ValueError('Archived deterministic top2 replay differs')
                # Only the new candidate pools are materialized; full16 stays read-only.
                cp=path.with_name('fresh_candidates.json.gz');tmp=cp.with_suffix('.tmp')
                tmp.write_bytes(gzip.compress(json.dumps(dict(writer=unpad,padded=padded),allow_nan=False).encode()));tmp.replace(cp)
                result.update(status='completed',fresh_candidates_sha256=a.sha(cp),archived_input=row,
                              scan_seconds=encode_scan_seconds,peak_allocated_bytes=w.torch.cuda.max_memory_allocated() if w.torch.cuda.is_available() else 0)
                del unpad,padded,ul,pl,archive,variants,received,rgb
            except Exception as e:result.update(status='failed',message=str(e));traceback.print_exc();m.clear()
            result.update(seconds=time.perf_counter()-tick,new_calls=meter.counts if meter is not None else {})
            a.atomic_json(path,result);base.append(root/'cost_history.jsonl',dict(case_id=row['case_id'],status=result['status'],seconds=result['seconds'],new_calls=result['new_calls']))
            print('Read',n+1,'/',len(todo),row['case_id'],result['status'],'remaining seconds',round(result['seconds']*(len(todo)-n-1)), 'measured extrapolation',flush=True)
    finally:
        if rt is not None:rt.close()

def report(root,args):
    from path_report import report as make_report
    make_report(root,a,p,c,cases,write_csv)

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
