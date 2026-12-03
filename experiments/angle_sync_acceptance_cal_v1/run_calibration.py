"""Independent null calibration with frozen matched-V2 writers and readers."""
import argparse, csv, importlib.metadata, json, os, platform, sys, time, traceback
from pathlib import Path
import torch
import run_spatial as prior
from common import a,b,m,f,core,loop
from matched_assets import Assets, MASTER, annotate_selected_identity
from readers import JointReferenceDetector
from spatial_reader import ObjectiveScanner
import geometry as geo
from acceptance import calibrate, accept, statistic
import prepare_cal_sources as preparation
HERE=Path(__file__).resolve().parent


def design(): return a.read(HERE/'calibration_config.json')
def configurations(): return [c for c in prior.design()['configs'] if c['id'] in design()['config_ids']]
def sources():
    d=design()
    return [{'id':f'cal{i+1:02d}', 'split':'calibration_null', 'seed':d['source_seed_start']+i,
             'prompt':f'A photograph of {scene}, natural lighting, realistic detail, no text.'}
            for i,scene in enumerate(d['scenes'])]
def assignments():
    return [{'source':r['id'],'site':(i%4)//2,'channel':(-10,10)[i%2]} for i,r in enumerate(sources())]
def cases():
    out=[]
    for config in configurations():
        for row in sources():
            for family in design()['null_families']:
                arm,key=family.rsplit('_',1)
                for pose in prior.frozen.design()['poses']:
                    cid='/'.join((config['id'],row['id'],family,pose['id']))
                    out.append({'case_id':cid,'config':config['id'],'variant':config['variant'],
                        'source':row['id'],'family':family,'arm':arm,'detector_key':key,
                        'pose_id':pose['id'],'pose':pose,'split':'calibration_null'})
    return out
def result_path(root,c):return root/'null_readout'/c['case_id']/'result.json'
def all_records(root):
    return [a.read(result_path(root,c)) if result_path(root,c).exists() else {**c,'status':'missing'} for c in cases()]


def initialize(base,development,synthetic):
    if base.resolve().is_relative_to(development.resolve()) or development.resolve().is_relative_to(base.resolve()):
        raise ValueError('CAL output and development input must not overlap')
    identity={'stage':design()['stage'],'mode':'synthetic_engineering_only' if synthetic else 'sd35_real',
        'calibration':design(),'writer':prior.design(),'geometry':prior.frozen.design(),
        'model':f.configuration(),'sources':sources(),'assignments':assignments(),
        'development_root':str(development),'development_inputs':{
            n:a.sha(development/n) if (development/n).exists() else None for n in ('run.json','readout.csv','summary.json')},
        'code':{str(p.relative_to(HERE)):a.sha(p) for p in sorted(HERE.rglob('*')) if p.suffix in ('.py','.json')},
        'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none',
        'versions':{n:importlib.metadata.version(n) for n in ('torch','diffusers','transformers','numpy','Pillow')},
        'python':platform.python_version()}
    root=base/'runs'/a.digest(identity)[:20];root.mkdir(parents=True,exist_ok=True)
    a.atomic_json(root/'run.json',identity);a.atomic_json(base/'latest_run.json',{'root':str(root)})
    torch.set_num_threads(2 if synthetic else 4);torch.manual_seed(f.configuration()['seed'])
    return root,identity


def integrity(development,identity):
    return all((a.sha(development/n) if (development/n).exists() else None)==v
               for n,v in identity['development_inputs'].items())


def inspect(root,development,identity,synthetic):
    rows=sources();prior_sources=a.read(HERE/'excluded_sources.json')
    for field in ('seed','prompt'):
        if len({r[field] for r in rows})!=24 or {r[field] for r in rows}&{r.get(field) for r in prior_sources}:
            raise ValueError('CAL sources overlap prior sources or each other')
    if len(cases())!=720 or [c['id'] for c in configurations()]!=['AB_local','ABC_spatial']:
        raise ValueError('Frozen case plan mismatch')
    for k,v in a.read(HERE/'cal_frozen_manifest.json').items():
        if a.sha(HERE/k)!=v:raise ValueError('Frozen dependency changed: '+k)
    if design()['relative_l2_union']!=.048 or design()['updates_per_source_per_configuration']!=16:
        raise ValueError('Budget changed')
    if not synthetic:
        if any(v is None for v in identity['development_inputs'].values()):raise ValueError('Missing frozen development results')
        summary=a.read(development/'summary.json')
        if summary['stage']!='matched_codebook_spatial_competition_2x2_development_v2' or summary['status']!='completed':
            raise ValueError('Unexpected or incomplete development run')
    if not integrity(development,identity):raise ValueError('Development inputs changed')
    a.atomic_json(root/'inspection.json',{'status':'completed','planned_sources':24,'planned_null_conditions':720,
        'writer_updates':768,'development_read_only':True,'twelve_test_sources':'not generated or executed'})


def prepare(root,synthetic):
    pending=[]
    for row in sources():
        dest=root/'sources'/row['id']
        if (dest/'complete.json').exists() and (dest/'cache.pt').exists():continue
        if (dest/'generation_attempt.json').exists():
            a.atomic_json(dest/'failure.json',{'status':'interrupted_or_failed_generation','no_retry':True});continue
        pending.append(row)
    for name in ('load_tensor','save_tensor','clear','schedule','prepare_conditions'):
        setattr(preparation,name,getattr(sys.modules[m.Runtime.__module__],name))
    preparation.prepare_sources(f.configuration(),pending,root,a.atomic_json,synthetic)
    if synthetic:
        for row in pending:
            a.atomic_json(root/'sources'/row['id']/'complete.json',{'source':row,'engineering_only':True})


def write(root,synthetic):
    ready=[{'source':r['id'],'status':'ready' if (root/'sources'/r['id']/'complete.json').exists() else 'missing'} for r in sources()]
    a.atomic_json(root/'inputs.json',{'sources':ready})
    # The writer is reused verbatim; only the public roster/config iteration changes.
    original_c,original_a=prior.configurations,prior.assignments
    try:
        prior.configurations=configurations;prior.assignments=assignments
        prior.write(root,root,synthetic)
    finally:prior.configurations,prior.assignments=original_c,original_a


@torch.no_grad()
def read(root,synthetic):
    pending=[c for c in cases() if not result_path(root,c).exists()]
    if not pending:return
    rt=(m.ToyRuntime if synthetic else m.Runtime)(f.configuration(),transformer=False)
    try:
        for c in pending:
            dest=result_path(root,c);value={**c,'status':'started_unresolved'};a.atomic_json(dest,value)
            start=time.perf_counter()
            try:
                path=prior.image_path(root,c['config'],c['source'],c['arm'])
                embed=a.read(path.with_name('embedding.json'))
                if a.sha(path)!=embed['image_sha256']:raise ValueError('Image integrity mismatch')
                with loop.Image.open(path) as im:rgb=core.from_image(im,rt.device)
                rgb=core.quantize_ste(geo.attack(rgb,c['pose']['angle'],c['pose']['crop']))
                master=MASTER if c['detector_key']=='main' else design()['wrong_key_namespace']+'/'+c['source']
                assets=Assets(rt.device,c['variant'],master)
                # No source assignment, private cache, truth pose or original image enters scan/detect.
                scan,lattices=ObjectiveScanner(rt,assets).scan(rgb);del lattices
                detected=JointReferenceDetector(rt,assets,(scan['proposals'],scan['raw_candidate_count'])).detect(rgb)
                annotate_selected_identity(detected);statistic(detected)
                value.update(status='completed',result=detected,scan=scan,image_sha256=a.sha(path),
                    standalone_cost={k:scan['cost'][k]+detected['cost'][k] for k in ('seconds','vae_encodes')})
                del rgb,assets
            except Exception as exc:
                value.update(status='failed',message=str(exc)[:1000]);traceback.print_exc();m.clear()
            value['attempt_seconds']=time.perf_counter()-start;a.atomic_json(dest,value)
            print('CAL',c['case_id'],value['status'],flush=True)
    finally:rt.close()


def freeze(root,identity):
    records=all_records(root)
    value=calibrate(records,[c['case_id'] for c in cases()])
    value.update(stage=design()['stage'],mode=identity['mode'],source_count=24,
        pipeline_identity_sha256=a.digest(identity),
        records_sha256={c['case_id']:a.sha(result_path(root,c)) for c in cases()},
        independent_unit='24 sources; 720 correlated route/family/pose conditions',
        test_execution_authorized_here=False)
    path=root/'frozen_acceptance.json'
    if path.exists() and a.read(path)!=value:raise ValueError('Existing calibration is immutable')
    a.atomic_json(path,value)


def frozen_asset(root,identity):
    asset=a.read(root/'frozen_acceptance.json')
    if asset['pipeline_identity_sha256']!=a.digest(identity):raise ValueError('Frozen pipeline identity mismatch')
    if set(asset['records_sha256'])!={c['case_id'] for c in cases()}:raise ValueError('Frozen CAL roster mismatch')
    for c in cases():
        path=result_path(root,c)
        if not path.exists() or a.sha(path)!=asset['records_sha256'][c['case_id']]:
            raise ValueError('Frozen CAL record changed: '+c['case_id'])
    return asset


def recheck_development(root,development,identity):
    asset=frozen_asset(root,identity)
    if not integrity(development,identity):
        raise ValueError('Frozen pipeline/development mismatch')
    with (development/'readout.csv').open(newline='') as handle:rows=list(csv.DictReader(handle))
    result=[]
    for row in rows:
        if row['config'] not in design()['config_ids']:continue
        if row['refinement_status']!='completed':raise ValueError('Incomplete development readout')
        content=None if row['content_rank']=='' else {'rank':int(row['content_rank']),'margin':float(row['content_margin'])}
        decision=accept({'content':content},asset['threshold'])
        result.append({**row,'calibrated_content_accept':decision,
            'calibrated_joint_pass':decision and row['joint_pass']=='True'})
    if len(result)!=240:raise ValueError('Unexpected development denominator')
    b.write_csv(root/'development_recheck.csv',result)
    positive=[r for r in result if r['arm']=='combined' and r['detector_key']=='main' and r['primary']=='True']
    null=[r for r in result if r['detector_key']=='wrong' or r['arm'] in ('marker_only','reference_only','unmarked')]
    a.atomic_json(root/'development_gate.json',{'positive_core_planned':8,
        'positive_core_accepted':sum(r['calibrated_joint_pass'] for r in positive),
        'null_planned':len(null),'null_accepted':sum(r['calibrated_content_accept'] for r in null),
        'pass':len(positive)==8 and all(r['calibrated_joint_pass'] for r in positive) and not any(r['calibrated_content_accept'] for r in null),
        'scope':'post-freeze development compatibility check; no threshold retuning or independent validation',
        'quality_review':'separate prerequisite; not granted by this numeric gate'})


def gallery(root):
    import types,spatial_gallery as g
    g.a=a;g.b=b;g.loop=types.SimpleNamespace(ARMS=prior.frozen.ARMS,
        image_path=lambda r,s,arm:r/'images'/s/arm/'image.png')
    g.design=lambda:{'routes':configurations(),'source_ids':[r['id'] for r in sources()]}
    g.review_gallery(root,root)


def report(root,development,identity):
    records=all_records(root);rows=[];groups=[]
    asset=frozen_asset(root,identity) if (root/'frozen_acceptance.json').exists() else None
    for r in records:
        row={k:r[k] for k in ('case_id','config','source','family','pose_id','status')}
        row.update(content_margin=None,raw_rank_accept=None,calibrated_accept=None,seconds=None,vae_encodes=None)
        if r['status']=='completed':
            value=statistic(r['result']);row.update(content_margin=value,
                raw_rank_accept=r['result']['content_accept'],
                calibrated_accept=accept(r['result'],asset['threshold']) if asset else None,
                seconds=r['standalone_cost']['seconds'],vae_encodes=r['standalone_cost']['vae_encodes'])
        rows.append(row)
    b.write_csv(root/'calibration_readout.csv',rows)
    for c in configurations():
        for family in design()['null_families']:
            rr=[r for r in rows if r['config']==c['id'] and r['family']==family]
            groups.append({'config':c['id'],'family':family,'planned':72,'completed':sum(r['status']=='completed' for r in rr),
                'raw_rank_accept':sum(bool(r.get('raw_rank_accept')) for r in rr),
                'calibrated_accept':sum(r.get('calibrated_accept',False) or False for r in rr) if asset else None})
    b.write_csv(root/'comparison.csv',groups)
    clusters=[]
    for source in sources():
        rr=[r for r in rows if r['source']==source['id']]
        margins=[r['content_margin'] for r in rr if r.get('content_margin') is not None]
        clusters.append({'source':source['id'],'planned':30,'completed':sum(r['status']=='completed' for r in rr),
            'max_null_content_margin':max(margins) if margins else None})
    b.write_csv(root/'source_cluster_maxima.csv',clusters)
    costs=[]
    for c in configurations():
        for x in assignments():
            path=root/'optimization'/c['id']/x['source']/'optimization.json'
            if path.exists():costs.append({'config':c['id'],'source':x['source'],**a.read(path)})
    a.atomic_json(root/'writer_cost.json',costs)
    completed=sum(r['status']=='completed' for r in rows)
    summary={'stage':design()['stage'],'mode':identity['mode'],
        'status':'completed_calibration' if completed==720 and asset else 'incomplete_no_threshold',
        'planned_sources':24,'completed_sources':sum((root/'sources'/r['id']/'complete.json').exists() for r in sources()),
        'planned_updates':768,'completed_updates':sum(r['completed_updates'] for r in costs),
        'planned_output_images':240,'completed_output_images':sum(prior.image_path(root,c['id'],r['id'],arm).exists() for c in configurations() for r in sources() for arm in prior.frozen.ARMS),
        'planned_conditions':720,'completed_conditions':completed,
        'missing_or_failed':[r for r in rows if r['status']!='completed'],'comparison':groups,
        'frozen_threshold':asset['threshold'] if asset else None,'development_unchanged':integrity(development,identity),
        'development_gate':a.read(root/'development_gate.json') if (root/'development_gate.json').exists() else None,
        'quality_review':'pending separate review of all outputs',
        'threshold_status':'empirical maximum CAL null; no fixed-FPR guarantee',
        'scientific_status':'calibration_only_not_independent_validation','automatic_expansion':False,
        'twelve_new_test_sources_executed':0}
    a.atomic_json(root/'summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('missing_or_failed','comparison')},indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['inspect','prepare','write','read','freeze','recheck','report','gallery'])
    p.add_argument('--base',type=Path,required=True);p.add_argument('--development',type=Path,required=True);p.add_argument('--synthetic',action='store_true')
    args=p.parse_args();root,identity=initialize(args.base,args.development,args.synthetic)
    try:
        if args.stage=='inspect':inspect(root,args.development,identity,args.synthetic)
        elif args.stage=='report':pass
        else:
            if not (root/'inspection.json').exists():raise ValueError('Inspection must succeed first')
            if args.stage=='prepare':prepare(root,args.synthetic)
            elif args.stage=='write':write(root,args.synthetic)
            elif args.stage=='read':read(root,args.synthetic)
            elif args.stage=='freeze':freeze(root,identity)
            elif args.stage=='recheck':recheck_development(root,args.development,identity)
            elif args.stage=='gallery':gallery(root)
    finally:report(root,args.development,identity)
if __name__=='__main__':main()
