"""Frozen calibrated TEST. No threshold fitting, retries or truth-fed detection."""
import argparse,importlib.metadata,json,sys,time,traceback,platform
from pathlib import Path
import torch
import run_calibration as cal
from common import a,b,m,f,core,loop
from matched_assets import Assets,MASTER,annotate_selected_identity
from spatial_reader import ObjectiveScanner,audit
from readers import JointReferenceDetector
from acceptance import accept,statistic
import geometry as geo
HERE=Path(__file__).resolve().parent
prior=cal.prior

def design():return a.read(HERE/'confirmation_config.json')
def sources():
    d=design()
    return [{'id':f'test{i+1:02d}','split':'untouched_confirmation','seed':d['source_seed_start']+i,
        'prompt':f'A photograph of {scene}, natural lighting, realistic detail, no text.'} for i,scene in enumerate(d['scenes'])]
def assignments():
    return [{'source':r['id'],'site':design()['identity_cycle'][i%4][0],
        'channel':design()['identity_cycle'][i%4][1]} for i,r in enumerate(sources())]
def cases():
    return [(c,x,arm,p,key) for c in cal.configurations() for x in assignments()
        for arm in prior.frozen.ARMS for p in prior.frozen.design()['poses'] for key in ('main','wrong')]
def case_id(c):return '/'.join((c[0]['id'],c[1]['source'],c[2],c[3]['id'],c[4]))
def path_for(root,c):return root/'readout'/case_id(c)/'result.json'
def meta(c):
    config,x,arm,p,key=c
    return {'case_id':case_id(c),'config':config['id'],'variant':config['variant'],'source':x['source'],
        'arm':arm,'pose_id':p['id'],'detector_key':key,'primary':p['angle']==x['channel'],
        'is_null':key=='wrong' or arm in ('unmarked','marker_only','reference_only')}
def records(root):return [a.read(path_for(root,c)) if path_for(root,c).exists() else {**meta(c),'status':'missing'} for c in cases()]

def initialize(base,calibration,synthetic):
    if base.resolve().is_relative_to(calibration.resolve()) or calibration.resolve().is_relative_to(base.resolve()):
        raise ValueError('TEST and CAL must not overlap')
    identity={'stage':design()['stage'],'mode':'synthetic_engineering_only' if synthetic else 'sd35_real',
        'design':design(),'sources':sources(),'assignments':assignments(),'writer':prior.design(),
        'model':f.configuration(),'calibration_root':str(calibration),
        'calibration_inputs':{n:a.sha(calibration/n) if (calibration/n).exists() else None for n in ('run.json','frozen_acceptance.json','development_gate.json')},
        'code':{str(p.relative_to(HERE)):a.sha(p) for p in sorted(HERE.rglob('*')) if p.suffix in ('.py','.json') and 'venv' not in p.relative_to(HERE).parts},
        'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none','python':platform.python_version(),
        'versions':{n:importlib.metadata.version(n) for n in ('torch','diffusers','transformers','numpy','Pillow')}}
    root=base/'runs'/a.digest(identity)[:20];root.mkdir(parents=True,exist_ok=True)
    a.atomic_json(root/'run.json',identity);a.atomic_json(base/'latest_run.json',{'root':str(root)})
    torch.set_num_threads(2 if synthetic else 4);torch.manual_seed(f.configuration()['seed'])
    return root,identity

def integrity(calibration,identity):
    return all((a.sha(calibration/n) if (calibration/n).exists() else None)==v for n,v in identity['calibration_inputs'].items())

def inspect(root,calibration,identity,synthetic):
    if len(cases())!=720 or len(sources())!=12:raise ValueError('TEST roster mismatch')
    if design()['relative_l2_union']!=.048 or design()['updates_per_source_per_configuration']!=16:raise ValueError('Budget changed')
    excluded=a.read(HERE/'excluded_sources.json')+cal.sources()
    for field in ('seed','prompt'):
        if len({r[field] for r in sources()})!=12 or {r[field] for r in sources()}&{r.get(field) for r in excluded}:
            raise ValueError('TEST sources overlap previous sources')
    for name,sha in a.read(HERE/'confirmation_frozen_manifest.json').items():
        if a.sha(HERE/name)!=sha:raise ValueError('Frozen code/assets changed: '+name)
    if not synthetic:
        if a.sha(calibration/'frozen_acceptance.json')!=design()['calibration_asset_sha256'] or a.sha(calibration/'run.json')!=design()['calibration_run_sha256']:
            raise ValueError('Wrong calibration run or frozen asset')
        asset=cal.frozen_asset(calibration,a.read(calibration/'run.json'))
        if asset['threshold']!=design()['threshold'] or asset['mode']!='sd35_real':raise ValueError('Threshold/mode mismatch')
        if not a.read(calibration/'development_gate.json')['pass']:raise ValueError('Development compatibility gate failed')
        oldcode=a.read(calibration/'run.json')['code']
        for name,sha in oldcode.items():
            # The historical identity also hashed its entire installed venv.
            # Freeze method files, while recording runtime versions separately.
            if Path(name).parts[0]=='venv':continue
            if a.sha(HERE/name)!=sha:raise ValueError('Published pipeline differs from CAL: '+name)
    if not integrity(calibration,identity):raise ValueError('CAL inputs changed')
    a.atomic_json(root/'inspection.json',{'status':'completed','threshold':design()['threshold'],
        'calibration_records_verified':0 if synthetic else 720,'planned_sources':12,'planned_conditions':720,
        'quality_prerequisite':'see separate CAL AI visual audit; does not claim human perceptual-study approval',
        'fresh_real_model_replay_performed':False,
        'runtime_scope':'method files hash-matched; installed venv files are not portable assets',
        'calibration_versions':None if synthetic else a.read(calibration/'run.json')['versions'],
        'test_versions':identity['versions']})

def prepare(root,synthetic):
    original=cal.sources
    try:
        cal.sources=sources;cal.prepare(root,synthetic)
    finally:cal.sources=original

def write(root,synthetic):
    ready=[{'source':r['id'],'status':'ready' if (root/'sources'/r['id']/'complete.json').exists() else 'missing'} for r in sources()]
    a.atomic_json(root/'inputs.json',{'sources':ready})
    oc,oa=prior.configurations,prior.assignments
    try:
        prior.configurations=cal.configurations;prior.assignments=assignments
        prior.write(root,root,synthetic)
    finally:prior.configurations,prior.assignments=oc,oa

@torch.no_grad()
def read(root,synthetic):
    pending=[c for c in cases() if not path_for(root,c).exists()]
    if not pending:return
    rt=(m.ToyRuntime if synthetic else m.Runtime)(f.configuration(),transformer=False)
    try:
        for c in pending:
            config,x,arm,p,key=c;dest=path_for(root,c);value={**meta(c),'status':'started_unresolved'}
            a.atomic_json(dest,value);tick=time.perf_counter()
            try:
                path=prior.image_path(root,config['id'],x['source'],arm);embedding=a.read(path.with_name('embedding.json'))
                if a.sha(path)!=embedding['image_sha256']:raise ValueError('Image hash mismatch')
                with loop.Image.open(path) as im:rgb=core.from_image(im,rt.device)
                rgb=core.quantize_ste(geo.attack(rgb,p['angle'],p['crop']))
                master=MASTER if key=='main' else design()['wrong_key_namespace']+'/'+x['source']
                assets=Assets(rt.device,config['variant'],master)
                scan,lattices=ObjectiveScanner(rt,assets).scan(rgb)
                result=JointReferenceDetector(rt,assets,(scan['proposals'],scan['raw_candidate_count'])).detect(rgb)
                annotate_selected_identity(result)
                decision=accept(result,design()['threshold'])
                # Truth is used ONLY after the blind result and final decision exist.
                diagnostic_start=time.perf_counter();localization=audit(scan,lattices,x,p,assets)
                assessment=prior.frozen.assess(result,x,p,config['variant'])
                code_ok=bool(result.get('pose') and result['pose'].get('marker_index')==assets.identity_index(x['site'],x['channel']))
                assessment['code_identity_correct']=code_ok
                assessment['calibrated_joint_chain']=assessment['joint_chain_success'] and code_ok and decision
                value.update(status='completed',result=result,scan=scan,localization=localization,assessment=assessment,
                    calibrated_accept=decision,threshold=design()['threshold'],image_sha256=a.sha(path),
                    diagnostic_seconds=time.perf_counter()-diagnostic_start,
                    standalone_cost={k:scan['cost'][k]+result['cost'][k] for k in ('seconds','vae_encodes')})
                del rgb,lattices,assets
            except Exception as exc:
                value.update(status='failed',message=str(exc)[:1000]);traceback.print_exc();m.clear()
            value['attempt_seconds']=time.perf_counter()-tick;a.atomic_json(dest,value)
            print('TEST',case_id(c),value['status'],flush=True)
    finally:rt.close()

def gallery(root):
    import types,spatial_gallery as g
    g.a=a;g.b=b;g.loop=types.SimpleNamespace(ARMS=prior.frozen.ARMS,image_path=lambda r,s,arm:r/'images'/s/arm/'image.png')
    g.design=lambda:{'routes':cal.configurations(),'source_ids':[r['id'] for r in sources()]}
    g.review_gallery(root,root)

def report(root,calibration,identity):
    rows=[]
    for r in records(root):
        row={k:r[k] for k in ('case_id','config','source','arm','pose_id','detector_key','primary','is_null','status')}
        row.update(top1=None,top2=None,raw_rank_accept=None,calibrated_accept=None,content_margin=None,content_rank=None,
            joint_pass=None,angle_error=None,origin_error_px=None,marker_error_px=None,code_identity_correct=None,
            true_margin=None,false_location_margin=None,seconds=None,vae_encodes=None)
        if r['status']=='completed':
            rr,ev,loc=r['result'],r['assessment'],r['localization'];content=rr['content'] or {}
            row.update(top1=loc['top1'],top2=loc['top2'],raw_rank_accept=rr['content_accept'],calibrated_accept=r['calibrated_accept'],
                content_margin=content.get('margin'),content_rank=content.get('rank'),joint_pass=ev['calibrated_joint_chain'],
                true_margin=loc['true_candidate_margin'],false_location_margin=loc['highest_false_location_margin'],
                seconds=r['standalone_cost']['seconds'],vae_encodes=r['standalone_cost']['vae_encodes'])
            row.update({k:ev.get(k) for k in ('angle_error','origin_error_px','marker_error_px','code_identity_correct')})
        rows.append(row)
    b.write_csv(root/'readout.csv',rows);comparison=[];gates={}
    for config in cal.configurations():
        cr=[r for r in rows if r['config']==config['id']]
        for arm in prior.frozen.ARMS:
            for key in ('main','wrong'):
                for scope in ('all_poses','core'):
                    rr=[r for r in cr if r['arm']==arm and r['detector_key']==key and (scope=='all_poses' or r['primary'])]
                    comparison.append({'config':config['id'],'arm':arm,'key':key,'scope':scope,'planned':len(rr),
                        'completed':sum(r['status']=='completed' for r in rr),
                        **{k:sum(bool(r[k]) for r in rr) for k in ('top2','raw_rank_accept','calibrated_accept','joint_pass')}})
        counts={arm:sum(bool(r['top2']) for r in cr if r['primary'] and r['arm']==arm and r['detector_key']=='main') for arm in ('marker_only','combined')}
        core=[r for r in cr if r['primary'] and r['arm']=='combined' and r['detector_key']=='main']
        null=[r for r in cr if r['is_null']];n=sum(bool(r['calibrated_accept']) for r in null)
        done=sum(r['status']=='completed' for r in cr);joint=sum(bool(r['joint_pass']) for r in core)
        gates[config['id']]={'planned':360,'completed':done,'core_top2':counts,'required_per_core_arm':12,
            'core_calibrated_full_chain':joint,'null_completed':sum(r['status']=='completed' for r in null),
            'null_planned':288,'null_accepted':n,'numerical_gate':done==360 and all(v==12 for v in counts.values()) and joint==12 and n==0,
            'quality_gate':'pending separate visual review'}
    b.write_csv(root/'comparison.csv',comparison)
    clusters=[]
    for source in sources():
        rr=[r for r in rows if r['source']==source['id'] and r['is_null']]
        clusters.append({'source':source['id'],'planned_nulls':48,'completed_nulls':sum(r['status']=='completed' for r in rr),
            'any_null_accept':any(r['calibrated_accept'] for r in rr)})
    b.write_csv(root/'source_cluster_nulls.csv',clusters)
    costs=[]
    for config in cal.configurations():
        for source in sources():
            path=root/'optimization'/config['id']/source['id']/'optimization.json'
            if path.exists():costs.append({'config':config['id'],'source':source['id'],**a.read(path)})
    a.atomic_json(root/'writer_cost.json',costs)
    completed=sum(r['status']=='completed' for r in rows)
    summary={'stage':design()['stage'],'mode':identity['mode'],'status':'completed' if completed==720 else 'incomplete',
        'planned_sources':12,'completed_sources':sum((root/'sources'/r['id']/'complete.json').exists() for r in sources()),
        'planned_updates':384,'completed_updates':sum(r['completed_updates'] for r in costs),
        'planned_output_images':120,'completed_output_images':sum(prior.image_path(root,c['id'],r['id'],arm).exists() for c in cal.configurations() for r in sources() for arm in prior.frozen.ARMS),
        'planned_conditions':720,'completed_conditions':completed,'missing_or_failed':[r for r in rows if r['status']!='completed'],
        'frozen_threshold':design()['threshold'],'calibration_unchanged':integrity(calibration,identity),'route_gates':gates,
        'quality_review':'pending all-output visual review','automatic_expansion':False,
        'scientific_scope':'12 independent sources; frozen per-image optimizer; one marker, limited angles; no fixed-FPR or multi-channel claim'}
    a.atomic_json(root/'summary.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='missing_or_failed'},indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['inspect','prepare','write','read','report','gallery'])
    p.add_argument('--base',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--synthetic',action='store_true')
    args=p.parse_args();root,identity=initialize(args.base,args.calibration,args.synthetic)
    try:
        if args.stage=='inspect':inspect(root,args.calibration,identity,args.synthetic)
        elif args.stage=='report':pass
        else:
            if not (root/'inspection.json').exists() or not integrity(args.calibration,identity):raise ValueError('Inspection/integrity failed')
            if args.stage=='prepare':prepare(root,args.synthetic)
            elif args.stage=='write':write(root,args.synthetic)
            elif args.stage=='read':read(root,args.synthetic)
            elif args.stage=='gallery':gallery(root)
    finally:report(root,args.calibration,identity)
if __name__=='__main__':main()
