"""Four-source 2x2 development only. Twelve-source confirmation is a separate decision."""
import argparse, importlib.metadata, importlib.util, json, platform, time, traceback, types
from pathlib import Path
import spatial_bootstrap
import torch
from common import a,b,m,f,core,loop
import geometry as geo
import run_coordinate as frozen
from source_runtime import SourceDtypeRuntime
from matched_assets import Assets,MASTER,WRONG_MASTER,annotate_selected_identity
from response_diagnostics import audit_scopes,build_pairs
from readers import JointReferenceDetector
from spatial_writer import optimize
from spatial_reader import ObjectiveScanner,audit
HERE=Path(__file__).resolve().parent

def design():return a.read(HERE/'spatial_config.json')
def configurations():return design()['configs']
def assignments():return frozen.assignments()
def image_path(root,config,sid,arm):return root/config/'images'/sid/arm/'image.png'
def cases():return [(config,x,arm,p,key) for config in configurations() for x in assignments() for arm in frozen.ARMS for p in frozen.design()['poses'] for key in ('main','wrong')]
def path_for(root,stage,case):
    config,x,arm,p,key=case
    return root/stage/config['id']/x['source']/arm/p['id']/key/'result.json'
def meta(case):
    config,x,arm,p,key=case
    return {'config':config['id'],'variant':config['variant'],'objective':config['objective'],'source':x['source'],
            'arm':arm,'pose_id':p['id'],'detector_key':key,'primary':p['angle']==x['channel']}
def record(root,stage,case):
    p=path_for(root,stage,case)
    return a.read(p) if p.exists() else {**meta(case),'status':'missing'}

def initialize(base,source,synthetic):
    if base.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(base.resolve()):raise ValueError('Output overlaps source')
    paths=[source/'run.json']+[source/'sources'/x['source']/n for x in assignments() for n in ('cache.pt','complete.json')]
    identity={'stage':design()['stage'],'mode':'synthetic_engineering_only' if synthetic else 'sd35_real',
        'design':design(),'geometry':frozen.design(),'model_config':f.configuration(),'source':str(source),
        'input_manifest':{str(p.relative_to(source)):a.sha(p) if p.exists() else None for p in paths},
        'code':{n:a.sha(HERE/n) for n in ('spatial_bootstrap.py','spatial_writer.py','spatial_reader.py','run_spatial.py','spatial_gallery.py','matched_assets.py','response_diagnostics.py')},
        'frozen':a.read(HERE/'spatial_frozen_identity.json'),
        'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none','python':platform.python_version(),
        'versions':{n:importlib.metadata.version(n) for n in ('torch','diffusers','transformers','numpy','Pillow')}}
    root=base/'runs'/a.digest(identity)[:20];root.mkdir(parents=True,exist_ok=True)
    a.atomic_json(root/'run.json',identity);a.atomic_json(base/'latest_run.json',{'root':str(root)})
    torch.set_num_threads(2 if synthetic else 4);torch.manual_seed(f.configuration()['seed'])
    return root,identity

def integrity(source,identity):
    changed=[]
    for name,digest in identity['input_manifest'].items():
        p=source/name;now=a.sha(p) if p.exists() else None
        if now!=digest:changed.append(name)
    return {'unchanged':not changed,'changed_paths':changed}

def inspect(root,source,synthetic):
    cfg=design()
    if cfg['relative_l2_union']!=.048 or cfg['updates_per_source_per_configuration']!=16 or cfg['identity_margin']!=.015:
        raise ValueError('Frozen writer budget/step/local-margin mismatch')
    frozen.inspect_inputs(root,source,synthetic)
    if not synthetic and any(not (source/'sources'/x['source']/'complete.json').exists() for x in assignments()):
        raise ValueError('Missing original trajectory completion record')

def write(root,source,synthetic):
    ready={x['source'] for x in a.read(root/'inputs.json')['sources'] if x['status']=='ready'}
    pending=[(c,x) for c in configurations() for x in assignments() if x['source'] in ready
        and not (root/'optimization'/c['id']/x['source']/'failure.json').exists()
        and not all(image_path(root,c['id'],x['source'],arm).exists() and image_path(root,c['id'],x['source'],arm).with_name('embedding.json').exists() for arm in frozen.ARMS)]
    if not pending:return
    dtype=m.load_tensor(source/'sources'/pending[0][1]['source']/'cache.pt')['z18'].dtype
    rt=m.ToyRuntime(f.configuration(),transformer=True) if synthetic else SourceDtypeRuntime(f.configuration(),dtype)
    try:
        for config,x in pending:
            dest=root/'optimization'/config['id']/x['source']
            try:
                cache=m.load_tensor(source/'sources'/x['source']/'cache.pt')
                if cache['z18'].dtype!=dtype:raise ValueError('Mixed source dtype')
                assets=Assets(rt.device,config['variant'],training=True)
                params=optimize(rt,cache,assets,x,config['objective'],design(),dest)
                z=cache['z18'].to(rt.device).to(rt.dtype)
                with torch.no_grad():
                    fields,allocation=frozen.make_fields(params,z,assets,x)
                    clean=core.to_image(rt.decode(rt.tail(z,cache)))
                a.atomic_json(root/config['id']/'images'/x['source']/'allocation.json',allocation)
                for arm in frozen.ARMS:
                    p=image_path(root,config['id'],x['source'],arm)
                    if p.exists() and p.with_name('embedding.json').exists():continue
                    with torch.no_grad():im=clean if arm=='unmarked' else core.to_image(rt.decode(rt.tail(fields[arm],cache)))
                    m.write_image(p,im)
                    a.atomic_json(p.with_name('embedding.json'),{'source':x['source'],**config,'arm':arm,'image_sha256':a.sha(p),
                        'relative_l2_union':0 if arm=='unmarked' else allocation['relative_l2'][arm],
                        'quality':None if arm=='unmarked' else m.image_quality(clean,im),
                        'writer_dtype':str(rt.dtype),'total_updates':16,'quality_gate':'human naturalness; no PSNR threshold'})
                a.atomic_json(dest/'render_cost.json',{'tail_calls':5,'decode_calls':5,'scope':'one clean plus four marked views, outside optimization'})
            except Exception as exc:
                a.atomic_json(dest/'failure.json',{'type':type(exc).__name__,'message':str(exc)[:1000]});traceback.print_exc();m.clear()
    finally:rt.close()

def observed(root,case,device):
    c,x,arm,p,key=case;path=image_path(root,c['id'],x['source'],arm)
    embedding=a.read(path.with_name('embedding.json'))
    if a.sha(path)!=embedding['image_sha256']:raise ValueError('Written image changed')
    with loop.Image.open(path) as im:rgb=core.from_image(im,device)
    return core.quantize_ste(geo.attack(rgb,p['angle'],p['crop']))

@torch.no_grad()
def acquire(root,synthetic):
    pending=[c for c in cases() if not path_for(root,'acquisition',c).exists()]
    if not pending:return
    rt=(m.ToyRuntime if synthetic else m.Runtime)(f.configuration(),transformer=False)
    banks={(v,k):Assets(rt.device,v,MASTER if k=='main' else WRONG_MASTER) for v in ('ABC','AB_reference') for k in ('main','wrong')}
    try:
        for c in pending:
            config,x,arm,p,key=c;value=meta(c);dest=path_for(root,'acquisition',c);tick=time.perf_counter()
            a.atomic_json(dest,{**value,'status':'started_unresolved','started_unix':time.time()})
            try:
                rgb=observed(root,c,rt.device);assets=banks[(config['variant'],key)]
                scan,lattices=ObjectiveScanner(rt,assets).scan(rgb)
                evaluation=audit(scan,lattices,x,p,assets)
                response_tick=time.perf_counter()
                responses=audit_scopes(scan,lattices,x,p,assets,evaluation)
                value.update(status='completed',scan=scan,audit=evaluation,response_scopes=responses,
                    diagnostic_seconds=time.perf_counter()-response_tick,image_sha256=a.sha(image_path(root,config['id'],x['source'],arm)))
                del lattices,rgb
            except Exception as exc:
                value.update(status='failed',message=str(exc)[:1000]);traceback.print_exc();m.clear()
            value['attempt_seconds']=time.perf_counter()-tick;a.atomic_json(dest,value)
            print('Acquire',config['id'],x['source'],arm,p['id'],key,value['status'],flush=True)
    finally:rt.close()

def gates(root):
    result={}
    for config in configurations():
        rr=[record(root,'acquisition',c) for c in cases() if c[0]['id']==config['id']]
        counts={arm:sum(r.get('status')=='completed' and r['audit']['top2'] for r in rr
                    if r['arm']==arm and r['detector_key']=='main' and r['primary']) for arm in ('marker_only','combined')}
        completed=sum(r['status']=='completed' for r in rr)
        result[config['id']]={'pass':len(rr)==120 and completed==120 and all(v==4 for v in counts.values()),
            'completed':completed,'planned':120,'primary_top2':counts,'required_per_arm':4}
    return result

@torch.no_grad()
def refine(root,synthetic):
    gate=gates(root)
    pending=[c for c in cases() if gate[c[0]['id']]['pass'] and not path_for(root,'readout',c).exists()]
    if not pending:
        print('No pending eligible backend; failed localization gates remain stopped.',flush=True);return
    rt=(m.ToyRuntime if synthetic else m.Runtime)(f.configuration(),transformer=False)
    banks={(v,k):Assets(rt.device,v,MASTER if k=='main' else WRONG_MASTER) for v in ('ABC','AB_reference') for k in ('main','wrong')}
    try:
        for c in pending:
            config,x,arm,p,key=c;value=meta(c);dest=path_for(root,'readout',c);tick=time.perf_counter()
            a.atomic_json(dest,{**value,'status':'started_unresolved','started_unix':time.time()})
            try:
                ar=record(root,'acquisition',c);rgb=observed(root,c,rt.device)
                if a.sha(image_path(root,config['id'],x['source'],arm))!=ar['image_sha256']:raise ValueError('Image changed since acquisition')
                scan=ar['scan'];detector=JointReferenceDetector(rt,banks[(config['variant'],key)],(scan['proposals'],scan['raw_candidate_count']))
                detected=detector.detect(rgb)
                annotate_selected_identity(detected)
                detected['standalone_cost']={k:detected['cost'][k]+scan['cost'][k] for k in ('seconds','vae_encodes')}
                value.update(status='completed',result=detected,assessment=frozen.assess(detected,x,p,config['variant']),
                    acquisition_sha256=a.sha(path_for(root,'acquisition',c)))
                value['assessment']['code_identity_correct']=bool(detected.get('pose') and detected['pose'].get('marker_index')==banks[(config['variant'],key)].identity_index(x['site'],x['channel']))
                value['assessment']['joint_chain_success']=value['assessment']['joint_chain_success'] and value['assessment']['code_identity_correct']
            except Exception as exc:
                value.update(status='failed',message=str(exc)[:1000]);traceback.print_exc();m.clear()
            value['attempt_seconds']=time.perf_counter()-tick;a.atomic_json(dest,value)
            print('Refine',config['id'],x['source'],arm,p['id'],key,value['status'],flush=True)
    finally:rt.close()

def report(root,source,identity):
    gate=gates(root);rows=[];groups=[];writer=[];quality=[];response_rows=[]
    for c in cases():
        ar,rr=record(root,'acquisition',c),record(root,'readout',c)
        row={**meta(c),'acquisition_status':ar['status'],'refinement_status':rr['status']}
        for scope in ('deployment_full','common_original_view','common_aligned_view'):
            response_rows.append({**meta(c),'response_scope':scope,'acquisition_status':ar['status'],**ar.get('response_scopes',{}).get(scope,{})})
        if ar['status']=='completed':
            row.update({k:ar['audit'][k] for k in ('top1','top2','first_correct_raw_rank','first_correct_nms_rank',
                'true_candidate_margin','true_candidate_score','highest_false_location_margin','highest_false_pose_margin')})
            row.update(acquisition_seconds=ar['scan']['cost']['seconds'],acquisition_encodes=ar['scan']['cost']['vae_encodes'],
                diagnostic_seconds=ar.get('diagnostic_seconds'))
        if rr['status']=='completed':
            if rr['acquisition_sha256']!=a.sha(path_for(root,'acquisition',c)):raise ValueError('Saved acquisition changed')
            r,ev=rr['result'],rr['assessment'];content=r['content'] or {}
            row.update(content_accept=r['content_accept'],joint_pass=ev['joint_chain_success'],
                content_rank=content.get('rank'),content_margin=content.get('margin'),
                total_seconds=r['standalone_cost']['seconds'],total_encodes=r['standalone_cost']['vae_encodes'])
            row.update({k:ev.get(k) for k in ('site_correct','channel_correct','code_identity_correct','angle_error','marker_error_px','origin_error_px')})
        elif not gate[c[0]['id']]['pass'] and rr['status']=='missing':row['refinement_status']='not_executed_localization_gate'
        rows.append(row)
    for config in configurations():
        cid=config['id']
        for x in assignments():
            cost=root/'optimization'/cid/x['source']/'optimization.json'
            if cost.exists():writer.append({'config':cid,'source':x['source'],**a.read(cost)})
            for arm in frozen.ARMS:
                p=image_path(root,cid,x['source'],arm);ep=p.with_name('embedding.json')
                if p.exists() and ep.exists():
                    e=a.read(ep)
                    quality.append({'config':cid,'source':x['source'],'arm':arm,'hash_matches':a.sha(p)==e['image_sha256'],
                        'relative_l2_union':e['relative_l2_union'],'quality':e['quality']})
        for arm in frozen.ARMS:
            for key in ('main','wrong'):
                for scope in ('all_poses','primary'):
                    r=[x for x in rows if x['config']==cid and x['arm']==arm and x['detector_key']==key and (scope=='all_poses' or x['primary'])]
                    nr=sum(x['refinement_status']=='completed' for x in r)
                    groups.append({'config':cid,'arm':arm,'detector_key':key,'scope':scope,'planned':len(r),
                        'acquired':sum(x['acquisition_status']=='completed' for x in r),'refined':nr,
                        'top1':sum(x.get('top1',False) for x in r),'top2':sum(x.get('top2',False) for x in r),
                        'content_accept':sum(x.get('content_accept',False) for x in r) if nr else None,
                        'joint_pass':sum(x.get('joint_pass',False) for x in r) if nr else None})
    paired=[]
    for variant in ('AB_reference','ABC'):
        for x in assignments():
            for arm in frozen.ARMS:
                for p in frozen.design()['poses']:
                    for key in ('main','wrong'):
                        match={r['objective']:r for r in rows if r['variant']==variant and r['source']==x['source'] and r['arm']==arm and r['pose_id']==p['id'] and r['detector_key']==key}
                        out={'variant':variant,'source':x['source'],'arm':arm,'pose_id':p['id'],'detector_key':key}
                        for obj in ('local','spatial'):
                            out.update({obj+'_'+k:v for k,v in match[obj].items() if k not in out and k not in ('config','variant','objective','source','arm','pose_id','detector_key')})
                        paired.append(out)
    completed_acq=sum(r['acquisition_status']=='completed' for r in rows)
    completed_ref=sum(r['refinement_status']=='completed' for r in rows)
    planned_ref=120*sum(g['pass'] for g in gate.values())
    updates=sum(x['completed_updates'] for x in writer);source_state=integrity(source,identity)
    closure={}
    for config in configurations():
        cid=config['id'];rr=[r for r in rows if r['config']==cid]
        if not gate[cid]['pass'] or sum(r['refinement_status']=='completed' for r in rr)!=120:closure[cid]=None;continue
        core_rows=[r for r in rr if r['arm']=='combined' and r['detector_key']=='main' and r['primary']]
        controls=[r for r in rr if r['detector_key']=='wrong' or r['arm'] in ('marker_only','reference_only','unmarked')]
        closure[cid]=len(core_rows)==4 and all(r.get('joint_pass',False) for r in core_rows) and not any(r.get('content_accept',False) for r in controls)
    finished=updates==256 and len(quality)==80 and all(x['hash_matches'] for x in quality) and completed_acq==480 and completed_ref==planned_ref and source_state['unchanged']
    summary={'stage':design()['stage'],'mode':identity['mode'],'status':'completed' if finished else 'incomplete',
        'planned_optimizer_updates':256,'completed_optimizer_updates':updates,'planned_output_images':80,'completed_output_images':len(quality),
        'independent_source_images':4,'primary_images':32,'unmarked_output_files':16,'independent_unmarked_hosts':4,
        'planned_acquisition_conditions':480,'completed_acquisition_conditions':completed_acq,
        'maximum_refinement_conditions':480,'eligible_refinement_conditions':planned_ref,'completed_refinement_conditions':completed_ref,
        'localization_gates':gate,'closure_gates':closure,'source_integrity':source_state,'comparison':groups,
        'quality_review':'pending_human_review','quality_gate':'naturalness and prompt fidelity, no PSNR hard gate',
        'threshold_status':'uncalibrated strict ranks; null candidate counts are not FPR',
        'scientific_status':'development_only','new_source_confirmation_started':False,'automatic_expansion':False,
        'codebook_scope':design()['codebook'],'diagnostics_scope':design()['diagnostics'],
        'generation_scope':'reuse original injection caches; render new watermarked outputs; no new upstream trajectories',
        'missing_or_failed':[r for r in rows if r['acquisition_status']!='completed' or (gate[r['config']]['pass'] and r['refinement_status']!='completed')]}
    a.atomic_json(root/'summary.json',summary);a.atomic_json(root/'localization_gates.json',gate);a.atomic_json(root/'writer_cost.json',writer)
    for name,data in (('response_metrics.csv',response_rows),('response_pairs.csv',build_pairs(response_rows)),('readout.csv',rows),('paired_readout.csv',paired),('comparison.csv',groups),('quality.csv',quality)):
        fields=list(dict.fromkeys(k for r in data for k in r));b.write_csv(root/name,[{k:r.get(k) for k in fields} for r in data])
    return summary

def gallery(root,source):
    spec=importlib.util.spec_from_file_location('spatial_review',HERE/'spatial_gallery.py');g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
    g.a,g.b=a,b;g.loop=types.SimpleNamespace(ARMS=frozen.ARMS,image_path=lambda p,sid,arm:p/'images'/sid/arm/'image.png')
    g.design=lambda:{'routes':configurations(),'source_ids':[x['source'] for x in assignments()]};g.review_gallery(root,source)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('inspect','write','acquire','refine','report'))
    parser.add_argument('--base',type=Path,required=True);parser.add_argument('--source',type=Path,default=Path(design()['source_run']));parser.add_argument('--synthetic',action='store_true')
    args=parser.parse_args();root,identity=initialize(args.base,args.source,args.synthetic);tick=time.perf_counter();error=None
    try:
        if not integrity(args.source,identity)['unchanged']:raise ValueError('Source changed')
        if args.stage=='inspect':inspect(root,args.source,args.synthetic)
        elif args.stage=='write':write(root,args.source,args.synthetic)
        elif args.stage=='acquire':acquire(root,args.synthetic)
        elif args.stage=='refine':refine(root,args.synthetic)
        elif args.stage=='report':gallery(root,args.source)
    except Exception as exc:error={'type':type(exc).__name__,'message':str(exc)[:1000]};traceback.print_exc()
    finally:
        with (root/'execution.jsonl').open('a') as log:log.write(json.dumps({'stage':args.stage,'seconds':time.perf_counter()-tick,'error':error})+'\n')
        s=report(root,args.source,identity)
        print(json.dumps({k:v for k,v in s.items() if k not in ('comparison','missing_or_failed')},indent=2))
    if error:raise SystemExit(1)

if __name__=='__main__':main()
