"""Three fixed strengths without pixel MSE; independent naturalness review, frozen readers."""
from __future__ import annotations
import argparse,copy,csv,html,importlib.util,json,os,secrets,shutil,sys,time,traceback,zipfile
from pathlib import Path
import torch
from PIL import Image,ImageDraw
HERE=Path(__file__).resolve().parent;FROZEN=HERE/'frozen_joint'
if not FROZEN.exists():FROZEN=HERE.parent/'angle_sync_joint_loop_v1'
spec=importlib.util.spec_from_file_location('strength_frozen_joint',FROZEN/'run_joint.py')
j=importlib.util.module_from_spec(spec);spec.loader.exec_module(j)
loop,m,a,b,core=j.loop,j.m,j.a,j.b,j.core
original_precheck_summary=loop.precheck_summary

def design():return a.read(HERE/'config.json')
def route_config(route):
    cfg=j.configuration();cfg['strength_study']=design()
    cfg['relative_l2']=cfg['loop']['relative_l2']=cfg['joint']['relative_l2']=route['relative_l2']
    cfg['joint']['quality_global_weight']=cfg['joint']['quality_local_weight']=route['pixel_mse_weight']
    return cfg

def readability_precheck(root,cfg):
    rec=original_precheck_summary(root,cfg)
    rec.pop('quality_screen_pass',None)
    rec['gate_pass']=rec['completed_cases']==80 and all(r['pass'] for r in rec['source_checks'])
    rec['gate_scope']='readability only: same four-source rank conditions; no image-similarity quality gate'
    rec['quality_review']='pending independent blinded human review'
    return rec
# One explicit evaluation-policy change; source gate, score, key, attack and C1 selection functions remain frozen.
loop.precheck_summary=readability_precheck

def validate_gradient(parameters,logs):
    if parameters.grad is None or not torch.isfinite(parameters.grad).all():raise ValueError('Invalid joint parameter gradient')
    terms=[v for item in logs.values() for v in (item.values() if isinstance(item,dict) else [item])]
    if parameters.grad.norm()==0 and any(v!=0 for v in terms):
        raise ValueError('Positive objective but zero parameter gradient')

def accumulate_no_mse(rt,cache,parameters,banks,cfg,clean):
    """Same chain-rule gradient as frozen joint writer; permit fully satisfied hinge objectives."""
    z=cache['z18'].to(rt.device).to(rt.dtype);host=core.crop(z,24);logs={};view_count=sum(map(len,j.VIEWS.values()))
    for arm,views in j.VIEWS.items():
        patches,_=j.joint_patches(parameters,host,cfg)
        rgb=core.quantize_ste(rt.decode(rt.tail(core.insert(z,patches[arm]),cache)))
        leaf=rgb.detach().requires_grad_(True)
        for angles in views:
            patch=core.crop(rt.encode(j.view_rgb(leaf,angles)),24)
            g,c=(bank(patch)[0] for bank in banks);loss,terms=j.view_loss(g,c,arm,angles,cfg);loss=loss/view_count
            if not torch.isfinite(loss):raise ValueError('Nonfinite joint objective')
            loss.backward();tag=arm+'/'+('_'.join(map(str,angles)) or 'clean')
            logs[tag]={name:float(value.detach()) for name,value in terms.items()}
            del loss,terms,patch,g,c
        quality=(cfg['joint']['quality_global_weight']*(leaf-clean).square().mean()+
            cfg['joint']['quality_local_weight']*core.crop(leaf-clean,192).square().mean())/len(j.VIEWS)
        quality.backward();logs[arm+'/quality']=float(quality.detach())
        if leaf.grad is None or not torch.isfinite(leaf.grad).all():raise ValueError('Invalid image gradient')
        rgb.backward(leaf.grad);del rgb,leaf,quality,patches
    validate_gradient(parameters,logs)
    return logs

frozen_accumulate_update=j.accumulate_update
j.accumulate_update=accumulate_no_mse

def initialize(base,source,previous,synthetic=False):
    cfg=j.configuration();d=design();versions={}
    for name in ('torch','numpy','Pillow','diffusers','transformers','accelerate'):
        try:versions[name]=j.importlib.metadata.version(name)
        except j.importlib.metadata.PackageNotFoundError:versions[name]='absent'
    identity={'mode':'synthetic_engineering_only' if synthetic else 'sd35_real','stage':d['stage'],'design':d,'base_config':cfg,
        'source':str(source),'previous':str(previous),'source_record':a.sha(source/'run.json') if (source/'run.json').exists() else None,
        'previous_record':a.sha(previous/'run.json') if (previous/'run.json').exists() else None,
        'versions':versions,'python':j.platform.python_version(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none',
        'code':{'worker':a.sha(__file__),'config':a.sha(HERE/'config.json'),
            **{str(p.relative_to(FROZEN)):a.sha(p) for p in FROZEN.rglob('*') if p.is_file() and p.suffix in ('.py','.json')}}}
    root=base/'runs'/a.digest(identity)[:20]
    for path in (source,previous):
        if root.resolve().is_relative_to(path.resolve()) or path.resolve().is_relative_to(root.resolve()):raise ValueError('Output overlaps input')
    root.mkdir(parents=True,exist_ok=True);a.atomic_json(root/'run.json',identity);a.atomic_json(base/'latest_run.json',{'root':str(root)})
    torch.set_num_threads(2 if synthetic else min(4,os.cpu_count() or 2));torch.manual_seed(cfg['seed'])
    return root,identity

def inspect_inputs(root,source,previous,synthetic=False):
    if (root/'inputs.json').exists():return
    cfg=j.configuration();old=a.read(previous/'run.json');src=a.read(source/'run.json')
    mode='synthetic_engineering_only' if synthetic else 'sd35_real'
    if old['mode']!=mode or old['stage']!=cfg['joint']['stage']:raise ValueError('Previous joint run mode/stage mismatch')
    if old['config']!=cfg:raise ValueError('Previous joint configuration mismatch')
    if src['mode']!=mode or src['stage']!=cfg['loop']['source_stage']:raise ValueError('Private cache source mismatch')
    for key in ('model_id','model_revision','image_size','patch_size','generation_steps','injection_step_zero_based','guidance_scale'):
        if src['config'][key]!=cfg[key]:raise ValueError('Source method mismatch: '+key)
    if old['content_keys']!=loop.content_keys(cfg) or old['geometry_keys']!=list(b.READER_KEYS):raise ValueError('Reader key mismatch')
    rows=[];manifest=[]
    def remember(p):manifest.append({'path':str(p),'sha':a.sha(p)})
    remember(source/'run.json');remember(previous/'run.json')
    for sid in design()['source_ids']:
        try:
            p=source/'sources'/sid/'cache.pt';cache=m.load_tensor(p)
            if cache['z18'].shape!=(1,16,64,64) or not torch.isfinite(cache['z18']).all():raise ValueError('Invalid source cache')
            remember(p)
            for arm in loop.ARMS:
                p=loop.image_path(previous/'joint',sid,arm);meta=p.parent/'embedding.json'
                with Image.open(p) as im:
                    if im.size!=(512,512):raise ValueError('Unexpected saved RGB dimensions')
                    im.verify()
                r=a.read(meta)
                if r['source']!=sid or r['arm']!=arm:raise ValueError('Saved arm mismatch')
                remember(p);remember(meta)
            rows.append({'source':sid,'status':'ready'})
        except Exception as error:rows.append({'source':sid,'status':'failed','message':str(error)[:800]})
    a.atomic_json(root/'inputs.json',{'sources':rows,'input_files':manifest})

def write_images(root,source,previous,synthetic=False):
    ready={r['source'] for r in a.read(root/'inputs.json')['sources'] if r['status']=='ready'}
    if not ready:raise ValueError('No valid input; model not loaded')
    oldroot=root/'old_joint_012'
    for sid in ready:
        for arm in loop.ARMS:
            dest=loop.image_path(oldroot,sid,arm)
            if not loop.written(oldroot,sid,arm):
                src=loop.image_path(previous/'joint',sid,arm);dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(src,dest);shutil.copyfile(src.parent/'embedding.json',dest.parent/'embedding.json')
    pending=[r for r in design()['routes'] if not r['reuse'] and not all(loop.written(root/r['id'],sid,arm) for sid in design()['source_ids'] for arm in loop.ARMS)]
    if not pending:return
    rt=(m.ToyRuntime if synthetic else m.Runtime)(j.configuration(),transformer=True)
    banks=j.training_banks(j.configuration(),rt.device)
    try:
        for route in pending:
            cfg=route_config(route);destroot=root/route['id']
            for sid in design()['source_ids']:
                if sid not in ready or all(loop.written(destroot,sid,arm) for arm in loop.ARMS):continue
                try:
                    cache=m.load_tensor(source/'sources'/sid/'cache.pt')
                    # Fixed initialization for each source AND strength, never warm-start a stronger route.
                    parameters=j.optimize(rt,cache,cfg,destroot/'optimization'/sid/'joint',banks)
                    z=cache['z18'].to(rt.device).to(rt.dtype)
                    with torch.no_grad():
                        patches,allocation=j.joint_patches(parameters,core.crop(z,24),cfg)
                        clean=core.to_image(rt.decode(rt.tail(z,cache)))
                    a.atomic_json(destroot/'images'/sid/'allocation.json',{**allocation,'local_cap':route['relative_l2'],
                        'global_relative_l2':{k:float((core.insert(z,v).float()-z.float()).norm()/z.float().norm()) for k,v in patches.items()},
                        'total_optimizer_updates':16,'pixel_mse_weights':[0,0]})
                    for arm in loop.ARMS:
                        if loop.written(destroot,sid,arm):continue
                        with torch.no_grad():image=clean if arm=='unmarked' else core.to_image(rt.decode(rt.tail(core.insert(z,patches[arm]),cache)))
                        p=loop.image_path(destroot,sid,arm);m.write_image(p,image)
                        a.atomic_json(p.parent/'embedding.json',{'source':sid,'arm':arm,'quality':None if arm=='unmarked' else m.image_quality(clean,image),
                            'relative_l2_actual':0. if arm=='unmarked' else allocation['actual_relative_l2'][arm],
                            'relative_l2_cap':route['relative_l2'],'new_joint_updates':16,'pixel_mse_weight':0})
                except Exception as error:
                    a.atomic_json(destroot/'optimization'/sid/'failure.json',{'type':type(error).__name__,'message':str(error)[:1000]});traceback.print_exc();m.clear()
    finally:rt.close()

def review_gallery(root,source):
    """All 80 planned outputs, opaque randomized IDs; mapping kept outside reviewer ZIP."""
    review=root/'blinded_review';review.mkdir(parents=True,exist_ok=True)
    mapping_path=root/'private_review_mapping.json'
    if mapping_path.exists():mapping=a.read(mapping_path)
    else:
        mapping=[{'route':r['id'],'source':sid,'arm':arm} for r in design()['routes'] for sid in design()['source_ids'] for arm in loop.ARMS]
        secrets.SystemRandom().shuffle(mapping)
        mapping=[{'review_id':f'Image_{i+1:03d}',**row} for i,row in enumerate(mapping)]
        a.atomic_json(mapping_path,mapping)
    prompts={s['id']:s.get('prompt','Prompt unavailable in source record') for s in a.read(source/'run.json').get('sources',[])}
    cards=[];items=[];ratings=[]
    for row in mapping:
        rid=row['review_id'];p=loop.image_path(root/row['route'],row['source'],row['arm']);exists=p.exists()
        prompt=prompts.get(row['source'],'Prompt unavailable in source record')
        if exists:
            with Image.open(p) as im:
                rgb=im.convert('RGB');patch=rgb.crop((160,160,352,352))
                rgb.save(review/(rid+'_full.png'));patch.save(review/(rid+'_local.png'))
                panel=Image.new('RGB',(916,552),'white');panel.paste(rgb,(0,40));panel.paste(patch.resize((384,384),Image.Resampling.NEAREST),(532,40))
                draw=ImageDraw.Draw(panel);draw.text((8,10),rid+'   Full image | center crop (2x nearest)',fill='black');panel.save(review/(rid+'_panel.png'))
            cards.append(f'<article><h2>{rid}</h2><p>{html.escape(prompt)}</p><a href="{rid}_full.png"><img src="{rid}_full.png" width="512" loading="lazy"></a> <a href="{rid}_local.png"><img src="{rid}_local.png" width="384" style="image-rendering:pixelated" loading="lazy"></a></article>')
        else:cards.append(f'<article><h2>{rid}</h2><p>Missing output; retain this item.</p></article>')
        items.append({'review_id':rid,'prompt':prompt,'available':exists})
        ratings.append({'review_id':rid,'natural':'','prompt_match':'','ghosting':'','grid_or_fixed_texture':'','color_blocks':'','seams':'','subject_damage':'','notes':''})
    a.atomic_json(review/'items.json',items)
    if not (review/'ratings.csv').exists():b.write_csv(review/'ratings.csv',ratings)
    intro='<h1>Image quality review</h1><p>Judge naturalness and prompt fidelity. Detail changes are allowed. Inspect every full image and center crop. Record natural/prompt_match as yes/no/uncertain; artifacts as none/minor/major/uncertain. Do not inspect the configuration mapping before rating. Missing outputs remain missing.</p>'
    (review/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Blinded image review</title><style>body{font-family:sans-serif;max-width:1050px;margin:auto}article{border-top:1px solid #999;padding:16px 0}img{max-width:100%;vertical-align:top}</style>'+intro+''.join(cards),encoding='utf-8')
    with zipfile.ZipFile(root/'blinded_review.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for p in review.iterdir():archive.write(p,p.name)
    a.atomic_json(root/'review_status.json',{'planned':80,'available':sum(r['available'] for r in items),
        'quality_review':'pending_human_review','configuration_mapping_excluded_from_zip':True,'automatic_configuration_selection':False})

def report(root,identity):
    routes=[];completed=0;gaps=[]
    for route in design()['routes']:
        dest=root/route['id'];dest.mkdir(parents=True,exist_ok=True);cfg=route_config(route);count=0
        if not route['reuse']:
            for sid in design()['source_ids']:
                p=dest/'optimization'/sid/'joint'/'checkpoint.pt';done=m.load_tensor(p)['completed'] if p.exists() else []
                count+=len(done);gaps.extend({'route':route['id'],'source':sid,'update':i} for i in range(16) if i not in done)
        completed+=count
        r=loop.report(dest,cfg,{'mode':identity['mode'],'stage':identity['stage']+'/'+route['id']})
        r.pop('quality_screen_pass',None)
        # Preserve the numeric loop diagnostic but never promote it to accepted natural quality.
        r['blind']['readability_loop_supported']=r['blind'].pop('limited_loop_supported')
        r.update(route=route['id'],strength=route['relative_l2'],pixel_mse_weight=route['pixel_mse_weight'],new_optimization_updates=count,
            quality_gate='none_numeric; human review pending',accepted_configuration=None)
        a.atomic_json(dest/'summary.json',r);routes.append(r)
    b.write_csv(root/'comparison.csv',[{'route':r['route'],'strength':r['strength'],**v} for r in routes for v in r['comparison']])
    out={'root':str(root),'mode':identity['mode'],'stage':identity['stage'],'planned_sources':4,'planned_new_updates':192,
        'completed_new_updates':completed,'update_gaps':gaps,'routes':routes,'new_generation_trajectories':0,
        'source_integrity':a.read(root/'source_integrity.json') if (root/'source_integrity.json').exists() else {'status':'pending_final_report'},
        'quality_review':a.read(root/'review_status.json') if (root/'review_status.json').exists() else {'quality_review':'not_prepared'},
        'selected_strength':None,'scientific_status':'development_only_quality_review_pending','automatic_expansion':False}
    a.atomic_json(root/'summary.json',out);return out

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('inspect','write','precheck','blind','report'));p.add_argument('--source',type=Path,required=True)
    p.add_argument('--previous',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--synthetic',action='store_true');args=p.parse_args()
    root,identity=initialize(args.base,args.source,args.previous,args.synthetic);started=time.time();error=None
    a.atomic_json(root/'execution'/(args.stage+'_started.json'),{'stage':args.stage,'started':started,'pid':os.getpid()})
    try:
        if args.stage=='inspect':inspect_inputs(root,args.source,args.previous,args.synthetic)
        elif args.stage=='write':write_images(root,args.source,args.previous,args.synthetic)
        elif args.stage=='precheck':
            for route in design()['routes']:loop.run_precheck(root/route['id'],route_config(route),args.synthetic)
        elif args.stage=='blind':
            for route in design()['routes']:loop.run_blind(root/route['id'],route_config(route),args.synthetic)
        elif args.stage=='report':j.verify_inputs(root);review_gallery(root,args.source)
    except Exception as exc:error={'type':type(exc).__name__,'message':str(exc)[:1000]};traceback.print_exc()
    finally:
        with (root/'execution'/'attempts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'stage':args.stage,'seconds':time.time()-started,'error':error,
            'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0})+'\n')
        report(root,identity)
    if error:raise SystemExit(1)
if __name__=='__main__':main()
