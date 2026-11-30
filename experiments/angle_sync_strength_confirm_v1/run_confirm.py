"""Frozen no-MSE .048 joint writer; twelve new sources, no angle refinement."""
from __future__ import annotations
import argparse,importlib.util,importlib.metadata,json,os,platform,sys,time,traceback
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
FROZEN=HERE/'frozen_strength'
if not FROZEN.exists():FROZEN=HERE.parent/'angle_sync_strength_v1'
spec=importlib.util.spec_from_file_location('confirm_frozen_strength',FROZEN/'run_strength.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
j,loop,m,a,b,core=s.j,s.loop,s.m,s.a,s.b,s.core
spec=importlib.util.spec_from_file_location('confirm_accounting',HERE/'evaluation.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
for name in ('a','b','m','ARMS','image_path','written','case_path','source_gate','quality_pass','Readers','blind_read','Image'):
    setattr(e,name,getattr(loop,name))
loop.precheck_summary=e.precheck_summary
loop.run_blind=e.run_blind
e.loop=loop
e.design=lambda:{'routes':[{'id':'no_mse_048'}],'source_ids':configuration()[0]['loop']['source_ids']}
for name in ('load_tensor','save_tensor','clear','schedule','prepare_conditions'):
    setattr(e,name,getattr(sys.modules[m.Runtime.__module__],name))

def design():return a.read(HERE/'config.json')

def configuration():
    d=design();cfg=s.route_config({'relative_l2':d['relative_l2'],'pixel_mse_weight':d['pixel_mse_weight']})
    cfg.pop('strength_study');cfg['confirmation']=d
    rows=[{'id':f'confirm{i+1:02d}','split':'new_source_confirmation','seed':d['source_seed_start']+i,
        'prompt':f'A photograph of {scene}, natural lighting, realistic detail, no text.'} for i,scene in enumerate(d['scenes'])]
    assert len(rows)==12 and d['relative_l2']==.048 and d['pixel_mse_weight']==0 and d['updates_per_source']==16
    for field in ('seed','prompt'):
        assert len({r[field] for r in rows})==12
        old=a.read(HERE/'prior_sources.json')
        assert not {r[field] for r in rows}&{r[field] for r in old}
    cfg['loop']['source_ids']=cfg['joint']['source_ids']=[r['id'] for r in rows]
    assert cfg['loop']['attack_angles']==[0,10,9,11]
    assert cfg['joint']['updates_per_source']==16 and len(j.VIEWS['combined'])==5
    return cfg,rows

def initialize(base,synthetic=False):
    cfg,rows=configuration();versions={}
    for name in ('torch','numpy','Pillow','diffusers','transformers','accelerate'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]='absent'
    identity={'mode':'synthetic_engineering_only' if synthetic else 'sd35_real','stage':design()['stage'],
        'config':cfg,'sources':rows,'geometry_keys':list(b.READER_KEYS),'content_keys':loop.content_keys(cfg),
        'optimization_views':{k:[list(v) for v in views] for k,views in j.VIEWS.items()},
        'versions':versions,'python':platform.python_version(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none',
        'code':{name:a.sha(HERE/name) for name in ('run_confirm.py','evaluation.py','config.json','prior_sources.json')},
        'frozen_payload_sha256':a.read(HERE/'frozen_manifest.json')['payload_sha256']}
    root=base/'runs'/a.digest(identity)[:20];root.mkdir(parents=True,exist_ok=True)
    a.atomic_json(root/'run.json',identity);a.atomic_json(base/'latest_run.json',{'root':str(root)})
    torch.set_num_threads(2 if synthetic else min(4,os.cpu_count() or 2));torch.manual_seed(cfg['seed'])
    return root,cfg,identity

def prepare(root,cfg,rows,synthetic=False):
    # Each source is attempted once, with a durable reservation. Never replace failed sources.
    pending=[]
    for row in rows:
        dest=root/'sources'/row['id'];cache=dest/'cache.pt';attempt=dest/'generation_attempt.json'
        if cache.exists() and (synthetic or (dest/'complete.json').exists()):continue
        if attempt.exists():
            a.atomic_json(dest/'failure.json',{'type':'InterruptedOrFailedGeneration','message':'Prior generation reservation without completion; retained, no hidden retry'})
            continue
        pending.append(row)
    if not pending:return
    # Reserve immediately before each trajectory; unstarted sources can resume.
    e.prepare_sources(cfg,pending,root,a.atomic_json,synthetic)

def write_images(root,cfg,rows,synthetic=False):
    if all(loop.written(root,r['id'],arm) for r in rows for arm in loop.ARMS):return
    ready=[r for r in rows if (root/'sources'/r['id']/'cache.pt').exists() and (synthetic or (root/'sources'/r['id']/'complete.json').exists())]
    if not ready:raise ValueError('No complete generation caches; no writer loaded')
    rt=(m.ToyRuntime if synthetic else m.Runtime)(cfg,transformer=True)
    banks=j.training_banks(cfg,rt.device)
    try:
        for row in ready:
            sid=row['id']
            if all(loop.written(root,sid,arm) for arm in loop.ARMS):continue
            try:
                cache=m.load_tensor(root/'sources'/sid/'cache.pt')
                parameters=j.optimize(rt,cache,cfg,root/'optimization'/sid/'joint',banks)
                z=cache['z18'].to(rt.device).to(rt.dtype)
                with torch.no_grad():
                    patches,allocation=j.joint_patches(parameters,core.crop(z,24),cfg)
                    tail=rt.tail(z,cache);clean=core.to_image(rt.decode(tail))
                a.atomic_json(root/'images'/sid/'allocation.json',{**allocation,'local_cap':.048,
                    'global_relative_l2':{k:float((core.insert(z,v).float()-z.float()).norm()/z.float().norm()) for k,v in patches.items()},
                    'total_optimizer_updates':16,'pixel_mse_weights':[0,0],
                    'tail_cache_max_abs_error':float((tail-cache['z0'].to(rt.device).float()).abs().max())})
                for arm in loop.ARMS:
                    if loop.written(root,sid,arm):continue
                    with torch.no_grad():image=clean if arm=='unmarked' else core.to_image(rt.decode(rt.tail(core.insert(z,patches[arm]),cache)))
                    p=loop.image_path(root,sid,arm);m.write_image(p,image)
                    a.atomic_json(p.parent/'embedding.json',{'source':sid,'arm':arm,
                        'quality':None if arm=='unmarked' else m.image_quality(clean,image),
                        'relative_l2_actual':0. if arm=='unmarked' else allocation['actual_relative_l2'][arm],
                        'relative_l2_cap':.048,'new_joint_updates':16,'pixel_mse_weight':0})
            except Exception as error:
                a.atomic_json(root/'optimization'/sid/'failure.json',{'type':type(error).__name__,'message':str(error)[:1000]})
                traceback.print_exc();m.clear()
    finally:rt.close()

def review_gallery(root,cfg):
    # Same blinded presentation; this study has one route at the root rather than subdirectories.
    e.review_gallery(root,root)

def report(root,cfg,identity):
    out=e.report(root,cfg,identity);completed=0;gaps=[];generation_failures=[]
    for row in identity['sources']:
        sid=row['id'];p=root/'optimization'/sid/'joint/checkpoint.pt'
        done=m.load_tensor(p)['completed'] if p.exists() else []
        completed+=len(done);gaps.extend({'source':sid,'update':i} for i in range(16) if i not in done)
        f=root/'sources'/sid/'failure.json'
        if f.exists():generation_failures.append({'source':sid,**a.read(f)})
    caches=sum((root/'sources'/r['id']/'cache.pt').exists() and (identity['mode']=='synthetic_engineering_only' or (root/'sources'/r['id']/'complete.json').exists()) for r in identity['sources'])
    out.update(root=str(root),planned_new_generation_trajectories=12,completed_source_caches=caches,
        generation_failures=generation_failures,planned_new_updates=192,completed_new_updates=completed,update_gaps=gaps,
        new_generation_trajectories=caches,new_optimization_updates=completed,fine_angle_refinement_enabled=False,
        strength=.048,pixel_mse_weight=0,quality_review=a.read(root/'review_status.json') if (root/'review_status.json').exists() else {'status':'not_prepared'},
        status='completed' if caches==12 and completed==192 and not gaps and out['precheck']['completed_cases']==240 and out['blind']['status'] in ('completed','skipped_by_precheck') else 'incomplete',
        source_integrity={'status':'not_applicable_new_sources_only','prior_run_inputs_consumed':False,'old_results_overwritten':False},
        scientific_status='independent_source_diagnostic_not_calibrated; human_quality_review_pending')
    out.pop('quality_screen_pass',None)
    out['blind']['readability_loop_supported']=out['blind'].pop('limited_loop_supported')
    a.atomic_json(root/'summary.json',out);return out

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','write','precheck','blind','report'))
    p.add_argument('--base',type=Path,required=True);p.add_argument('--synthetic',action='store_true');args=p.parse_args()
    root,cfg,identity=initialize(args.base,args.synthetic);started=time.time();error=None
    a.atomic_json(root/'execution'/(args.stage+'_started.json'),{'stage':args.stage,'started':started,'pid':os.getpid()})
    try:
        if args.stage=='prepare':prepare(root,cfg,identity['sources'],args.synthetic)
        elif args.stage=='write':write_images(root,cfg,identity['sources'],args.synthetic)
        elif args.stage=='precheck':loop.run_precheck(root,cfg,args.synthetic)
        elif args.stage=='blind':loop.run_blind(root,cfg,args.synthetic)
        elif args.stage=='report':review_gallery(root,cfg)
    except Exception as exc:error={'type':type(exc).__name__,'message':str(exc)[:1000]};traceback.print_exc()
    finally:
        with (root/'execution/attempts.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps({'stage':args.stage,'seconds':time.time()-started,'error':error,
                'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0})+'\n')
        report(root,cfg,identity)
    if error:raise SystemExit(1)
if __name__=='__main__':main()
