"""Fixed-initialization, 16-update joint local writer; frozen C0/C1 readers and gates."""
from __future__ import annotations
import argparse,importlib.util,importlib.metadata,json,os,platform,shutil,sys,time,traceback
from pathlib import Path
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
BASELINE=HERE/'baseline'
if not BASELINE.exists():BASELINE=HERE.parent/'angle_sync_loop_v1'
spec=importlib.util.spec_from_file_location('frozen_coordinate_loop',BASELINE/'run_loop.py')
loop=importlib.util.module_from_spec(spec);spec.loader.exec_module(loop)
m,a,b,core=loop.m,loop.a,loop.b,loop.core
ROUTES=('previous_mixture','joint')
# Each optimizer update includes all branches; no per-component optimizer steps.
VIEWS={'sync_only':[(10,)],'reference_only':[(),(10,-10)],'content_only':[(),(10,-10)],
    'combined':[(),(10,-10),(10,),(-10,),(10,10)]}

def configuration():
    cfg=loop.configuration();cfg['joint']=a.read(HERE/'config.json')
    assert cfg['joint']['updates_per_source']==16 and cfg['joint']['relative_l2']==cfg['relative_l2']==.012
    assert cfg['joint']['source_ids']==cfg['loop']['source_ids'] and cfg['joint']['routes']==list(ROUTES)
    return cfg

def initialize(base,source,previous,synthetic=False):
    cfg=configuration()
    versions={}
    for name in ('torch','numpy','Pillow','diffusers','transformers','accelerate'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]='absent'
    identity={'mode':'synthetic_engineering_only' if synthetic else 'sd35_real','versions':versions,'python':platform.python_version(),
        'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none',
        'source_path':str(source),'source_run_record':a.sha(source/'run.json') if (source/'run.json').exists() else None,
        'geometry_keys':list(b.READER_KEYS),'content_keys':loop.content_keys(cfg),
        'baseline_code':{str(p.relative_to(BASELINE)):a.sha(p) for p in BASELINE.rglob('*') if p.is_file() and p.suffix in ('.py','.json')},
        'stage':cfg['joint']['stage'],'config':cfg,'previous_mixture_path':str(previous),
        'previous_run_record':a.sha(previous/'run.json') if (previous/'run.json').exists() else None,
        'joint_code':{'worker':a.sha(__file__),'config':a.sha(HERE/'config.json')},
        'optimization_views':{k:[list(x) for x in v] for k,v in VIEWS.items()}}
    root=base/'runs'/a.digest(identity)[:20]
    for path in (source,previous):
        if root.resolve().is_relative_to(path.resolve()) or path.resolve().is_relative_to(root.resolve()):raise ValueError('Output overlaps input')
    root.mkdir(parents=True,exist_ok=True);a.atomic_json(root/'run.json',identity);a.atomic_json(base/'latest_run.json',{'root':str(root)})
    torch.set_num_threads(2 if synthetic else min(4,os.cpu_count() or 2));torch.manual_seed(cfg['seed'])
    return root,cfg,identity

def inspect_inputs(root,source,previous,cfg,synthetic=False):
    if (root/'inputs.json').exists():return
    old=a.read(previous/'run.json');expected='synthetic_engineering_only' if synthetic else 'sd35_real'
    if old['mode']!=expected or old['stage']!=cfg['loop']['stage']:raise ValueError('Previous mixture mode/stage mismatch')
    if old['content_keys']!=loop.content_keys(cfg) or old['geometry_keys']!=list(b.READER_KEYS):raise ValueError('Reader key identity mismatch')
    if old['config']['loop']!=cfg['loop']:raise ValueError('Previous mixture configuration mismatch')
    rec=a.read(source/'run.json')
    if rec['mode']!=expected or rec['stage']!=cfg['loop']['source_stage']:raise ValueError('Writer source mismatch')
    for key in ('model_id','model_revision','image_size','patch_size','generation_steps','injection_step_zero_based','guidance_scale','relative_l2'):
        if rec['config'][key]!=cfg[key] or old['config'][key]!=cfg[key]:raise ValueError('Source method mismatch: '+key)
    manifest=[];rows=[]
    def remember(path):manifest.append({'path':str(path),'sha':a.sha(path)})
    remember(source/'run.json');remember(previous/'run.json')
    for sid in cfg['loop']['source_ids']:
        try:
            path=source/'sources'/sid/'cache.pt';cache=m.load_tensor(path)
            if cache['z18'].shape!=(1,16,64,64) or not torch.isfinite(cache['z18']).all():raise ValueError('Invalid private source cache')
            remember(path)
            for arm in loop.ARMS:
                image=loop.image_path(previous,sid,arm);meta=image.parent/'embedding.json'
                with loop.Image.open(image) as im:
                    if im.size!=(512,512):raise ValueError('Unexpected previous RGB dimensions')
                    im.verify()
                row=a.read(meta)
                if row['source']!=sid or row['arm']!=arm or row['relative_l2_actual']>.012*(1+1e-6):raise ValueError('Previous arm metadata mismatch')
                remember(image);remember(meta)
            rows.append({'source':sid,'status':'ready'})
        except Exception as error:rows.append({'source':sid,'status':'failed','message':str(error)[:800]})
    a.atomic_json(root/'inputs.json',{'sources':rows,'input_files':manifest,'old_W_checkpoint_used_for_initialization':False})

def verify_inputs(root):
    if not (root/'inputs.json').exists():return
    changed=[]
    for row in a.read(root/'inputs.json')['input_files']:
        p=Path(row['path'])
        if not p.exists() or a.sha(p)!=row['sha']:changed.append(str(p))
    a.atomic_json(root/'source_integrity.json',{'unchanged':not changed,'changed_files':changed})

def carrier(key,device):
    assets=a.asset_view(a.ToyVAE(),a.ToyProcessor())
    return m.reconstruct_hf_carrier(key,(1,16,24,24),assets,dtype=torch.float32,device=device)

def fixed_initialization(cfg,device):
    # Independent of image, original optimized W parameters, evaluator ranks and old results.
    return torch.cat([carrier(b.KEYS[10],device),carrier(b.KEYS[0],device),carrier(loop.content_keys(cfg)[0],device)])*cfg['joint']['initial_parameter_scale']

def training_keys(cfg):
    prefix=cfg['joint']['training_key_namespace'];n=cfg['joint']['training_wrong_keys_per_bank']
    g=[f'{prefix}-geometry-{i:02d}' for i in range(n)];c=[f'{prefix}-content-{i:02d}' for i in range(n)]
    evaluation=set(b.READER_KEYS)|set(loop.content_keys(cfg))
    assert not evaluation&set(g+c) and len(set(g+c))==2*n
    return list(b.READER_KEYS[:3])+g,[loop.content_keys(cfg)[0]]+c

def training_banks(cfg,device):
    return tuple(core.Correlation(torch.cat([carrier(k,device) for k in keys])) for keys in training_keys(cfg))

def joint_patches(parameters,host,cfg):
    return loop.mixtures(host,[core.rotate(parameters[0:1],-10),parameters[1:2],parameters[2:3]],cfg['relative_l2'])

def view_rgb(rgb,angles):
    for angle in angles:rgb=core.quantize_ste(core.rotate(rgb,angle,128/255))
    return rgb

def rank_loss(scores,index,margin):
    other=torch.cat([scores[:index],scores[index+1:]])
    return F.relu(margin+other.max()-scores[index])

def view_loss(g,c,arm,angles,cfg):
    margin=cfg['joint']['margin'];terms={}
    if arm=='sync_only' or (arm=='combined' and angles==(10,)):
        # Top2 among the three actual candidate identities; no hidden requirement to beat every key.
        terms['sync_top2']=F.relu(margin+torch.minimum(g[0],g[1])-g[2])
    if arm=='reference_only' or (arm=='combined' and angles in ((),(10,-10))):terms['reference_rank']=rank_loss(g,1,margin)
    if arm=='content_only' or (arm=='combined' and angles in ((),(10,-10))):terms['content_rank']=rank_loss(c,0,margin)
    if arm=='combined' and angles in ((10,),(-10,),(10,10)):
        terms['wrong_pose_reference']=cfg['joint']['reference_wrong_pose_weight']*F.relu(margin+g[1]-torch.maximum(g[0],g[2]))
    if arm in ('sync_only','reference_only'):
        # Discourage an unassigned content carrier in negative controls; not a detection threshold.
        terms['negative_content']=cfg['joint']['negative_content_weight']*F.relu(c[0])
    return sum(terms.values()),terms

def accumulate_update(rt,cache,parameters,banks,cfg,clean):
    """Exact chain-rule accumulation: free each VAE view graph before writer backprop."""
    z=cache['z18'].to(rt.device).to(rt.dtype);host=core.crop(z,24);logs={};view_count=sum(map(len,VIEWS.values()))
    for arm,views in VIEWS.items():
        patches,_=joint_patches(parameters,host,cfg)
        rgb=core.quantize_ste(rt.decode(rt.tail(core.insert(z,patches[arm]),cache)))
        leaf=rgb.detach().requires_grad_(True)
        for angles in views:
            patch=core.crop(rt.encode(view_rgb(leaf,angles)),24)
            g,c=(bank(patch)[0] for bank in banks);loss,terms=view_loss(g,c,arm,angles,cfg)
            loss=loss/view_count
            if not torch.isfinite(loss):raise ValueError('Nonfinite joint objective')
            loss.backward()
            tag=arm+'/'+('_'.join(map(str,angles)) or 'clean')
            logs[tag]={name:float(value.detach()) for name,value in terms.items()}
            del loss,terms,patch,g,c
        quality=(cfg['joint']['quality_global_weight']*(leaf-clean).square().mean()+
            cfg['joint']['quality_local_weight']*core.crop(leaf-clean,192).square().mean())/len(VIEWS)
        quality.backward();logs[arm+'/quality']=float(quality.detach())
        if leaf.grad is None or not torch.isfinite(leaf.grad).all():raise ValueError('Invalid image gradient')
        rgb.backward(leaf.grad)
        del rgb,leaf,quality,patches
    if parameters.grad is None or not torch.isfinite(parameters.grad).all() or parameters.grad.norm()==0:raise ValueError('Invalid joint parameter gradient')
    return logs

def optimize(rt,cache,cfg,dest,banks):
    dest.mkdir(parents=True,exist_ok=True);checkpoint=dest/'checkpoint.pt';ledger=dest/'attempts.json'
    parameter=torch.nn.Parameter(fixed_initialization(cfg,rt.device));optimizer=torch.optim.Adam([parameter],lr=cfg['joint']['learning_rate'])
    completed=[];losses=[]
    if checkpoint.exists():
        state=m.load_tensor(checkpoint);parameter.data.copy_(state['parameters'].to(rt.device));optimizer.load_state_dict(state['optimizer']);completed=state['completed'];losses=state['losses']
    reserved=a.read(ledger)['reserved'] if ledger.exists() else 0
    if completed!=list(range(len(completed))) or reserved!=len(completed):raise ValueError('Interrupted update reserved but not committed; retained as failure, no replacement update')
    z=cache['z18'].to(rt.device).to(rt.dtype)
    with torch.no_grad():clean=rt.decode(rt.tail(z,cache)).detach()
    started=time.perf_counter()
    try:
        while len(completed)<16:
            step=m.reserve(ledger,16)
            if step is None:break
            optimizer.zero_grad(set_to_none=True)
            logs=accumulate_update(rt,cache,parameter,banks,cfg,clean)
            optimizer.step()
            if not torch.isfinite(parameter).all():raise ValueError('Nonfinite post-update parameter')
            completed.append(step);losses.append(logs)
            m.save_tensor(checkpoint,{'parameters':parameter.detach().cpu(),'optimizer':optimizer.state_dict(),'completed':completed,'losses':losses})
            print('Joint',dest.parent.name,'optimizer update',step+1,'/16',flush=True)
    finally:
        a.atomic_json(dest/'optimization.json',{'planned_updates':16,'completed_updates':len(completed),
            'reserved_updates':a.read(ledger)['reserved'] if ledger.exists() else 0,'missing_update_indices':sorted(set(range(16))-set(completed)),
            'initialization':'fixed public carriers, no prior optimized checkpoint','optimization_seconds_this_call':time.perf_counter()-started,
            'per_update_writer_branches':4,'per_update_VAE_read_views':10,'selection':'final checkpoint only'})
    if completed!=list(range(16)):raise ValueError('Joint writer has update gaps')
    return parameter.detach()

def write_images(root,source,previous,cfg,synthetic=False):
    ready={r['source'] for r in a.read(root/'inputs.json')['sources'] if r['status']=='ready'}
    for sid in ready:
        for arm in loop.ARMS:
            dest=loop.image_path(root/'previous_mixture',sid,arm)
            if not loop.written(root/'previous_mixture',sid,arm):
                src=loop.image_path(previous,sid,arm);dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(src,dest);shutil.copyfile(src.parent/'embedding.json',dest.parent/'embedding.json')
    if all(loop.written(root/'joint',sid,arm) for sid in cfg['loop']['source_ids'] for arm in loop.ARMS):return
    if not ready:raise ValueError('No ready source; no model loaded')
    rt=(m.ToyRuntime if synthetic else m.Runtime)(cfg,transformer=True);banks=training_banks(cfg,rt.device)
    try:
        for sid in cfg['loop']['source_ids']:
            if sid not in ready or all(loop.written(root/'joint',sid,arm) for arm in loop.ARMS):continue
            try:
                cache=m.load_tensor(source/'sources'/sid/'cache.pt')
                parameters=optimize(rt,cache,cfg,root/'optimization'/sid/'joint',banks)
                z=cache['z18'].to(rt.device).to(rt.dtype)
                with torch.no_grad():
                    patches,allocation=joint_patches(parameters,core.crop(z,24),cfg)
                    clean=core.to_image(rt.decode(rt.tail(z,cache)))
                a.atomic_json(root/'joint'/'images'/sid/'allocation.json',{**allocation,'total_optimizer_updates':16,'fixed_initialization':True})
                for arm in loop.ARMS:
                    if loop.written(root/'joint',sid,arm):continue
                    with torch.no_grad():image=clean if arm=='unmarked' else core.to_image(rt.decode(rt.tail(core.insert(z,patches[arm]),cache)))
                    dest=loop.image_path(root/'joint',sid,arm);m.write_image(dest,image)
                    a.atomic_json(dest.parent/'embedding.json',{'source':sid,'arm':arm,'quality':None if arm=='unmarked' else m.image_quality(clean,image),
                        'relative_l2_actual':0. if arm=='unmarked' else allocation['actual_relative_l2'][arm],
                        'joint_updates_total':16,'initialization':'fixed_public_carriers'})
                with loop.Image.open(loop.image_path(previous,sid,'unmarked')) as im:
                    a.atomic_json(root/'joint'/'images'/sid/'unmarked_replay.json',m.image_quality(im.convert('RGB'),clean))
            except Exception as error:
                a.atomic_json(root/'optimization'/sid/'failure.json',{'type':type(error).__name__,'message':str(error)[:1000]});traceback.print_exc();m.clear()
    finally:rt.close()

def report(root,cfg,identity):
    totals=[];completed=0;gaps=[]
    for sid in cfg['loop']['source_ids']:
        p=root/'optimization'/sid/'joint'/'checkpoint.pt'
        done=m.load_tensor(p)['completed'] if p.exists() else []
        completed+=len(done);gaps.extend({'source':sid,'update':i} for i in range(16) if i not in done)
    for route in ROUTES:
        dest=root/route;dest.mkdir(parents=True,exist_ok=True)
        rec=loop.report(dest,cfg,{**identity,'stage':cfg['joint']['stage']+'/'+route})
        rec.update(route=route,new_optimization_updates=completed if route=='joint' else 0,
            copied_previous_images=20 if route=='previous_mixture' else 0)
        a.atomic_json(dest/'summary.json',rec);totals.append(rec)
    flat=[{'route':rec['route'],**row} for rec in totals for row in rec['comparison']]
    b.write_csv(root/'comparison.csv',flat)
    result={'root':str(root),'mode':identity['mode'],'stage':identity['stage'],'planned_sources':4,'planned_joint_updates':64,
        'completed_joint_updates':completed,'update_gaps':gaps,'new_generation_trajectories':0,
        'routes':totals,'source_integrity':a.read(root/'source_integrity.json') if (root/'source_integrity.json').exists() else {'status':'pending_final_report'},
        'threshold_status':'unchanged rank-only diagnostic, not calibrated FPR','scientific_status':'development_only_not_established','automatic_expansion':False}
    a.atomic_json(root/'summary.json',result);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('inspect','write','precheck','blind','report'));p.add_argument('--source',type=Path,required=True)
    p.add_argument('--previous',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--synthetic',action='store_true');args=p.parse_args()
    root,cfg,identity=initialize(args.base,args.source,args.previous,args.synthetic);started=time.time();error=None
    a.atomic_json(root/'execution'/(args.stage+'_started.json'),{'stage':args.stage,'started':started,'pid':os.getpid()})
    try:
        if args.stage=='inspect':inspect_inputs(root,args.source,args.previous,cfg,args.synthetic)
        elif args.stage=='write':write_images(root,args.source,args.previous,cfg,args.synthetic)
        elif args.stage=='precheck':
            for route in ROUTES:loop.run_precheck(root/route,cfg,args.synthetic)
        elif args.stage=='blind':
            for route in ROUTES:loop.run_blind(root/route,cfg,args.synthetic)
        elif args.stage=='report':verify_inputs(root)
    except Exception as exc:error={'type':type(exc).__name__,'message':str(exc)[:1000]};traceback.print_exc()
    finally:
        with (root/'execution'/'attempts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'stage':args.stage,'seconds':time.time()-started,'error':error,
            'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0})+'\n')
        report(root,cfg,identity)
    if error:raise SystemExit(1)
if __name__=='__main__':main()
