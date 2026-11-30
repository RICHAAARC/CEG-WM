"""Four bounded routes; source B is read-only. No route failure suppresses another route."""
from __future__ import annotations
import argparse,csv,gc,importlib.metadata,json,os,platform,sys,time,traceback
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
for path in (HERE,HERE.parent/'angle_sync_stage_a_v1',HERE.parent/'angle_sync_stage_b_v1',HERE.parent/'angle_sync_universal_v1',HERE.parents[1]/'src'):
    if path.is_dir():sys.path.insert(0,str(path))
import stage_a as a
import stage_b as b
try:import scene_roster as roster
except ImportError:import roster
import core
from runtime import Runtime,ToyRuntime,prepare_sources,load_tensor,save_tensor,clear,schedule
from cegwm.method.hf import reconstruct_hf_carrier,FrozenHFPublicAssets

def config():return a.read(HERE/'config.json')

def sources(synthetic=False):
    rows=[]
    for split,scenes,seed in [('train',roster.TRAIN_SCENES,2026120100),('dev',roster.DEV_SCENES,2026120200),('test',roster.TEST_SCENES,2026120300)]:
        if synthetic:scenes=scenes[:2 if split=='train' else 1]
        for i,scene in enumerate(scenes):rows.append({'id':f'{split}{i+1:02d}','split':split,'seed':seed+i,'prompt':f'A photograph of {scene}, natural lighting, realistic detail, no text.'})
    path=HERE/'stage_b_config.json'
    if not path.exists():path=HERE.parent/'angle_sync_stage_b_v1/config.json'
    rows.extend({**r,'split':'pilot_dev'} for r in a.read(path)['sources'])
    return rows

def tensor_sha(path):return a.sha(path)

def initialize(base,source,synthetic=False):
    cfg=config()
    if synthetic:
        cfg['W']['updates']=2;cfg['L']['updates_per_arm']=4
    versions={n:importlib.metadata.version(n) for n in ('torch','numpy','Pillow')}
    for n in ('diffusers','transformers','accelerate'):
        try:versions[n]=importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:versions[n]='absent'
    identity={'config':cfg,'mode':'synthetic_engineering_only' if synthetic else 'sd35_real',
        'source_path':str(source),'source_run_sha':a.sha(source/'run.json') if (source/'run.json').exists() else None,
        'code':{name:a.sha(HERE/name) for name in ('run.py','core.py','runtime.py','config.json')},
        'helper_code':{'stage_a':a.sha(a.__file__),'stage_b':a.sha(b.__file__),'roster':a.sha(roster.__file__)},
        'versions':versions,'python':platform.python_version(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none',
        'sources':sources(synthetic),'seed':cfg['seed']}
    root=Path(base)/'runs'/a.digest(identity)[:20]
    if root.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(root.resolve()):raise ValueError('Input/output directories must be separate')
    root.mkdir(parents=True,exist_ok=True);a.atomic_json(root/'run.json',identity)
    a.atomic_json(Path(base)/'latest_run.json',{'root':str(root)})
    torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']%2**32)
    torch.set_num_threads(2 if synthetic else min(4,os.cpu_count() or 2))
    return root,cfg,identity

def carrier_bank(cfg,device='cpu',kind='HF',training=False):
    keys=list(b.READER_KEYS[:3])+([f'four-route-W-TRAIN-WRONG-{i:02d}' for i in range(8)] if training else list(a.WRONG_KEYS))
    if kind=='C':
        carriers=torch.cat([core.analytic_carrier(k,0,waves=cfg['C']['waves'],band=cfg['C']['frequency_cycles_per_latent_pixel']) for k in keys]).to(device)
        return core.Correlation(carriers,cfg['C']['reader_radial_band'])
    assets=a.asset_view(a.ToyVAE(),a.ToyProcessor()) # Carrier construction only; no toy encoding in real runs.
    carriers=torch.cat([reconstruct_hf_carrier(k,(1,16,24,24),assets,dtype=torch.float32,device=device) for k in keys])
    return core.Correlation(carriers)

def read_rgb(rt,image,bank):
    with torch.no_grad():return bank(core.crop(rt.encode(core.from_image(image,rt.device)),24))[0].cpu().tolist()

def image_quality(clean,marked):return a.quality(clean,marked,{'image_size':512,'patch_size':192})

def finite_scores(scores):
    if not all(np.isfinite(v) for v in scores):raise ValueError('Nonfinite readout')
    return scores

def write_image(path,image):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp.png');image.save(temp);temp.replace(path)

def evaluate_unit(root,route,sid,arm,image_path,reader,cfg,clean_path=None):
    dest=root/route/sid/arm['id'];dest.mkdir(parents=True,exist_ok=True)
    output=dest/'evaluation.json'
    if output.exists():return
    with Image.open(image_path) as im:image=im.convert('RGB')
    rows=[]
    for angle in cfg['angles']:
        cache=dest/f'read_{angle:+03d}.json'
        if cache.exists():rows.append(a.read(cache));continue
        try:
            attacked=b.attack(image,angle)
            started=time.perf_counter();scores=finite_scores(reader(attacked))
            value={'angle':angle,'scores':scores,'status':'completed','read_seconds':time.perf_counter()-started}
            a.atomic_json(cache,value);rows.append(value)
        except Exception as error:
            value={'angle':angle,'status':'failed','type':type(error).__name__,'message':str(error)[:400]}
            a.atomic_json(cache,value);rows.append(value);clear()
    quality=None
    if clean_path and arm['channel'] is not None:
        with Image.open(clean_path) as clean:quality=image_quality(clean.convert('RGB'),image)
    a.atomic_json(output,{'source_id':sid,'arm':arm,'rows':rows,'quality':quality,'source_image_sha':a.sha(image_path),
        'status':'completed' if all(r['status']=='completed' for r in rows) else 'incomplete'})

def source_cache(root,sid):
    path=root/'sources'/sid/'cache.pt'
    if not path.exists():raise FileNotFoundError(f'Missing writer cache: {sid}')
    return load_tensor(path)

def valid_source_b(source,cfg,synthetic=False):
    record=a.read(source/'run.json')
    if not synthetic and (a.digest(record)[:20]!=cfg['source_run_id'] or record['stage']!='B_separate_angle_channels'):
        raise ValueError('Source is not the declared stage B run')
    if not synthetic and record['config']['generation_steps']!=20:raise ValueError('Wrong sampling protocol')
    return record

def all_evaluated(root,routes,rows):
    return all((root/route/row['id']/arm['id']/'evaluation.json').exists() for route in routes for row in rows for arm in b.arms())

def run_r(root,source,cfg,identity,synthetic=False):
    source_record=valid_source_b(source,cfg,synthetic)
    if all_evaluated(root,('R_original','R'),[r for r in identity['sources'] if r['split']=='pilot_dev']):return
    public=load_tensor(root/'public'/'empty.pt')
    rt=(ToyRuntime if synthetic else Runtime)(cfg,transformer=True)
    bank=carrier_bank(cfg,rt.device)
    if synthetic:sigma=.003
    else:
        sch=schedule(a.read(source/'scheduler.json'));sigma=float(sch.sigmas[19])
    a.atomic_json(root/'R'/'protocol.json',{'write_sigma':sigma,'reader_condition':'public_empty_CFG1','nfe_per_image':4,'no_private_source_state':True})
    errors=[]
    try:
        for s in [r for r in identity['sources'] if r['split']=='pilot_dev']:
            for arm in b.arms():
                for route in ('R_original','R'):
                    dest=root/route/s['id']/arm['id'];dest.mkdir(parents=True,exist_ok=True)
                    if (dest/'evaluation.json').exists():continue
                    rows=[]
                    for angle in cfg['angles']:
                        unit=source/s['id']/arm['id']/b.angle_name(angle)
                        output=dest/f'read_{angle:+03d}.json'
                        if output.exists():
                            previous=a.read(output)
                            if previous['status']=='completed' and previous['input_sha']!=a.sha(unit/'attacked.png'):raise ValueError('Saved B input changed')
                            rows.append(previous);continue
                        try:
                            if not a.verified(unit,'complete.json'):raise FileNotFoundError('Missing saved B condition')
                            with Image.open(unit/'attacked.png') as im:image=im.convert('RGB')
                            started=time.perf_counter()
                            with torch.no_grad():
                                observation_path=root/'R_original'/s['id']/arm['id']/f'observed_{angle:+03d}.pt'
                                if observation_path.exists():z=load_tensor(observation_path).to(rt.device)
                                else:
                                    z=rt.encode(core.from_image(image,rt.device));save_tensor(observation_path,z.detach().cpu())
                                if route=='R':z=rt.reverse(z,public,sigma)
                                scores=finite_scores(bank(core.crop(z,24))[0].cpu().tolist())
                            row={'angle':angle,'scores':scores,'status':'completed','input_sha':a.sha(unit/'attacked.png'),'read_seconds':time.perf_counter()-started}
                            if route=='R_original':
                                old=a.read(unit/'readback.json')['scores']
                                # Toy stage B has 3 channels; only real-model replay has equal semantics.
                                if not synthetic:errors.append(max(abs(x-y) for x,y in zip(scores,old)))
                                if not synthetic:row['historical_baseline_max_abs_error']=errors[-1]
                            a.atomic_json(output,row);rows.append(row)
                        except Exception as error:
                            row={'angle':angle,'status':'failed','type':type(error).__name__,'message':str(error)[:400]}
                            a.atomic_json(output,row);rows.append(row);clear()
                    a.atomic_json(dest/'evaluation.json',{'source_id':s['id'],'arm':arm,'rows':rows,'quality':None,'status':'completed' if all(r['status']=='completed' for r in rows) else 'incomplete'})
                print('R read',s['id'],arm['id'],flush=True)
        errors=[a.read(p)['historical_baseline_max_abs_error'] for p in (root/'R_original').glob('*/*/read_*.json') if 'historical_baseline_max_abs_error' in a.read(p)]
        a.atomic_json(root/'R'/'historical_replay.json',{'max_error':max(errors) if errors else None,'atol':1e-5,
            'note':'Primary comparison is R versus same-runtime R_original. Historical replay may drift.'})
    finally:rt.close()

def reserve(path,limit):
    value=a.read(path) if path.exists() else {'reserved':0}
    if value['reserved']>=limit:return None
    step=value['reserved'];a.atomic_json(path,{'reserved':step+1,'limit':limit})
    return step

def optimize_w(rt,cache,channel,cfg,dest,train_bank):
    call_started=time.perf_counter()
    dest.mkdir(parents=True,exist_ok=True);state_path=dest/'checkpoint.pt';ledger=dest/'attempts.json'
    idx=core.CHANNELS.index(channel);z=cache['z18'].to(rt.device).to(rt.dtype);host=core.crop(z,24)
    initial=train_bank.carriers[idx:idx+1]*96
    parameter=torch.nn.Parameter(initial.clone());optimizer=torch.optim.Adam([parameter],lr=cfg['W']['learning_rate'])
    completed=[];losses=[]
    if state_path.exists():
        state=load_tensor(state_path);parameter.data.copy_(state['parameter'].to(rt.device));optimizer.load_state_dict(state['optimizer']);completed=state['completed'];losses=state['losses']
    with torch.no_grad():clean=rt.decode(rt.tail(z,cache)).detach()
    while True:
        step=reserve(ledger,cfg['W']['updates'])
        if step is None:break
        optimizer.zero_grad(set_to_none=True)
        pre=-channel if step%2==0 else 0;expected=-pre
        direction=core.rotate(parameter,pre)
        delta=core.budget_direction(direction,host,cfg['relative_l2'])
        injected=core.insert(z,core.inject_rounded(host,delta,cfg['relative_l2']))
        marked=core.quantize_ste(rt.decode(rt.tail(injected,cache)))
        positive=core.quantize_ste(core.rotate(marked,expected,128/255))
        negative_angle=0 if expected else (channel if channel else 10)
        negative=core.quantize_ste(core.rotate(marked,negative_angle,128/255))
        sp=train_bank(core.crop(rt.encode(positive),24))[0]
        sn=train_bank(core.crop(rt.encode(negative),24))[0]
        competitor=torch.cat([sp[:idx],sp[idx+1:]]).max()
        loss=F.relu(cfg['W']['margin']+competitor-sp[idx])+F.relu(cfg['W']['margin']+sn[idx]-sp[idx])
        loss=loss+100*(marked-clean).square().mean()+100*core.crop(marked-clean,192).square().mean()
        if not torch.isfinite(loss):raise ValueError('Nonfinite W loss')
        loss.backward()
        if parameter.grad is None or not torch.isfinite(parameter.grad).all() or parameter.grad.norm()==0:raise ValueError('Invalid W gradient through sampling and VAE')
        optimizer.step();completed.append(step);losses.append(float(loss.detach()))
        save_tensor(state_path,{'parameter':parameter.detach().cpu(),'optimizer':optimizer.state_dict(),'completed':completed,'losses':losses})
        print('W',dest.parent.name,channel,'update',step+1,'/',cfg['W']['updates'],flush=True)
    a.atomic_json(dest/'optimization.json',{'reserved_updates':a.read(ledger)['reserved'],'completed_updates':len(completed),'missing_update_indices':sorted(set(range(cfg['W']['updates']))-set(completed)),
        'losses':losses,'optimization_seconds_this_call':time.perf_counter()-call_started,'training_wrong_keys':'8 disjoint from evaluation 32','per_image_optimization':True,'parameter_shared_between_same_identity_upright_and_prerotated':True})
    return parameter.detach(),clean

def run_cw(root,cfg,identity,synthetic=False):
    if all_evaluated(root,('CW_original','C','W'),[r for r in identity['sources'] if r['split']=='pilot_dev']):return
    if not any((root/'sources'/r['id']/'cache.pt').exists() for r in identity['sources'] if r['split']=='pilot_dev'):
        raise FileNotFoundError('CW not executed: no pilot writer caches; inspect prepare.log and preparation_progress.json')
    rt=(ToyRuntime if synthetic else Runtime)(cfg,transformer=True)
    hf=carrier_bank(cfg,rt.device);cbank=carrier_bank(cfg,rt.device,'C');train=carrier_bank(cfg,rt.device,training=True)
    assets=a.asset_view(a.ToyVAE(),a.ToyProcessor()) # Only HF carrier construction/projection uses these placeholders.
    try:
        for source in [r for r in identity['sources'] if r['split']=='pilot_dev']:
            sid=source['id']
            try:
                cache=source_cache(root,sid);z=cache['z18'].to(rt.device).to(rt.dtype);host=core.crop(z,24)
                with torch.no_grad():
                    tail=rt.tail(z,cache);clean=core.to_image(rt.decode(tail))
                    error=float((tail-cache['z0'].to(rt.device).float()).abs().max())
                a.atomic_json(root/'sources'/sid/'tail_replay.json',{'max_abs_latent_error':error,'note':'Manual final Euler step versus generation cache; same paired implementation is used in all new writing arms.'})
                clean_path=root/'sources'/sid/'decoded_unmarked.png';write_image(clean_path,clean)
            except Exception as error:
                a.atomic_json(root/'sources'/sid/'cw_failure.json',{'type':type(error).__name__,'message':str(error)[:600]});continue
            for route,bank in [('CW_original',hf),('C',cbank),('W',hf)]:
                evaluate_unit(root,route,sid,b.arms()[0],clean_path,lambda im:read_rgb(rt,im,bank),cfg)
                for channel in core.CHANNELS:
                    related=[arm for arm in b.arms() if arm['channel']==channel]
                    if all((root/route/sid/arm['id']/'evaluation.json').exists() for arm in related):continue
                    try:
                        learned=None
                        if route=='W':learned,_=optimize_w(rt,cache,channel,cfg,root/'W'/sid/f'optimization_{channel:+d}',train)
                        for arm in related:
                            dest=root/route/sid/arm['id'];image_path=dest/'image.png'
                            if not image_path.exists():
                                started=time.perf_counter()
                                with torch.no_grad():
                                    if route=='CW_original':new,budget,stats=b.inject_local(host,b.KEYS[channel],arm['pre_angle'],assets)
                                    else:
                                        direction=core.rotate(learned,arm['pre_angle']) if route=='W' else core.analytic_carrier(b.KEYS[channel],arm['pre_angle'],waves=cfg['C']['waves'],band=cfg['C']['frequency_cycles_per_latent_pixel']).to(rt.device)
                                        delta=core.budget_direction(direction,host,cfg['relative_l2']);new=core.inject_rounded(host,delta,cfg['relative_l2'])
                                    actual=float((new.float()-host.float()).norm()/host.float().norm())
                                    if actual>cfg['relative_l2']*(1+1e-5):raise ValueError('Budget violation')
                                    image=core.to_image(rt.decode(rt.tail(core.insert(z,new),cache)))
                                write_image(image_path,image);a.atomic_json(dest/'embedding.json',{'relative_l2_actual':actual,'injection_step':18,'post_injection_steps':1,'channel':channel,'pre_angle':arm['pre_angle'],'write_decode_seconds_excluding_W_optimization':time.perf_counter()-started})
                            evaluate_unit(root,route,sid,arm,image_path,lambda im:read_rgb(rt,im,bank),cfg,clean_path)
                            print(route,sid,arm['id'],'evaluated',flush=True)
                    except Exception as error:
                        a.atomic_json(root/route/sid/f'failure_{channel:+d}.json',{'type':type(error).__name__,'message':str(error)[:700]});clear()
    finally:rt.close()

def train_l(rt,root,cfg,identity,kind):
    call_started=time.perf_counter()
    dest=root/'L_training'/kind;dest.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(cfg['seed'])
    writer=core.Writer().to(rt.device);reader=core.RGBReader().to(rt.device)
    if kind=='fixed':writer.requires_grad_(False)
    parameters=list(reader.parameters())+([] if kind=='fixed' else list(writer.parameters()))
    optimizer=torch.optim.Adam(parameters,lr=cfg['L']['learning_rate'])
    checkpoint=dest/'checkpoint.pt';completed=[];losses=[]
    if checkpoint.exists():
        state=load_tensor(checkpoint);writer.load_state_dict(state['writer']);reader.load_state_dict(state['reader']);optimizer.load_state_dict(state['optimizer']);completed=state['completed'];losses=state['losses']
    rows=[r for r in identity['sources'] if r['split']=='train']
    missing=[r['id'] for r in rows if not (root/'sources'/r['id']/'cache.pt').exists()]
    if missing:raise FileNotFoundError('Training split incomplete: '+','.join(missing))
    bank=carrier_bank(cfg,rt.device)
    training_data={}
    for row in rows:
        z0=source_cache(root,row['id'])['z0'].float()
        clean=root/'sources'/row['id']/'L_unmarked.png'
        if not clean.exists():
            with torch.no_grad():write_image(clean,core.to_image(rt.decode(z0.to(rt.device))))
        with Image.open(clean) as im:training_data[row['id']]=(z0,core.from_image(im))
    while True:
        step=reserve(dest/'attempts.json',cfg['L']['updates_per_arm'])
        if step is None:break
        rng=np.random.default_rng(cfg['seed']+step);row=rows[int(rng.integers(len(rows)))];idx=int(rng.integers(3));orientation=int(rng.choice(core.CHANNELS))
        z0,clean0=training_data[row['id']];z=z0.to(rt.device);host=core.crop(z,24);clean=clean0.to(rt.device)
        optimizer.zero_grad(set_to_none=True)
        # 1/4 unmarked, 1/4 wrong orientation, 1/2 aligned positives. Identity and pre-angle are independently sampled.
        if step%4==0:
            view=core.rotate(clean,int(rng.choice(cfg['angles'])),128/255).clamp(0,1);marked=clean;target=3
        else:
            direction=bank.carriers[idx:idx+1] if kind=='fixed' else writer(host,torch.tensor([idx],device=rt.device))
            delta=core.budget_direction(core.rotate(direction,-orientation),host,cfg['relative_l2'])
            marked=core.quantize_ste(rt.decode(core.insert(z,core.inject_rounded(host,delta,cfg['relative_l2']))))
            offset=int(rng.choice([-10,-7,7,10])) if step%4==1 else int(rng.choice([-1,0,1]))
            target=3 if step%4==1 else idx
            view=core.quantize_ste(core.rotate(marked,orientation+offset,128/255))
        logits=reader(view)
        loss=F.cross_entropy(logits,torch.tensor([target],device=rt.device))
        loss=loss+100*(marked-clean).square().mean()+100*core.crop(marked-clean,192).square().mean()
        if not torch.isfinite(loss):raise ValueError('Nonfinite L training loss')
        loss.backward()
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in parameters):raise ValueError('Nonfinite L gradient')
        optimizer.step();completed.append(step);losses.append(float(loss.detach()))
        save_tensor(checkpoint,{'writer':writer.state_dict(),'reader':reader.state_dict(),'optimizer':optimizer.state_dict(),'completed':completed,'losses':losses})
        if step%20==19:print('L',kind,'training',step+1,'/',cfg['L']['updates_per_arm'],flush=True)
    missing_updates=sorted(set(range(cfg['L']['updates_per_arm']))-set(completed))
    a.atomic_json(dest/'training.json',{'planned_updates':cfg['L']['updates_per_arm'],'completed_updates':len(completed),'missing_update_indices':missing_updates,
        'losses':losses,'training_seconds_this_call':time.perf_counter()-call_started,'selection':'final_only','test_adaptation':False,'identity_classes':3,'background_class':True,'random_identity_independent_of_source_and_orientation':True})
    if missing_updates:raise RuntimeError('L training interrupted/failed updates retained; not evaluating an incomplete checkpoint')
    writer.eval().requires_grad_(False);reader.eval().requires_grad_(False)
    return writer,reader

def run_l(root,cfg,identity,synthetic=False):
    if all_evaluated(root,('L_fixed','L'),[r for r in identity['sources'] if r['split']!='train']):return
    missing=[r['id'] for r in identity['sources'] if r['split']=='train' and not (root/'sources'/r['id']/'cache.pt').exists()]
    if missing:raise FileNotFoundError('L not executed: training split incomplete: '+','.join(missing))
    rt=(ToyRuntime if synthetic else Runtime)(cfg)
    bank=carrier_bank(cfg,rt.device)
    try:
        for kind in ('fixed','joint'):
            route='L_fixed' if kind=='fixed' else 'L'
            try:
                writer,reader=train_l(rt,root,cfg,identity,kind)
                def read(image):
                    with torch.no_grad():return torch.softmax(reader(core.from_image(image,rt.device)),1)[0].cpu().tolist()
                for row in [r for r in identity['sources'] if r['split']!='train']:
                    sid=row['id']
                    try:
                        z=source_cache(root,sid)['z0'].to(rt.device).float();host=core.crop(z,24)
                        clean_path=root/'sources'/sid/'L_unmarked.png'
                        if not clean_path.exists():
                            with torch.no_grad():write_image(clean_path,core.to_image(rt.decode(z)))
                        for arm in b.arms():
                            if arm['channel'] is None:image_path=clean_path
                            else:
                                dest=root/route/sid/arm['id'];image_path=dest/'image.png'
                                if not image_path.exists():
                                    idx=core.CHANNELS.index(arm['channel'])
                                    with torch.no_grad():
                                        direction=bank.carriers[idx:idx+1] if kind=='fixed' else writer(host,torch.tensor([idx],device=rt.device))
                                        delta=core.budget_direction(core.rotate(direction,arm['pre_angle']),host,cfg['relative_l2'])
                                        injected=core.inject_rounded(host,delta,cfg['relative_l2'])
                                        actual=float((injected-host).norm()/host.norm())
                                        image=core.to_image(rt.decode(core.insert(z,injected)))
                                    write_image(image_path,image);a.atomic_json(dest/'embedding.json',{'relative_l2_actual':actual,'location':'final_latent_before_decode','single_forward':kind=='joint','test_adaptation':False})
                            evaluate_unit(root,route,sid,arm,image_path,read,cfg,clean_path)
                        print(route,sid,row['split'],'evaluated',flush=True)
                    except Exception as error:a.atomic_json(root/route/sid/'failure.json',{'type':type(error).__name__,'message':str(error)[:700]});clear()
            except Exception as error:
                a.atomic_json(root/route/'failure.json',{'type':type(error).__name__,'message':str(error)[:700]});traceback.print_exc();clear()
    finally:rt.close()

def report(root,cfg,identity):
    summaries=[];readout=[];curves=[]
    for route in ('R_original','R','CW_original','C','W','L_fixed','L'):
        splits=('pilot_dev','dev','test') if route.startswith('L') else ('pilot_dev',)
        for split in splits:
            source_rows=[r for r in identity['sources'] if r['split']==split]
            n=len(source_rows);complete=0;missing=[];joint3=joint35=peaks=rank3=rank35=0;nullwrong=0;nullmax=[];quality=[];zero=zero_rank=up=up_rank=0
            background_joint=background_accept=unmarked_background_loses=0;read_seconds=0.;attempted=False
            for source in source_rows:
                sid=source['id']
                for arm in b.arms():
                    path=root/route/sid/arm['id']/'evaluation.json'
                    attempted=attempted or path.exists()
                    rows=a.read(path)['rows'] if path.exists() else []
                    good={r['angle']:r['scores'] for r in rows if r['status']=='completed'}
                    read_seconds+=sum(r.get('read_seconds',0) for r in rows)
                    missing.extend([{'source':sid,'arm':arm['id'],'angle':ang} for ang in cfg['angles'] if ang not in good]);complete+=len(good)
                    for angle,scores in good.items():
                        for idx,c in enumerate(core.CHANNELS):readout.append({'route':route,'split':split,'source':sid,'arm':arm['id'],'angle':angle,'identity':c,'score':scores[idx],
                            'rank3':1+sum(scores[j]>=scores[idx] for j in range(3) if j!=idx),'rank35':None if len(scores)!=35 else 1+sum(scores[j]>=scores[idx] for j in range(35) if j!=idx)})
                    if arm['channel'] is None:
                        nullmax.extend(max(s[:3]) for s in good.values());nullwrong+=sum(max(s[:3])>max(s[3:]) for s in good.values() if len(s)==35)
                        unmarked_background_loses+=sum(max(s[:3])>s[3] for s in good.values() if len(s)==4)
                        continue
                    if path.exists() and a.read(path)['quality'] is not None:quality.append(a.read(path)['quality'])
                    idx=core.CHANNELS.index(arm['channel']);expected=arm['channel'] if arm['role']=='prerotated' else 0
                    peak_angles,correct=core.peak([(angle,scores[idx]) for angle,scores in good.items()],expected)
                    correct=bool(correct and len(good)==len(cfg['angles']));target=good.get(expected)
                    r3=target is not None and target[idx]>max(target[j] for j in range(3) if j!=idx)
                    r35=target is not None and len(target)==35 and target[idx]>max(target[j] for j in range(35) if j!=idx)
                    bg=target is not None and len(target)==4 and target[idx]>target[3]
                    curves.append({'route':route,'split':split,'source':sid,'arm':arm['id'],'label':expected,'peak_angles':peak_angles,'complete':len(good)==len(cfg['angles']),'peak_correct':correct,'rank_first_3':r3,'rank_first_35':r35 if target is not None and len(target)==35 else None})
                    if arm['role']=='prerotated':
                        peaks+=correct;rank3+=r3;rank35+=r35;joint3+=correct and r3;joint35+=correct and r35
                        background_accept+=bg and r3;background_joint+=correct and r3 and bg
                    elif arm['channel']==0:zero+=correct;zero_rank+=r3
                    else:up+=correct;up_rank+=r3
            quality_pass=sum((q['psnr_db'] is None or q['psnr_db']>=38) and (q['patch_psnr_db'] is None or q['patch_psnr_db']>=32) for q in quality)
            summary={'route':route,'split':split,'sources':n,'planned_conditions':n*6*len(cfg['angles']),'completed_conditions':complete,'missing_conditions':missing,
                'planned_nonzero_curves':2*n,'peak_correct':peaks,'rank_first_3':rank3,'joint_peak_rank3':joint3,
                'rank_first_35':None if route.startswith('L') else rank35,'joint_peak_rank35':None if route.startswith('L') else joint35,
                'zero_peak_correct':zero,'zero_rank_first3':zero_rank,'upright_peak_correct':up,'upright_rank_first3':up_rank,
                'planned_unmarked_conditions':n*len(cfg['angles']),'completed_unmarked_conditions':len(nullmax),
                'unmarked_beats_32wrong':None if route.startswith('L') else nullwrong,
                'unmarked_max_response_median':float(np.median(nullmax)) if nullmax else None,
                'L_joint_peak_rank3_beats_background':background_joint if route.startswith('L') else None,
                'L_identity_beats_background_at_label':background_accept if route.startswith('L') else None,
                'L_unmarked_argmax_not_background':unmarked_background_loses if route.startswith('L') else None,
                'read_seconds_completed_conditions':read_seconds,
                'planned_quality_pairs':None if route.startswith('R') else n*5,'completed_quality_pairs':len(quality),'quality_screen_pass':quality_pass,
                'status':'completed' if not missing else 'incomplete','threshold_status':'not_calibrated; null rank is not FPR'}
            if not complete:
                summary['status']='failed_evaluation' if attempted else 'not_executed'
                for key in ('peak_correct','rank_first_3','joint_peak_rank3','rank_first_35','joint_peak_rank35',
                    'zero_peak_correct','zero_rank_first3','upright_peak_correct','upright_rank_first3',
                    'L_joint_peak_rank3_beats_background','L_identity_beats_background_at_label'):
                    summary[key]=None
            if not nullmax:
                summary['unmarked_beats_32wrong']=None;summary['L_unmarked_argmax_not_background']=None
            if not quality:summary['quality_screen_pass']=None
            summaries.append(summary)
    optimization_gaps=[]
    for path in (root/'W').glob('*/optimization_*/optimization.json'):
        record=a.read(path)
        if record['missing_update_indices']:optimization_gaps.append({'path':str(path.relative_to(root)),'missing_updates':record['missing_update_indices']})
    if optimization_gaps:
        for row in summaries:
            if row['route']=='W' and row['status']=='completed':row['status']='completed_images_with_optimization_gaps'
    a.atomic_json(root/'summary.json',{'mode':identity['mode'],'stage':'four_routes_R_L_W_C','routes':summaries,'scientific_status':'not_established',
        'planned_generated_source_caches':len(identity['sources']),'completed_source_caches':sum((root/'sources'/s['id']/'cache.pt').exists() for s in identity['sources']),
        'W_optimization_gaps':optimization_gaps,
        'L_scope':'3 trained upright identities plus background; not arbitrary payload and not 35-key attribution',
        'comparison':'Compare each route to its own matched baseline; R source pixels differ from new generation caches; common rank3 only across all routes',
        'no_xy_localization':True,'automatic_expansion':False})
    a.atomic_json(root/'curves.json',curves)
    b.write_csv(root/'readout.csv',readout)
    b.write_csv(root/'comparison.csv',[{k:v for k,v in r.items() if k!='missing_conditions'} for r in summaries])
    try:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        rows=[r for r in summaries if r['split']=='pilot_dev' and r['completed_conditions']]
        fig,ax=plt.subplots(figsize=(11,4));ax.bar([r['route'] for r in rows],[r['joint_peak_rank3'] for r in rows],label='Peak + rank1 among 3 identities')
        learning=[r for r in rows if r['route'].startswith('L')]
        ax.bar([r['route'] for r in learning],[r['L_joint_peak_rank3_beats_background'] for r in learning],facecolor='none',edgecolor='black',hatch='///',label='L also beats background class')
        if not rows:ax.text(.5,.5,'No valid observations; methods not evaluated',ha='center',transform=ax.transAxes)
        ax.set_ylim(0,8);ax.set_ylabel('Count / 8 nonzero curves');ax.set_title('Four-source DEVELOPMENT diagnostic, not generalization');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(root/'comparison.png',dpi=140);plt.close(fig)
    except ImportError:pass
    print(json.dumps({'root':str(root),'routes':[{k:r[k] for k in ('route','split','status','completed_conditions','joint_peak_rank3')} for r in summaries]},indent=2),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['public','prepare','R','CW','L','report']);p.add_argument('--base',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--synthetic',action='store_true');args=p.parse_args()
    root,cfg,identity=initialize(args.base,args.source,args.synthetic)
    started=time.time();error=None
    a.atomic_json(root/'execution'/(args.stage+'_started.json'),{'stage':args.stage,'started':started,'status':'started','pid':os.getpid()})
    try:
        if args.stage in ('public','prepare'):prepare_sources(cfg,identity['sources'] if args.stage=='prepare' else [],root,a.atomic_json,args.synthetic)
        elif args.stage=='R':run_r(root,args.source,cfg,identity,args.synthetic)
        elif args.stage=='CW':run_cw(root,cfg,identity,args.synthetic)
        elif args.stage=='L':run_l(root,cfg,identity,args.synthetic)
    except Exception as exc:
        error={'type':type(exc).__name__,'message':str(exc)[:1000]};traceback.print_exc()
    finally:
        if args.stage!='report':
            dest=root/'execution';dest.mkdir(exist_ok=True)
            with (dest/'attempts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'stage':args.stage,'started':started,'seconds':time.time()-started,'error':error,'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0})+'\n')
        report(root,cfg,identity)
    if error:raise SystemExit(1)

if __name__=='__main__':main()
