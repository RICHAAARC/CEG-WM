"""C0 coexistence / oracle bound, followed conditionally by a blind two-candidate loop."""
from __future__ import annotations
import argparse,importlib.util,importlib.metadata,json,os,platform,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
from PIL import Image
HERE=Path(__file__).resolve().parent
FROZEN=HERE/'frozen'
if not FROZEN.exists():FROZEN=HERE.parent/'angle_sync_four_v1'
sys.path.insert(0,str(FROZEN))
spec=importlib.util.spec_from_file_location('loop_four_base',FROZEN/'run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
a,b,core=m.a,m.b,m.core
ARMS=('sync_only','reference_only','content_only','combined','unmarked')

def configuration():
    cfg=m.config();cfg['loop']=a.read(HERE/'config.json');assert cfg['relative_l2']==cfg['loop']['relative_l2']==.012
    assert cfg['loop']['mixture_weights']==[1,1,1] and cfg['loop']['max_candidates']==2
    assert cfg['loop']['source_ids']==['new01','new02','new03','new04']
    assert cfg['loop']['attack_angles']==[0,10,9,11] and cfg['loop']['content_wrong_key_count']==32
    return cfg

def content_keys(cfg):
    prefix=cfg['loop']['content_key_namespace']
    keys=[a.digest({'namespace':prefix,'role':'target'})]+[a.digest({'namespace':prefix,'wrong':i}) for i in range(32)]
    assert len(set(keys))==33 and not set(keys)&set(b.READER_KEYS)
    return keys

def initialize(base,source,synthetic=False):
    cfg=configuration();versions={}
    for name in ('torch','numpy','Pillow','diffusers','transformers','accelerate'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]='absent'
    identity={'mode':'synthetic_engineering_only' if synthetic else 'sd35_real','stage':cfg['loop']['stage'],'config':cfg,
        'source_path':str(source),'source_run_record':a.sha(source/'run.json') if (source/'run.json').exists() else None,
        'geometry_keys':list(b.READER_KEYS),'content_keys':content_keys(cfg),'versions':versions,'python':platform.python_version(),
        'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none',
        'code':{n:a.sha(p) for n,p in {'loop':Path(__file__),'config':HERE/'config.json','frozen':Path(m.__file__),
            'runtime':FROZEN/'runtime.py','core':Path(core.__file__),'stage_a':Path(a.__file__),'stage_b':Path(b.__file__)}.items()}}
    root=base/'runs'/a.digest(identity)[:20]
    if root.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(root.resolve()):raise ValueError('Input/output must be separate')
    root.mkdir(parents=True,exist_ok=True);a.atomic_json(root/'run.json',identity);a.atomic_json(base/'latest_run.json',{'root':str(root)})
    torch.set_num_threads(2 if synthetic else min(4,os.cpu_count() or 2));torch.manual_seed(cfg['seed'])
    return root,cfg,identity

def input_paths(source,sid):
    return {'cache':source/'sources'/sid/'cache.pt','checkpoint':source/'W'/sid/'optimization_+10/checkpoint.pt',
        'optimization':source/'W'/sid/'optimization_+10/optimization.json'}

def inspect_source(root,source,cfg,synthetic=False):
    if (root/'inputs.json').exists():return
    rec=a.read(source/'run.json')
    if rec['mode']!=('synthetic_engineering_only' if synthetic else 'sd35_real'):raise ValueError('Source mode mismatch')
    if rec['stage']!=cfg['loop']['source_stage']:raise ValueError('Source stage mismatch')
    for k in ('model_id','model_revision','image_size','patch_size','generation_steps','injection_step_zero_based','guidance_scale','relative_l2'):
        if rec['config'][k]!=cfg[k]:raise ValueError('Source method mismatch: '+k)
    if rec['config']['W']!=cfg['W']:raise ValueError('Source optimizer protocol mismatch')
    selected=[];manifest={'run.json':a.sha(source/'run.json')}
    for sid in cfg['loop']['source_ids']:
        try:
            paths=input_paths(source,sid);cache=m.load_tensor(paths['cache']);checkpoint=m.load_tensor(paths['checkpoint']);opt=a.read(paths['optimization'])
            if cache['z18'].shape!=(1,16,64,64) or checkpoint['parameter'].shape!=(1,16,24,24):raise ValueError('Input tensor shape mismatch')
            if not torch.isfinite(cache['z18']).all() or not torch.isfinite(checkpoint['parameter']).all():raise ValueError('Nonfinite writer input')
            if sorted(checkpoint['completed'])!=list(range(16)) or opt['completed_updates']!=16 or opt['missing_update_indices']:raise ValueError('Incomplete original W optimization')
            if checkpoint['parameter'].norm()==0:raise ValueError('Empty W direction')
            for path in paths.values():manifest[str(path.relative_to(source))]=a.sha(path)
            selected.append({'source':sid,'status':'ready'})
        except Exception as error:selected.append({'source':sid,'status':'failed','type':type(error).__name__,'message':str(error)[:800]})
    a.atomic_json(root/'inputs.json',{'sources':selected,'input_hashes':manifest,'source_read_only':True})

def verify_source(root,source):
    if not (root/'inputs.json').exists():return
    changed=[]
    for name,expected in a.read(root/'inputs.json')['input_hashes'].items():
        if not (source/name).exists() or a.sha(source/name)!=expected:changed.append(name)
    a.atomic_json(root/'source_integrity.json',{'unchanged':not changed,'changed_files':changed})

def mixtures(host,directions,cap=.012):
    """One common scale, shared by joint and matched single-component arms, including rounding."""
    units=[core.unit(x.float()) for x in directions];summed=sum(units)
    if not torch.isfinite(summed).all() or summed.norm()<1e-8:raise ValueError('Degenerate mixture')
    limit=host.float().norm()*cap;alpha=limit/summed.norm()
    raw={'sync_only':units[0],'reference_only':units[1],'content_only':units[2],'combined':summed}
    for _ in range(8):
        out={name:(host.float()+alpha*x).to(host.dtype) for name,x in raw.items()}
        norms={name:(value.float()-host.float()).norm() for name,value in out.items()}
        largest=max(float(v) for v in norms.values())
        if largest<=float(limit)*(1+1e-6):
            return out,{'common_component_scale':float(alpha),'intended_component_relative_l2':float(alpha/host.float().norm()),
                'actual_relative_l2':{k:float(v/host.float().norm()) for k,v in norms.items()},
                'unit_gram_matrix':[[float((x*y).sum()) for y in units] for x in units],
                'weights':[1,1,1],'no_independent_component_renormalization':True}
        alpha=alpha*min(1.,float(limit)/largest*.995)
    raise ValueError('Stored-dtype joint budget enforcement failed')

def image_path(root,sid,arm):return root/'images'/sid/arm/'image.png'
def written(root,sid,arm):
    p=image_path(root,sid,arm);return p.exists() and (p.parent/'embedding.json').exists()

def write_images(root,source,cfg,synthetic=False):
    if all(written(root,sid,arm) for sid in cfg['loop']['source_ids'] for arm in ARMS):return
    inputs=a.read(root/'inputs.json');ready={r['source'] for r in inputs['sources'] if r['status']=='ready'}
    if not ready:raise FileNotFoundError('No valid writer inputs; inspect must complete first')
    rt=(m.ToyRuntime if synthetic else m.Runtime)(cfg,transformer=True)
    assets=a.asset_view(a.ToyVAE(),a.ToyProcessor())
    def carrier(key):return m.reconstruct_hf_carrier(key,(1,16,24,24),assets,dtype=torch.float32,device=rt.device)
    reference=carrier(b.KEYS[0]);content=carrier(content_keys(cfg)[0])
    try:
        for sid in cfg['loop']['source_ids']:
            if sid not in ready:continue
            if all(written(root,sid,arm) for arm in ARMS):continue
            try:
                paths=input_paths(source,sid);cache=m.load_tensor(paths['cache']);direction=m.load_tensor(paths['checkpoint'])['parameter'].to(rt.device)
                z=cache['z18'].to(rt.device).to(rt.dtype);host=core.crop(z,24)
                with torch.no_grad():
                    patches,allocation=mixtures(host,[core.rotate(direction,-10),reference,content],cfg['relative_l2'])
                    tail=rt.tail(z,cache);clean=core.to_image(rt.decode(tail))
                a.atomic_json(root/'images'/sid/'allocation.json',{**allocation,'tail_cache_max_abs_error':float((tail-cache['z0'].to(rt.device).float()).abs().max()),
                    'original_W_updates_reused':16,'new_optimization_updates':0})
                for arm in ARMS:
                    if written(root,sid,arm):continue
                    started=time.perf_counter()
                    with torch.no_grad():image=clean if arm=='unmarked' else core.to_image(rt.decode(rt.tail(core.insert(z,patches[arm]),cache)))
                    quality=None if arm=='unmarked' else m.image_quality(clean,image)
                    p=image_path(root,sid,arm);m.write_image(p,image)
                    a.atomic_json(p.parent/'embedding.json',{'arm':arm,'source':sid,'quality':quality,
                        'relative_l2_actual':0. if arm=='unmarked' else allocation['actual_relative_l2'][arm],
                        'write_decode_seconds':time.perf_counter()-started,'injection_step':18,'post_injection_steps':1})
                    print('Written',sid,arm,flush=True)
            except Exception as error:
                a.atomic_json(root/'images'/sid/'failure.json',{'type':type(error).__name__,'message':str(error)[:800]});m.clear()
    finally:rt.close()

def strict_rank(scores,idx):return 1+sum(v>=scores[idx] for j,v in enumerate(scores) if j!=idx)
def top_candidates(scores):return sorted(range(3),key=lambda i:(-scores[i],core.CHANNELS[i]))[:2]
def geometry_info(scores):
    scores=m.finite_scores(scores)
    return {'scores':scores,'reference_rank35':strict_rank(scores,1),'reference_pass':strict_rank(scores,1)==1,
        'sync_rank35':strict_rank(scores,2),'sync_rank3':strict_rank(scores[:3],2),
        'candidate_angles':[core.CHANNELS[i] for i in top_candidates(scores)]}
def content_info(scores):
    scores=m.finite_scores(scores);rank=strict_rank(scores,0)
    return {'scores':scores,'rank33':rank,'rank_pass':rank==1,'margin':scores[0]-max(scores[1:]),
        'wrong_keys_beating_target':sum(v>=scores[0] for v in scores[1:]),
        'wrong_key_top1_count':sum(strict_rank(scores,i)==1 for i in range(1,33))}

class Readers:
    def __init__(self,rt,cfg):
        self.rt=rt;self.geometry_bank=m.carrier_bank(cfg,rt.device)
        assets=a.asset_view(a.ToyVAE(),a.ToyProcessor())
        carriers=torch.cat([m.reconstruct_hf_carrier(k,(1,16,24,24),assets,dtype=torch.float32,device=rt.device) for k in content_keys(cfg)])
        self.content_bank=core.Correlation(carriers)
    def patch(self,image):return core.crop(self.rt.encode(core.from_image(image,self.rt.device)),24)
    @torch.no_grad()
    def geometry(self,image):return geometry_info(self.geometry_bank(self.patch(image))[0].cpu().tolist())
    @torch.no_grad()
    def content(self,image):return content_info(self.content_bank(self.patch(image))[0].cpu().tolist())
    @torch.no_grad()
    def both(self,image):
        patch=self.patch(image)
        return {'geometry':geometry_info(self.geometry_bank(patch)[0].cpu().tolist()),'content':content_info(self.content_bank(patch)[0].cpu().tolist())}

def blind_read(image,read_geometry,read_content):
    """Only observed RGB and fixed public readers. No truth angle, source state or original image."""
    initial=read_geometry(image);candidates=[];rectified={}
    for angle in initial['candidate_angles']:
        corrected=b.attack(image,-angle) # Always resample the original attacked input, never a previous candidate.
        check=read_geometry(corrected);rectified[angle]=corrected
        candidates.append({'angle':angle,'reference':check})
    eligible=[r['angle'] for r in candidates if r['reference']['reference_pass']]
    selected=eligible[0] if len(eligible)==1 else None
    result={'initial':initial,'candidates':candidates,'eligible_angles':eligible,'selected_angle':selected,
        'selection_status':'unique' if selected is not None else ('ambiguous' if eligible else 'rejected'),
        'content':None,'content_rank_accept':False}
    if selected is not None:
        result['content']=read_content(rectified[selected]);result['content_rank_accept']=result['content']['rank_pass']
    return result,rectified.get(selected)

def case_path(root,sid,arm,angle):return root/'precheck'/sid/arm/f'angle_{angle:+03d}'
def quality_pass(q):return q is None or ((q['psnr_db'] is None or q['psnr_db']>=38) and (q['patch_psnr_db'] is None or q['patch_psnr_db']>=32))

def source_gate(records):
    def get(arm,angle,path,field):
        r=records.get((arm,angle),{})
        if r.get('status')!='completed':return False
        obj=r[path]
        if field=='sync_candidate':return 10 in obj['geometry']['candidate_angles']
        if field=='reference':return obj['geometry']['reference_pass']
        if field=='content':return obj['content']['rank_pass']
        return obj['geometry']['reference_pass'] and obj['content']['rank_pass']
    checks={'sync_component_candidate':get('sync_only',10,'direct','sync_candidate'),
        'reference_component_clean':get('reference_only',0,'direct','reference'),
        'content_component_clean':get('content_only',0,'direct','content'),
        'reference_component_oracle':get('reference_only',10,'oracle','reference'),
        'content_component_oracle':get('content_only',10,'oracle','content'),
        'coexistence_clean':get('combined',0,'direct','both'),
        'coexistence_sync_candidate':get('combined',10,'direct','sync_candidate'),
        'coexistence_oracle':get('combined',10,'oracle','both')}
    return {'checks':checks,'pass':all(checks.values())}

def precheck_summary(root,cfg):
    records={};missing=[];failures=[];quality=[];source_checks=[]
    for sid in cfg['loop']['source_ids']:
        local={}
        for arm in ARMS:
            emb=image_path(root,sid,arm).parent/'embedding.json'
            if emb.exists() and arm!='unmarked':quality.append(a.read(emb)['quality'])
            for angle in cfg['loop']['attack_angles']:
                p=case_path(root,sid,arm,angle)/'readout.json'
                if not p.exists():missing.append({'source':sid,'arm':arm,'angle':angle});continue
                r=a.read(p);local[(arm,angle)]=r;records[(sid,arm,angle)]=r
                if r['status']!='completed':failures.append({'source':sid,'arm':arm,'angle':angle,'error':r.get('message')})
        source_checks.append({'source':sid,**source_gate(local)})
    complete=sum(r['status']=='completed' for r in records.values());quality_ok=len(quality)==16 and all(quality_pass(q) for q in quality)
    return {'planned_cases':80,'completed_cases':complete,'missing':missing,'failures':failures,'source_checks':source_checks,
        'passed_sources':sum(r['pass'] for r in source_checks),'required_sources':4,'quality_pairs':len(quality),
        'quality_screen_pass':sum(quality_pass(q) for q in quality),'gate_pass':complete==80 and quality_ok and all(r['pass'] for r in source_checks),
        'gate_scope':'development mechanism gate only; sync top2 coverage, reference/content strict ranks, no calibrated detection'}

def run_precheck(root,cfg,synthetic=False):
    if (root/'precheck.json').exists() and not precheck_summary(root,cfg)['missing']:return
    if not any(written(root,sid,arm) for sid in cfg['loop']['source_ids'] for arm in ARMS):raise FileNotFoundError('No saved output images')
    rt=(m.ToyRuntime if synthetic else m.Runtime)(cfg);reader=Readers(rt,cfg)
    try:
        for sid in cfg['loop']['source_ids']:
            for arm in ARMS:
                if not written(root,sid,arm):continue
                with Image.open(image_path(root,sid,arm)) as im:clean=im.convert('RGB')
                for angle in cfg['loop']['attack_angles']:
                    dest=case_path(root,sid,arm,angle);out=dest/'readout.json'
                    if out.exists():continue
                    try:
                        attacked=b.attack(clean,angle);m.write_image(dest/'attacked.png',attacked)
                        direct=reader.both(attacked)
                        corrected=b.attack(attacked,-angle)
                        oracle=direct if angle==0 else reader.both(corrected)
                        m.write_image(dest/'oracle.png',corrected)
                        record={'status':'completed','source':sid,'arm':arm,'attack_angle':angle,'direct':direct,'oracle':oracle,
                            'oracle_scope':'truth used only in this diagnostic path; not available to blind_read','input_sha':a.sha(dest/'attacked.png')}
                    except Exception as error:record={'status':'failed','type':type(error).__name__,'message':str(error)[:700]};m.clear()
                    a.atomic_json(out,record)
                print('C0 read',sid,arm,flush=True)
    finally:rt.close()
    a.atomic_json(root/'precheck.json',precheck_summary(root,cfg))

def run_blind(root,cfg,synthetic=False):
    pre=a.read(root/'precheck.json') if (root/'precheck.json').exists() else None
    if not pre or not pre['gate_pass']:
        a.atomic_json(root/'blind_status.json',{'status':'skipped_by_precheck','reason':'C0 must pass on all four sources; no model loaded','planned_cases':80,'completed_cases':0});return
    cases=[(sid,arm,x) for sid in cfg['loop']['source_ids'] for arm in ARMS for x in cfg['loop']['attack_angles']]
    def path(sid,arm,x):return root/'blind'/sid/arm/f'angle_{x:+03d}'/'result.json'
    if all(path(*case).exists() for case in cases):return
    rt=(m.ToyRuntime if synthetic else m.Runtime)(cfg);reader=Readers(rt,cfg)
    try:
        for sid,arm,angle in cases:
            out=path(sid,arm,angle)
            if out.exists():continue
            try:
                input_path=case_path(root,sid,arm,angle)/'attacked.png'
                with Image.open(input_path) as im:observed=im.convert('RGB')
                result,corrected=blind_read(observed,reader.geometry,reader.content)
                if corrected is not None:m.write_image(out.parent/'selected.png',corrected)
                # Ground-truth error is appended AFTER blind selection and content reading.
                result.update(status='completed',source=sid,arm=arm,attack_angle=angle,
                    selected_angle_error=None if result['selected_angle'] is None else result['selected_angle']-angle,
                    minimum_candidate_angle_error=min(abs(x-angle) for x in result['initial']['candidate_angles']),input_sha=a.sha(input_path))
            except Exception as error:result={'status':'failed','type':type(error).__name__,'message':str(error)[:700]};m.clear()
            a.atomic_json(out,result)
            print('C1 read',sid,arm,angle,result['status'],flush=True)
    finally:rt.close()

def report(root,cfg,identity):
    pre=a.read(root/'precheck.json') if (root/'precheck.json').exists() else precheck_summary(root,cfg)
    rows=[];miss=[];blind_errors=[]
    for sid in cfg['loop']['source_ids']:
        for arm in ARMS:
            for angle in cfg['loop']['attack_angles']:
                pp=case_path(root,sid,arm,angle)/'readout.json';bp=root/'blind'/sid/arm/f'angle_{angle:+03d}'/'result.json'
                p=a.read(pp) if pp.exists() else {};br=a.read(bp) if bp.exists() else {}
                if br.get('status')=='failed':blind_errors.append({'source':sid,'arm':arm,'angle':angle,'error':br.get('message')})
                if br.get('status')!='completed':miss.append({'source':sid,'arm':arm,'angle':angle})
                rows.append({'source':sid,'arm':arm,'angle':angle,'direct_content_pass':p.get('direct',{}).get('content',{}).get('rank_pass'),
                    'oracle_content_pass':p.get('oracle',{}).get('content',{}).get('rank_pass'),
                    'direct_content_margin':p.get('direct',{}).get('content',{}).get('margin'),
                    'oracle_content_margin':p.get('oracle',{}).get('content',{}).get('margin'),
                    'blind_completed':br.get('status')=='completed','blind_content_pass':br.get('content_rank_accept') if br.get('status')=='completed' else None,
                    'selection_status':br.get('selection_status'),'selected_angle':br.get('selected_angle'),'selected_angle_error':br.get('selected_angle_error'),
                    'candidate_min_error':br.get('minimum_candidate_angle_error'),
                    'blind_content_margin':(br.get('content') or {}).get('margin'),
                    'direct_wrong_key_top1':p.get('direct',{}).get('content',{}).get('wrong_key_top1_count'),
                    'blind_wrong_key_top1':(br.get('content') or {}).get('wrong_key_top1_count',0) if br.get('status')=='completed' else None})
    comparison=[]
    for arm in ARMS:
        for angle in cfg['loop']['attack_angles']:
            rr=[r for r in rows if r['arm']==arm and r['angle']==angle];complete=sum(r['blind_completed'] for r in rr)
            comparison.append({'arm':arm,'angle':angle,'planned_sources':4,'direct_available':sum(r['direct_content_pass'] is not None for r in rr),
                'direct_content_pass':sum(r['direct_content_pass'] is True for r in rr) if any(r['direct_content_pass'] is not None for r in rr) else None,
                'oracle_content_pass':sum(r['oracle_content_pass'] is True for r in rr) if any(r['oracle_content_pass'] is not None for r in rr) else None,
                'blind_completed':complete,'blind_content_pass':sum(r['blind_content_pass'] is True for r in rr) if complete else None,
                'gained_content_cases':sum(r['blind_content_pass'] is True and r['direct_content_pass'] is False for r in rr) if complete else None,
                'lost_content_cases':sum(r['blind_completed'] and r['direct_content_pass'] is True and not r['blind_content_pass'] for r in rr) if complete else None,
                'unique_candidates':sum(r['selection_status']=='unique' for r in rr) if complete else None,
                'ambiguous':sum(r['selection_status']=='ambiguous' for r in rr) if complete else None,
                'rejected':sum(r['selection_status']=='rejected' for r in rr) if complete else None})
    completed=80-len(miss);negative=[r for r in rows if r['arm'] in ('unmarked','sync_only','reference_only')]
    gains=sum(r['arm']=='combined' and r['angle']==10 and r['blind_content_pass'] is True and r['direct_content_pass'] is False for r in rows)
    nominal_ok=all(r['blind_content_pass'] is True and r['selected_angle']==r['angle'] for r in rows if r['arm']=='combined' and r['angle'] in (0,10))
    new_negative=sum(r['blind_content_pass'] is True and r['direct_content_pass'] is False for r in negative)
    direct_wrong=sum(r['direct_wrong_key_top1'] or 0 for r in rows);blind_wrong=sum(r['blind_wrong_key_top1'] or 0 for r in rows)
    checks={'nominal_and_zero_all_four_content_and_angle_correct':nominal_ok,'at_least_one_nominal_content_gain':gains>0,
        'no_new_negative_content_rank_pass':new_negative==0,'wrong_key_top1_count_not_increased':blind_wrong<=direct_wrong}
    blind_status='completed' if completed==80 else ('skipped_by_precheck' if not pre['gate_pass'] else 'incomplete')
    if blind_status!='completed':checks={k:None for k in checks}
    quality=[]
    for sid in cfg['loop']['source_ids']:
        for arm in ARMS:
            p=image_path(root,sid,arm).parent/'embedding.json'
            if p.exists() and arm!='unmarked':
                rec=a.read(p);quality.append({'source':sid,'arm':arm,'relative_l2_actual':rec['relative_l2_actual'],**rec['quality']})
    output={'mode':identity['mode'],'stage':identity['stage'],'planned_sources':4,'new_generation_trajectories':0,'new_optimization_updates':0,
        'planned_output_images':20,'completed_output_images':sum(written(root,sid,arm) for sid in cfg['loop']['source_ids'] for arm in ARMS),
        'precheck':pre,'blind':{'status':blind_status,'planned_cases':80,'completed_cases':completed,'missing_or_skipped_cases':miss,'failures':blind_errors,
            'decision_checks':checks,'limited_loop_supported':completed==80 and all(checks.values()),'nominal_content_gains':gains if completed else None,
            'new_negative_content_rank_pass':new_negative if completed else None,'direct_wrong_key_top1_count':direct_wrong if pre['completed_cases'] else None,
            'blind_wrong_key_top1_count':blind_wrong if completed else None},
        'comparison':comparison,'quality_pairs':len(quality),'quality_screen_pass':sum(quality_pass(q) for q in quality) if quality else None,
        'source_integrity':a.read(root/'source_integrity.json') if (root/'source_integrity.json').exists() else {'status':'pending_final_report'},
        'threshold_status':'rank-only development proxies, no calibrated detection or FPR',
        'visual_quality_review':'pending_user_review',
        'wrong_key_proxy_scope':'top1 among 33 scores; not calibrated false attribution; rejected candidates produce no content decision',
        'scientific_status':'diagnostic_only_not_established','automatic_expansion':False}
    a.atomic_json(root/'summary.json',output);b.write_csv(root/'comparison.csv',comparison);b.write_csv(root/'paired_readout.csv',rows);b.write_csv(root/'quality.csv',quality)
    print(json.dumps({'root':str(root),'completed_output_images':output['completed_output_images'],
        'C0_completed_cases':pre['completed_cases'],'C0_passed_sources':pre['passed_sources'],'C0_gate_pass':pre['gate_pass'],
        'C1_status':blind_status,'C1_completed_cases':completed,'C1_decision_checks':checks},indent=2),flush=True)
    return output

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('inspect','write','precheck','blind','report'));p.add_argument('--source',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--synthetic',action='store_true');args=p.parse_args()
    root,cfg,identity=initialize(args.base,args.source,args.synthetic);started=time.time();error=None
    a.atomic_json(root/'execution'/(args.stage+'_started.json'),{'stage':args.stage,'started':started,'pid':os.getpid()})
    try:
        if args.stage=='inspect':inspect_source(root,args.source,cfg,args.synthetic)
        elif args.stage=='write':write_images(root,args.source,cfg,args.synthetic)
        elif args.stage=='precheck':run_precheck(root,cfg,args.synthetic)
        elif args.stage=='blind':run_blind(root,cfg,args.synthetic)
        elif args.stage=='report':verify_source(root,args.source)
    except Exception as exc:error={'type':type(exc).__name__,'message':str(exc)[:1000]};traceback.print_exc()
    finally:
        with (root/'execution'/'attempts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'stage':args.stage,'seconds':time.time()-started,'error':error,
            'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0})+'\n')
        report(root,cfg,identity)
    if error:raise SystemExit(1)

if __name__=='__main__':main()
