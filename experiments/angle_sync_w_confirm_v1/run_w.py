"""Frozen W replication. New sources and evaluation probes only; no new optimization objective."""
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
spec=importlib.util.spec_from_file_location('four_base',FROZEN/'run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
a,b,core=m.a,m.b,m.core
ROUTES=('original','W')
GROUPS={'3':list(range(3)),'35':list(range(35)),
        '131':list(range(3))+list(range(35,163)),'163':list(range(163))}

def configuration(synthetic=False):
    cfg=m.config();new=a.read(HERE/'config.json')
    cfg['coarse_angles']=list(cfg['angles']);cfg['replication']=new
    cfg['angles']=sorted(set(cfg['coarse_angles'])|{c+d for c in core.CHANNELS for d in new['offsets']})
    rows=[{'id':f'new{i+1:02d}','split':'independent_replication','seed':new['source_seed_start']+i,
        'prompt':f'A photograph of {scene}, natural lighting, realistic detail, no text.'} for i,scene in enumerate(new['scenes'])]
    old=m.sources()
    for field in ('seed','prompt'):
        assert len({r[field] for r in rows})==12
        assert not {r[field] for r in rows}&{r[field] for r in old}
    if synthetic:rows=rows[:2];cfg['W']['updates']=2
    return cfg,rows

def new_keys(cfg):
    keys=[a.digest({'namespace':cfg['replication']['additional_key_namespace'],'index':i}) for i in range(128)]
    old=set(b.READER_KEYS)|{f'four-route-W-TRAIN-WRONG-{i:02d}' for i in range(8)}
    assert len(set(keys))==128 and not old&set(keys)
    return keys

class ExtendedReader:
    """Original 35 scores use the unmodified original bank; additional keys cannot alter them."""
    def __init__(self,cfg,device):
        self.original=m.carrier_bank(cfg,device)
        assets=a.asset_view(a.ToyVAE(),a.ToyProcessor())
        extra=torch.cat([m.reconstruct_hf_carrier(k,(1,16,24,24),assets,dtype=torch.float32,device=device) for k in new_keys(cfg)])
        self.extra=core.Correlation(extra)
    def __call__(self,patch):return torch.cat([self.original(patch),self.extra(patch)],dim=1)

def initialize(base,synthetic=False):
    cfg,rows=configuration(synthetic)
    versions={}
    for name in ('torch','numpy','Pillow','diffusers','transformers','accelerate'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]='absent'
    identity={'mode':'synthetic_engineering_only' if synthetic else 'sd35_real','stage':cfg['replication']['stage'],
        'config':cfg,'sources':rows,'reader_keys':list(b.READER_KEYS)+new_keys(cfg),'versions':versions,
        'python':platform.python_version(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none',
        'code':{'run_w':a.sha(__file__),'config':a.sha(HERE/'config.json'),
            'frozen_W':a.sha(m.__file__),'core':a.sha(core.__file__),
            'runtime':a.sha(FROZEN/'runtime.py'),'stage_a':a.sha(a.__file__),'stage_b':a.sha(b.__file__)}}
    root=base/'runs'/a.digest(identity)[:20];root.mkdir(parents=True,exist_ok=True)
    a.atomic_json(root/'run.json',identity);a.atomic_json(base/'latest_run.json',{'root':str(root)})
    torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']%2**32)
    torch.set_num_threads(2 if synthetic else min(4,os.cpu_count() or 2))
    return root,cfg,identity

def image_path(root,route,sid,arm):
    return root/'sources'/sid/'decoded_unmarked.png' if arm['channel'] is None else root/route/sid/arm['id']/'image.png'

def written(root,route,sid,arm):
    path=image_path(root,route,sid,arm)
    return path.exists() and (arm['channel'] is None or (path.parent/'embedding.json').exists())

def write_sources(root,cfg,identity,synthetic=False):
    if all(written(root,r,s['id'],arm) for r in ROUTES for s in identity['sources'] for arm in b.arms()):return
    if not any((root/'sources'/s['id']/'cache.pt').exists() for s in identity['sources']):
        raise FileNotFoundError('No source caches; prepare must complete before writing')
    rt=(m.ToyRuntime if synthetic else m.Runtime)(cfg,transformer=True)
    training=m.carrier_bank(cfg,rt.device,training=True)
    assets=a.asset_view(a.ToyVAE(),a.ToyProcessor())
    try:
        for source in identity['sources']:
            sid=source['id'];dest=root/'sources'/sid
            try:
                cache=m.source_cache(root,sid);z=cache['z18'].to(rt.device).to(rt.dtype);host=core.crop(z,24)
                clean_path=dest/'decoded_unmarked.png'
                if not clean_path.exists():
                    with torch.no_grad():
                        tail=rt.tail(z,cache);m.write_image(clean_path,core.to_image(rt.decode(tail)))
                        error=float((tail-cache['z0'].to(rt.device).float()).abs().max())
                    a.atomic_json(dest/'tail_replay.json',{'max_abs_latent_error':error,'comparison':'all writing arms share this same final-step implementation'})
            except Exception as error:
                a.atomic_json(dest/'write_failure.json',{'type':type(error).__name__,'message':str(error)[:800]});continue
            for route in ROUTES:
                for channel in core.CHANNELS:
                    related=[arm for arm in b.arms() if arm['channel']==channel]
                    if all(written(root,route,sid,arm) for arm in related):continue
                    try:
                        learned=None
                        if route=='W':
                            opt=root/'W'/sid/f'optimization_{channel:+d}'
                            learned,_=m.optimize_w(rt,cache,channel,cfg,opt,training)
                            record=a.read(opt/'optimization.json')
                            if record['missing_update_indices']:raise RuntimeError('Reserved but incomplete W updates; no budget top-up or evaluation of incomplete writer')
                        for arm in related:
                            path=image_path(root,route,sid,arm)
                            if written(root,route,sid,arm):continue
                            started=time.perf_counter()
                            with torch.no_grad():
                                if route=='original':injected,_,_=b.inject_local(host,b.KEYS[channel],arm['pre_angle'],assets)
                                else:
                                    delta=core.budget_direction(core.rotate(learned,arm['pre_angle']),host,cfg['relative_l2'])
                                    injected=core.inject_rounded(host,delta,cfg['relative_l2'])
                                actual=float((injected.float()-host.float()).norm()/host.float().norm())
                                if actual>cfg['relative_l2']*(1+1e-5):raise ValueError('Budget violation')
                                marked=core.to_image(rt.decode(rt.tail(core.insert(z,injected),cache)))
                            m.write_image(path,marked)
                            with Image.open(clean_path) as clean:quality=m.image_quality(clean.convert('RGB'),marked)
                            a.atomic_json(path.parent/'embedding.json',{'relative_l2_actual':actual,'channel':channel,'pre_angle':arm['pre_angle'],
                                'quality':quality,'injection_step':18,'post_injection_steps':1,
                                'write_decode_seconds_excluding_optimization':time.perf_counter()-started})
                            print('Written',route,sid,arm['id'],flush=True)
                    except Exception as error:
                        a.atomic_json(root/route/sid/f'failure_{channel:+d}.json',{'type':type(error).__name__,'message':str(error)[:800]});m.clear()
    finally:rt.close()

def angle_file(angle):return f'read_{angle:+06.1f}.json'

def evaluation_path(root,route,sid,arm):
    return root/('shared_null' if arm['channel'] is None else route)/sid/arm['id']/'evaluation.json'

def evaluate(root,cfg,identity,synthetic=False):
    if all(evaluation_path(root,r,s['id'],arm).exists() for r in ROUTES for s in identity['sources'] for arm in b.arms()):return
    if not any((root/'sources'/s['id']/'decoded_unmarked.png').exists() for s in identity['sources']):
        raise FileNotFoundError('No saved images; write must complete before reading')
    rt=(m.ToyRuntime if synthetic else m.Runtime)(cfg);bank=ExtendedReader(cfg,rt.device)
    try:
        for source in identity['sources']:
            sid=source['id']
            for route in ROUTES:
                for arm in b.arms():
                    path=image_path(root,route,sid,arm);out=evaluation_path(root,route,sid,arm)
                    if out.exists() or not written(root,route,sid,arm):continue
                    rows=[]
                    with Image.open(path) as im:image=im.convert('RGB')
                    for angle in cfg['angles']:
                        cache=out.parent/angle_file(angle)
                        if cache.exists():rows.append(a.read(cache));continue
                        started=time.perf_counter()
                        try:
                            scores=m.finite_scores(m.read_rgb(rt,b.attack(image,angle),bank))
                            if len(scores)!=163:raise ValueError('Reader score count mismatch')
                            row={'angle':angle,'status':'completed','scores':scores,'read_seconds':time.perf_counter()-started}
                        except Exception as error:
                            row={'angle':angle,'status':'failed','type':type(error).__name__,'message':str(error)[:600]};m.clear()
                        a.atomic_json(cache,row);rows.append(row)
                    a.atomic_json(out,{'source_id':sid,'arm':arm,'rows':rows,'source_image_sha':a.sha(path),
                        'status':'completed' if all(x['status']=='completed' for x in rows) else 'incomplete'})
                    print('Read',route,sid,arm['id'],flush=True)
    finally:rt.close()

def ranks(scores,idx):return {g:1+sum(scores[j]>=scores[idx] for j in indices if j!=idx) for g,indices in GROUPS.items()}

def curve_metrics(good,idx,label,angles):
    points=[(x,good[x][idx]) for x in angles if x in good]
    peaks,correct=core.peak(points,label)
    complete=len(points)==len(angles)
    return {'complete':complete,'peak_angles':peaks,'peak_correct':bool(complete and correct),
        'peak_exact':bool(complete and peaks==[label])}

def summarize(root,cfg,identity):
    summary=[];curves=[];readout=[];offset_rows=[];quality_rows=[];n=len(identity['sources'])
    for route in ROUTES:
        missing=[];complete=0;null=[];qualities=[];local_curves=[]
        for source in identity['sources']:
            sid=source['id']
            for arm in b.arms():
                path=evaluation_path(root,route,sid,arm)
                rows=a.read(path)['rows'] if path.exists() else []
                good={r['angle']:r['scores'] for r in rows if r['status']=='completed'}
                complete+=len(good);missing.extend({'source':sid,'arm':arm['id'],'angle':x} for x in cfg['angles'] if x not in good)
                for angle,sc in good.items():
                    for idx,channel in enumerate(core.CHANNELS):
                        readout.append({'route':route,'source':sid,'arm':arm['id'],'angle':angle,'identity':channel,'score':sc[idx],
                            **{'rank'+k:v for k,v in ranks(sc,idx).items()}})
                if arm['channel'] is None:
                    null.extend({'angle':x,'scores':sc} for x,sc in good.items());continue
                emb=root/route/sid/arm['id']/'embedding.json'
                if emb.exists():
                    rec=a.read(emb);q={'route':route,'source':sid,'arm':arm['id'],'relative_l2_actual':rec['relative_l2_actual'],**rec['quality']}
                    qualities.append(q);quality_rows.append(q)
                idx=core.CHANNELS.index(arm['channel']);label=-arm['pre_angle']
                target=ranks(good[label],idx) if label in good else None
                row={'route':route,'source':sid,'arm':arm['id'],'label':label,'target_ranks':target,
                    'coarse':curve_metrics(good,idx,label,cfg['coarse_angles']),'dense':curve_metrics(good,idx,label,cfg['angles'])}
                curves.append(row);local_curves.append(row)
                scope='nonzero_prerotated' if arm['role']=='prerotated' else ('zero' if arm['channel']==0 else 'upright_nonzero')
                for offset in cfg['replication']['offsets']:
                    sc=good.get(label+offset)
                    offset_rows.append({'route':route,'source':sid,'arm':arm['id'],'scope':scope,'offset':offset,'angle':label+offset,
                        'available':sc is not None,'score':None if sc is None else sc[idx],
                        **{'rank'+g:None if sc is None else ranks(sc,idx)[g] for g in GROUPS},
                        **{'margin'+g:None if sc is None else sc[idx]-max(sc[j] for j in indices if j!=idx) for g,indices in GROUPS.items()}})
        nonzero=[r for r in local_curves if r['arm'].startswith('prerotated')]
        result={'route':route,'planned_sources':n,'planned_conditions':n*6*len(cfg['angles']),'completed_conditions':complete,
            'missing_conditions':missing,'status':'completed' if not missing else ('not_executed' if complete==0 else 'incomplete'),
            'planned_nonzero_curves':n*2,'metrics':{},'controls':{},'unmarked':{},'quality':{}}
        for grid in ('coarse','dense'):
            result['metrics'][grid]={'complete_curves':sum(x[grid]['complete'] for x in nonzero),
                'peak_correct':sum(x[grid]['peak_correct'] for x in nonzero) if complete else None,
                'peak_exact':sum(x[grid]['peak_exact'] for x in nonzero) if complete else None,
                **{'rank_first_'+g:sum(x['target_ranks'] is not None and x['target_ranks'][g]==1 for x in nonzero) if complete else None for g in GROUPS},
                **{'joint_peak_rank'+g:sum(x[grid]['peak_correct'] and x['target_ranks'] is not None and x['target_ranks'][g]==1 for x in nonzero) if complete else None for g in GROUPS}}
        for name,prefix in [('zero','zero'),('upright_nonzero','upright')]:
            group=[x for x in local_curves if x['arm'].startswith(prefix)]
            result['controls'][name]={'planned':n if name=='zero' else n*2,'dense_peak_correct':sum(x['dense']['peak_correct'] for x in group) if complete else None,
                'rank3_first':sum(x['target_ranks'] is not None and x['target_ranks']['3']==1 for x in group) if complete else None}
        for grid,angles in [('coarse',cfg['coarse_angles']),('dense',cfg['angles'])]:
            values=[v['scores'] for v in null if v['angle'] in angles]
            result['unmarked'][grid]={'planned':n*len(angles),'completed':len(values),
                'beats_old32':sum(max(v[:3])>max(v[3:35]) for v in values) if values else None,
                'beats_new128':sum(max(v[:3])>max(v[35:]) for v in values) if values else None,
                'beats_all160':sum(max(v[:3])>max(v[3:]) for v in values) if values else None,
                'max_candidate_median':float(np.median([max(v[:3]) for v in values])) if values else None}
        result['quality']={'planned':n*5,'completed':len(qualities),'screen_pass':sum((q['psnr_db'] is None or q['psnr_db']>=38) and (q['patch_psnr_db'] is None or q['patch_psnr_db']>=32) for q in qualities) if qualities else None,
            'identical_rgb':sum(q['identical_rgb'] for q in qualities),
            'budget_max':max((q['relative_l2_actual'] for q in qualities),default=None)}
        for key in ('psnr_db','patch_psnr_db'):
            values=[q[key] for q in qualities if q[key] is not None]
            result['quality'][key]={'mean':float(np.mean(values)) if values else None,'min':min(values,default=None)}
        summary.append(result)
    offsets=[]
    for route in ROUTES:
        for scope in ('nonzero_prerotated','zero','upright_nonzero'):
            for delta in cfg['replication']['offsets']:
                rows=[x for x in offset_rows if x['route']==route and x['scope']==scope and x['offset']==delta];good=[x for x in rows if x['available']]
                offsets.append({'route':route,'scope':scope,'offset':delta,'planned':n if scope=='zero' else n*2,'completed':len(good),
                    **{'rank'+g+'_first':sum(x['rank'+g]==1 for x in good) if good else None for g in GROUPS},
                    'median_score':float(np.median([x['score'] for x in good])) if good else None,
                    'median_margin163':float(np.median([x['margin163'] for x in good])) if good else None})
    gaps=[];updates=0;optseconds=0
    for path in (root/'W').glob('*/optimization_*/optimization.json'):
        r=a.read(path);updates+=r['completed_updates'];optseconds+=r['optimization_seconds_this_call']
        if r['missing_update_indices']:gaps.append({'path':str(path.relative_to(root)),'missing':r['missing_update_indices']})
    output={'mode':identity['mode'],'stage':identity['stage'],'routes':summary,'offset_comparison':offsets,
        'planned_sources':n,'completed_source_caches':sum((root/'sources'/s['id']/'cache.pt').exists() for s in identity['sources']),
        'planned_unique_images':n*11,'planned_unique_conditions':n*11*len(cfg['angles']),
        'null_shared_between_routes':True,'planned_W_updates':n*3*cfg['W']['updates'],'completed_W_updates':updates,'W_update_gaps':gaps,
        'W_optimization_seconds_recorded':optseconds,'threshold_status':'none_not_calibrated; null ranks are not FPR',
        'scientific_status':'independent_source_replication_not_established','automatic_expansion':False}
    a.atomic_json(root/'summary.json',output);a.atomic_json(root/'curves.json',curves)
    b.write_csv(root/'readout.csv',readout);b.write_csv(root/'offset_readout.csv',offset_rows)
    b.write_csv(root/'offset_comparison.csv',offsets);b.write_csv(root/'quality.csv',quality_rows)
    flat=[{'route':r['route'],'status':r['status'],'completed_conditions':r['completed_conditions'],'planned_conditions':r['planned_conditions'],
        **{g+'_'+k:v for g,x in r['metrics'].items() for k,v in x.items()},'quality_screen_pass':r['quality']['screen_pass']} for r in summary]
    b.write_csv(root/'comparison.csv',flat)
    plot(root,offsets)
    print(json.dumps({'root':str(root),'routes':flat,'completed_W_updates':updates,'planned_W_updates':output['planned_W_updates']},indent=2),flush=True)
    return output

def plot(root,offsets):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
    for ax,g in zip(axes,('35','163')):
        for route,style in [('original','o--'),('W','s-')]:
            rows=[r for r in offsets if r['route']==route and r['scope']=='nonzero_prerotated']
            ax.plot([r['offset'] for r in rows],[r['rank'+g+'_first']/r['planned'] if r['completed']==r['planned'] else np.nan for r in rows],style,label=route)
        ax.set_title('Identity first among '+g);ax.set_xlabel('Offset from channel label (degrees)');ax.set_ylim(-.03,1.03);ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel('Fraction / fixed nonzero source-channel count')
    fig.suptitle('Direction tolerance; incomplete groups left blank; not calibrated detection')
    fig.tight_layout();fig.savefig(root/'offset_comparison.png',dpi=140);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','write','read','report'));p.add_argument('--base',type=Path,required=True);p.add_argument('--synthetic',action='store_true');args=p.parse_args()
    root,cfg,identity=initialize(args.base,args.synthetic);started=time.time();error=None
    a.atomic_json(root/'execution'/(args.stage+'_started.json'),{'stage':args.stage,'started':started,'pid':os.getpid()})
    try:
        if args.stage=='prepare':m.prepare_sources(cfg,identity['sources'],root,a.atomic_json,args.synthetic)
        elif args.stage=='write':write_sources(root,cfg,identity,args.synthetic)
        elif args.stage=='read':evaluate(root,cfg,identity,args.synthetic)
    except Exception as exc:error={'type':type(exc).__name__,'message':str(exc)[:1000]};traceback.print_exc()
    finally:
        with (root/'execution'/'attempts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'stage':args.stage,'started':started,'seconds':time.time()-started,'error':error,
            'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0})+'\n')
        summarize(root,cfg,identity)
    if error:raise SystemExit(1)

if __name__=='__main__':main()
