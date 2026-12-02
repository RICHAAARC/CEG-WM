"""Read-only saved-RGB audit. No writer, optimizer or generation entry point."""
import argparse,importlib.metadata,json,math,platform,time,traceback
from pathlib import Path
import bootstrap
import torch
from common import a,b,m,f,core,loop
import geometry as geo
from assets import Assets,MASTER,WRONG_MASTER
import run_coordinate as old
from readers import TracedDetector,JointReferenceDetector,crop_geometry,acquisition_audit,synchronize
HERE=Path(__file__).resolve().parent
DEFAULT_SOURCE='/content/drive/MyDrive/CEG-WM/angle-sync-blind-coordinate-v1/runs/26ab62de3183517a44f6'
STAGE='saved_RGB_crop_acquisition_joint_reference_check_v1'

def path_for(root,case):
    v,assignment,arm,pose,key=case
    return root/'readout'/v/assignment['source']/arm/pose['id']/key/'result.json'

def source_paths(source):
    paths={source/'run.json',source/'summary.json'}
    for case in old.cases():
        v,x,arm,pose,key=case;paths.add(old.image_path(source,v,x['source'],arm));paths.add(path_for(source,case))
    return sorted(paths)

def initialize(base,source,synthetic):
    if base.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(base.resolve()):raise ValueError('Output overlaps source')
    manifest={str(p.relative_to(source)):a.sha(p) if p.exists() else None for p in source_paths(source)}
    identity={'stage':STAGE,'mode':'synthetic_engineering_only' if synthetic else 'sd35_saved_RGB',
        'source_run':str(source),'source_files':manifest,'model_config':f.configuration(),
        'code':{name:a.sha(HERE/name) for name in ('run_check.py','readers.py','bootstrap.py')},
        'frozen_payload':a.read(HERE/'frozen_payload_identity.json'),
        'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none','python':platform.python_version(),
        'versions':{n:importlib.metadata.version(n) for n in ('torch','diffusers','numpy','Pillow')},
        'search':'same top2; every angle gets same 25-point xy polish before reference-only angle selection',
        'baseline_replay_atol':1e-5,'planned_cases':240,'crop_and_phase_probe_cases':24}
    root=base/'runs'/a.digest(identity)[:20];root.mkdir(parents=True,exist_ok=True)
    a.atomic_json(root/'run.json',identity);a.atomic_json(base/'latest_run.json',{'root':str(root)})
    torch.set_num_threads(2 if synthetic else 4)
    return root,identity

def inspect_source(root,source,identity,synthetic):
    r=a.read(source/'run.json');s=a.read(source/'summary.json')
    if r['stage']!='blind_coordinate_ABC_vs_AB_reference_v1':raise ValueError('Wrong source stage')
    if r['mode']!=('synthetic_engineering_only' if synthetic else 'sd35_real'):raise ValueError('Source mode mismatch')
    if r['design']!=old.design() or r['model_config']!=f.configuration():raise ValueError('Source design/model mismatch')
    frozen=a.read(HERE/'frozen_payload_identity.json')['python_sha256']
    if r['code']!=frozen:raise ValueError('Source Python payload mismatch')
    if s['status']!='completed' or s['completed_detector_runs']!=240:raise ValueError('Source incomplete')
    missing=[n for n,h in identity['source_files'].items() if h is None]
    if missing:raise ValueError('Missing inputs: '+str(missing[:4]))
    rows=[{'source':x['source'],'pose_id':p['id'],**crop_geometry(x,p)} for x in old.assignments() for p in old.design()['poses']]
    a.atomic_json(root/'crop_geometry.json',{'scope':'CPU coordinate/support audit only','cases':rows})
    a.atomic_json(root/'inputs.json',{'ready':True,'protected_files':len(identity['source_files']),'source_read_only':True})

def replay_compare(current,previous,atol=1e-5):
    errors=[];numeric=[]
    def compare(x,y,path):
        if isinstance(x,dict) and isinstance(y,dict):
            if x.keys()!=y.keys():errors.append(path+':keys');return
            for k in x:compare(x[k],y[k],path+'/'+k)
        elif isinstance(x,list) and isinstance(y,list):
            if len(x)!=len(y):errors.append(path+':length');return
            for i,(xx,yy) in enumerate(zip(x,y)):compare(xx,yy,path+'/'+str(i))
        elif isinstance(x,(float,int)) and not isinstance(x,bool) and isinstance(y,(float,int)) and not isinstance(y,bool):
            diff=abs(x-y);numeric.append(diff)
            if not math.isfinite(diff) or diff>atol:errors.append(path)
        elif x!=y:errors.append(path)
    for key in ('status','pose','reference','content','content_accept','proposals','raw_candidate_count','refinements'):
        compare(current[key],previous[key],key)
    return {'pass':not errors,'max_abs_error':max(numeric,default=0),'mismatched_fields':errors[:20],
            'decision_equal':current['status']==previous['status'] and current['content_accept']==previous['content_accept']}

@torch.no_grad()
def read_saved(root,source,synthetic):
    pending=[c for c in old.cases() if not path_for(root,c).exists()]
    if not pending:return
    rt=(m.ToyRuntime if synthetic else m.Runtime)(f.configuration(),transformer=False)
    banks={(v,k):Assets(rt.device,v,MASTER if k=='main' else WRONG_MASTER) for v in old.VARIANTS for k in ('main','wrong')}
    try:
        for case in pending:
            v,assignment,arm,pose,key=case;record={'variant':v,'source':assignment['source'],'arm':arm,'pose_id':pose['id'],'detector_key':key}
            try:
                ip=old.image_path(source,v,assignment['source'],arm)
                with loop.Image.open(ip) as im:rgb=core.from_image(im,rt.device)
                observed=core.quantize_ste(geo.attack(rgb,pose['angle'],pose['crop']))
                assets=banks[(v,key)];baseline=TracedDetector(rt,assets);base=baseline.detect(observed)
                joint_reader=JointReferenceDetector(rt,assets,(base['proposals'],base['raw_candidate_count']))
                joint=joint_reader.detect(observed)
                joint['standalone_cost']={'vae_encodes':joint['cost']['vae_encodes']+len(assets.scan_angles),
                    'seconds':joint['cost']['seconds']+baseline.scan_seconds,'shared_scan_reused':True}
                # All truth-labelled diagnostics begin only after both blind decisions.
                synchronize();diagnostic_start=time.perf_counter();probe=arm=='combined' and key=='main'
                acquisition=acquisition_audit(baseline,observed,assignment,pose,probe)
                crop_probe=None
                if probe:
                    uncut_pose={**pose,'crop':[0,0,512,512]}
                    uncut=core.quantize_ste(geo.attack(rgb,pose['angle'],uncut_pose['crop']))
                    crop_probe={'uncropped':old.diagnostic(assets,rt,uncut,assignment,uncut_pose),
                                'cropped':old.diagnostic(assets,rt,observed,assignment,pose),
                                'scope':'known pose/identity only; not blind detection evidence'}
                synchronize()
                record.update(status='completed',baseline=base,joint=joint,acquisition=acquisition,crop_probe=crop_probe,
                    baseline_assessment=old.assess(base,assignment,pose,v),joint_assessment=old.assess(joint,assignment,pose,v),
                    replay=replay_compare(base,a.read(path_for(source,case))['blind']),
                    diagnostic_cost={'vae_encodes':5 if probe else 0,'seconds':time.perf_counter()-diagnostic_start},input_sha=a.sha(ip))
                del baseline,joint_reader
            except Exception as exc:
                record.update(status='failed',message=str(exc)[:1000]);traceback.print_exc();m.clear()
            a.atomic_json(path_for(root,case),record)
            print(v,assignment['source'],arm,pose['id'],key,record['status'],flush=True)
    finally:rt.close()

def report(root,source,identity):
    rows=[];diagnostics=[];probes=[];replays=[]
    for case in old.cases():
        v,x,arm,p,key=case;path=path_for(root,case)
        rec=a.read(path) if path.exists() else {'status':'missing'}
        row={'variant':v,'source':x['source'],'arm':arm,'pose_id':p['id'],'detector_key':key,'status':rec['status']}
        if rec['status']=='completed':
            replays.append(rec['replay'])
            for route in ('baseline','joint'):
                result=rec[route];assessment=rec[route+'_assessment'];content=result['content'] or {};pose=result['pose'] or {}
                cost=result.get('standalone_cost',result['cost'])
                row.update({route+'_'+k:value for k,value in {'content_pass':result['content_accept'],'joint_pass':assessment['joint_chain_success'],
                    'status':result['status'],'angle':pose.get('angle'),'angle_error':assessment.get('angle_error'),
                    'origin_error_px':assessment.get('origin_error_px'),'marker_error_px':assessment.get('marker_error_px'),
                    'content_rank':content.get('rank'),'content_margin':content.get('margin'),'encodes':cost['vae_encodes'],'seconds':cost['seconds']}.items()})
            ac=rec['acquisition'];diagnostics.append({**{k:row[k] for k in ('variant','source','arm','pose_id','detector_key')},
                'top2_coverage':ac['top2_coverage'],'top8_coverage':ac['top8_coverage'],'raw_rank':ac['raw_matching_rank'],'nms_rank':ac['nms_matching_rank'],
                'grid_distance_px':ac['nearest_grid_distance_px'],'grid_rank':ac['nearest_grid']['rank'],'grid_margin':ac['nearest_grid']['margin'],
                'phase_aligned_rank':ac.get('truth_phase_aligned',{}).get('rank'),'phase_aligned_margin':ac.get('truth_phase_aligned',{}).get('margin')})
            if rec['crop_probe']:
                for target in ('marker','reference','content'):
                    before=rec['crop_probe']['uncropped'][target];after=rec['crop_probe']['cropped'][target]
                    probes.append({'variant':v,'source':x['source'],'pose_id':p['id'],'target':target,
                        'uncropped_rank':before['rank'],'cropped_rank':after['rank'],'uncropped_margin':before['margin'],'cropped_margin':after['margin'],
                        'rank_pass_lost':before['pass'] and not after['pass']})
        else:row['message']=rec.get('message')
        rows.append(row)
    groups=[]
    for v in old.VARIANTS:
        for arm in old.ARMS:
            for key in ('main','wrong'):
                group=[r for r in rows if r['variant']==v and r['arm']==arm and r['detector_key']==key and r['status']=='completed']
                groups.append({'variant':v,'arm':arm,'detector_key':key,'planned':12,'completed':len(group),
                    **{route+'_'+metric:sum(r[route+'_'+metric] for r in group) for route in ('baseline','joint') for metric in ('content_pass','joint_pass')},
                    'content_gains':sum(r['joint_content_pass'] and not r['baseline_content_pass'] for r in group),
                    'content_losses':sum(r['baseline_content_pass'] and not r['joint_content_pass'] for r in group),
                    **{route+'_mean_'+metric:sum(r[route+'_'+metric] for r in group)/len(group) if group else None for route in ('baseline','joint') for metric in ('encodes','seconds')}})
    changed=[n for n,h in identity['source_files'].items() if (a.sha(source/n) if (source/n).exists() else None)!=h]
    completed=sum(r['status']=='completed' for r in rows)
    summary={'stage':STAGE,'mode':identity['mode'],'status':'completed' if completed==240 and not changed else 'incomplete',
        'planned_conditions':240,'completed_conditions':completed,'comparison':groups,'missing_or_failed':[r for r in rows if r['status']!='completed'],
        'source_integrity':{'unchanged':not changed,'changed_paths':changed},'baseline_replay_pass':len(replays)==240 and all(x['pass'] for x in replays),
        'baseline_decisions_equal':len(replays)==240 and all(x['decision_equal'] for x in replays),'baseline_max_abs_error':max((x['max_abs_error'] for x in replays),default=None),
        'planned_crop_and_phase_probes':24,'completed_crop_and_phase_probes':len(probes)//3,
        'newly_generated_images':0,'optimization_updates':0,'loaded_models':['VAE encoder only'],
        'threshold_status':'unchanged strict ranks; no calibrated FPR','scientific_status':'development_diagnostic_only',
        'quality_scope':'source RGB unchanged; no new naturalness claim','automatic_expansion':False}
    a.atomic_json(root/'summary.json',summary)
    for name,data in (('paired_readout.csv',rows),('comparison.csv',groups),('acquisition.csv',diagnostics),('crop_readability.csv',probes)):
        keys=list(dict.fromkeys(k for r in data for k in r));b.write_csv(root/name,[{k:r.get(k) for k in keys} for r in data])
    return summary

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('inspect','read','report'))
    parser.add_argument('--source',type=Path,default=Path(DEFAULT_SOURCE));parser.add_argument('--base',type=Path,required=True);parser.add_argument('--synthetic',action='store_true')
    args=parser.parse_args();root,identity=initialize(args.base,args.source,args.synthetic);start=time.perf_counter();error=None
    try:
        if args.stage=='inspect':inspect_source(root,args.source,identity,args.synthetic)
        elif args.stage=='read':
            if not a.read(root/'inputs.json')['ready']:raise ValueError('Inputs not ready')
            read_saved(root,args.source,args.synthetic)
    except Exception as exc:error={'type':type(exc).__name__,'message':str(exc)[:1000]};traceback.print_exc()
    finally:
        with (root/'execution.jsonl').open('a') as log:log.write(json.dumps({'stage':args.stage,'seconds':time.perf_counter()-start,'error':error})+'\n')
        summary=report(root,args.source,identity);print(json.dumps({k:v for k,v in summary.items() if k not in ('comparison','missing_or_failed')},indent=2))
    if error:raise SystemExit(1)

if __name__=='__main__':main()
