"""Saved-RGB phase-grid comparison; frozen writers and reference refinement."""
import argparse,importlib.metadata,json,math,platform,time,traceback
from pathlib import Path
import phase_bootstrap
import torch
from common import a,b,m,f,core,loop
import geometry as geo
import run_coordinate as old
from assets import Assets,MASTER,WRONG_MASTER
from readers import TracedDetector,JointReferenceDetector,synchronize
from phase_reader import PhaseScanner,typed_replay,PHASES
HERE=Path(__file__).resolve().parent
STAGE='saved_RGB_fixed_2px_phase_blind_acquisition_v1'
SOURCE='/content/drive/MyDrive/CEG-WM/angle-sync-blind-coordinate-v1/runs/26ab62de3183517a44f6'
PREVIOUS='/content/drive/MyDrive/CEG-WM/angle-sync-coordinate-check-v1/runs/db97b70fff3b775776f2'

def result_path(root,case):
    v,x,arm,p,key=case
    return root/'readout'/v/x['source']/arm/p['id']/key/'result.json'

def manifests(source,previous):
    images={old.image_path(source,v,x['source'],arm) for v,x,arm,p,key in old.cases()}
    return {'images':{str(p.relative_to(source)):a.sha(p) if p.exists() else None for p in sorted(images|{source/'run.json',source/'summary.json'})},
        'previous':{str(p.relative_to(previous)):a.sha(p) if p.exists() else None for p in sorted({result_path(previous,c) for c in old.cases()}|{previous/'run.json',previous/'summary.json'})}}

def initialize(base,source,previous,synthetic):
    for path in (source,previous):
        if base.resolve().is_relative_to(path.resolve()) or path.resolve().is_relative_to(base.resolve()):raise ValueError('Output overlaps input')
    identity={'stage':STAGE,'mode':'synthetic_engineering_only' if synthetic else 'sd35_saved_RGB','source':str(source),'previous':str(previous),
        'input_manifest':manifests(source,previous),'frozen':a.read(HERE/'phase_frozen_identity.json'),'model_config':f.configuration(),
        'code':{name:a.sha(HERE/name) for name in ('phase_bootstrap.py','phase_reader.py','run_phase.py')},
        'phases':PHASES,'top_k':2,'refinement':'same JointReferenceDetector for both readers',
        'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none','python':platform.python_version(),
        'versions':{n:importlib.metadata.version(n) for n in ('torch','diffusers','numpy','Pillow')},'replay_atol':1e-5}
    root=base/'runs'/a.digest(identity)[:20];root.mkdir(parents=True,exist_ok=True)
    a.atomic_json(root/'run.json',identity);a.atomic_json(base/'latest_run.json',{'root':str(root)})
    torch.set_num_threads(2 if synthetic else 4)
    return root,identity

def inspect_inputs(root,source,previous,identity,synthetic):
    src=a.read(source/'run.json');prev=a.read(previous/'run.json');summary=a.read(previous/'summary.json')
    if src['mode']!=('synthetic_engineering_only' if synthetic else 'sd35_real'):raise ValueError('Image source mode mismatch')
    if prev['mode']!=('synthetic_engineering_only' if synthetic else 'sd35_saved_RGB'):raise ValueError('Previous mode mismatch')
    if src['stage']!='blind_coordinate_ABC_vs_AB_reference_v1' or prev['stage']!='saved_RGB_crop_acquisition_joint_reference_check_v1':raise ValueError('Stage mismatch')
    if src['design']!=old.design() or src['model_config']!=f.configuration():raise ValueError('Source method mismatch')
    if src['code']!=a.read(HERE/'frozen_payload_identity.json')['python_sha256']:raise ValueError('Original writer code mismatch')
    if prev['code']!=identity['frozen']['previous_reader_code']:raise ValueError('Previous reader code mismatch')
    if summary['status']!='completed' or summary['completed_conditions']!=240:raise ValueError('Previous run incomplete')
    for name,h in identity['input_manifest']['images'].items():
        if h is None or prev['source_files'].get(name)!=h:raise ValueError('Image input changed since previous run: '+name)
    if any(h is None for h in identity['input_manifest']['previous'].values()):raise ValueError('Missing prior results')
    a.atomic_json(root/'inputs.json',{'ready':True,'images':40,'previous_conditions':240,'private_latent_cache_used':False})

@torch.no_grad()
def read_images(root,source,previous,synthetic):
    pending=[c for c in old.cases() if not result_path(root,c).exists()]
    if not pending:return
    rt=(m.ToyRuntime if synthetic else m.Runtime)(f.configuration(),transformer=False)
    banks={(v,k):Assets(rt.device,v,MASTER if k=='main' else WRONG_MASTER) for v in old.VARIANTS for k in ('main','wrong')}
    try:
        for case in pending:
            variant,x,arm,pose,key=case;record={'variant':variant,'source':x['source'],'arm':arm,'pose_id':pose['id'],'detector_key':key}
            try:
                path=old.image_path(source,variant,x['source'],arm)
                with loop.Image.open(path) as image:rgb=core.from_image(image,rt.device)
                observed=core.quantize_ste(geo.attack(rgb,pose['angle'],pose['crop']));assets=banks[(variant,key)]
                synchronize();start=time.perf_counter()
                # Both scans derive from observed RGB alone. Zero phase is shared, not re-encoded.
                tracer=TracedDetector(rt,assets);tracer.encodes=0
                base_scan=tracer.scan(observed)
                baseline=JointReferenceDetector(rt,assets,base_scan).detect(observed)
                baseline['standalone_cost']={'vae_encodes':baseline['cost']['vae_encodes']+len(assets.scan_angles),
                    'seconds':baseline['cost']['seconds']+tracer.scan_seconds}
                phase_scan=PhaseScanner(rt,assets).scan(observed,tracer.candidates)
                phase=JointReferenceDetector(rt,assets,(phase_scan['proposals'],phase_scan['raw_candidate_count'])).detect(observed)
                phase['standalone_cost']={'vae_encodes':phase['cost']['vae_encodes']+phase_scan['incremental_cost']['vae_encodes']+len(assets.scan_angles),
                    'seconds':phase['cost']['seconds']+phase_scan['incremental_cost']['seconds']+tracer.scan_seconds}
                synchronize();elapsed=time.perf_counter()-start
                # Only evaluation below receives the selected embedding identity or true attack.
                record.update(status='completed',baseline=baseline,phase=phase,phase_scan=phase_scan,
                    baseline_assessment=old.assess(baseline,x,pose,variant),phase_assessment=old.assess(phase,x,pose,variant),
                    replay=typed_replay(baseline,a.read(result_path(previous,case))['joint']),input_sha=a.sha(path),
                    actual_pair_cost={'seconds':elapsed,'vae_encodes':tracer.encodes+baseline['cost']['vae_encodes']+
                        phase_scan['incremental_cost']['vae_encodes']+phase['cost']['vae_encodes']})
                del tracer
            except Exception as exc:record.update(status='failed',message=str(exc)[:1000]);traceback.print_exc();m.clear()
            a.atomic_json(result_path(root,case),record)
            print(variant,x['source'],arm,pose['id'],key,record['status'],flush=True)
    finally:rt.close()

def report(root,source,previous,identity):
    rows=[];replays=[];phase_counts=[]
    for case in old.cases():
        v,x,arm,p,key=case;path=result_path(root,case);value=a.read(path) if path.exists() else {'status':'missing'}
        row={'variant':v,'source':x['source'],'arm':arm,'pose_id':p['id'],'detector_key':key,'status':value['status']}
        if value['status']=='completed':
            replays.append(value['replay'])
            for reader in ('baseline','phase'):
                r=value[reader];assessment=value[reader+'_assessment'];content=r['content'] or {};pose=r['pose'] or {}
                row.update({reader+'_'+k:vv for k,vv in {'content_accept':r['content_accept'],'joint_pass':assessment['joint_chain_success'],
                    'proposal_coverage':assessment['proposal_pose_coverage'],'status':r['status'],'site_correct':assessment['site_correct'],
                    'channel_correct':assessment['channel_correct'],'angle':pose.get('angle'),'angle_error':assessment.get('angle_error'),
                    'origin_error_px':assessment.get('origin_error_px'),'marker_error_px':assessment.get('marker_error_px'),
                    'content_rank':content.get('rank'),'content_margin':content.get('margin'),
                    'encodes':r['standalone_cost']['vae_encodes'],'seconds':r['standalone_cost']['seconds']}.items()})
            row.update({k:value['replay'][k] for k in ('content_accept_equal','selection_status_equal','selected_pose_equal',
                'max_score_field_change','max_coordinate_field_change_px','max_angle_field_change_deg','same_pose_selected_score_max_abs_error')})
            row.update(actual_pair_seconds=value['actual_pair_cost']['seconds'],actual_pair_encodes=value['actual_pair_cost']['vae_encodes'])
            phase_counts.extend({**{k:row[k] for k in ('variant','source','arm','pose_id','detector_key')},**r} for r in value['phase_scan']['phase_counts'])
        else:row['message']=value.get('message')
        rows.append(row)
    groups=[]
    for v in old.VARIANTS:
        for arm in old.ARMS:
            for key in ('main','wrong'):
                rr=[r for r in rows if r['variant']==v and r['arm']==arm and r['detector_key']==key and r['status']=='completed']
                groups.append({'variant':v,'arm':arm,'detector_key':key,'planned':12,'completed':len(rr),
                    **{reader+'_'+metric:sum(r[reader+'_'+metric] for r in rr) for reader in ('baseline','phase') for metric in ('content_accept','joint_pass','proposal_coverage')},
                    'new_accepts':sum(r['phase_content_accept'] and not r['baseline_content_accept'] for r in rr),
                    'lost_accepts':sum(r['baseline_content_accept'] and not r['phase_content_accept'] for r in rr),
                    **{reader+'_mean_'+metric:sum(r[reader+'_'+metric] for r in rr)/len(rr) if rr else None for reader in ('baseline','phase') for metric in ('encodes','seconds')}})
    changed=[]
    for label,parent in (('images',source),('previous',previous)):
        changed.extend(label+'/'+n for n,h in identity['input_manifest'][label].items() if (a.sha(parent/n) if (parent/n).exists() else None)!=h)
    complete=sum(r['status']=='completed' for r in rows)
    replay={'all_fields_within_tolerance':len(replays)==240 and all(r['all_fields_within_tolerance'] for r in replays),
        **{k:len(replays)==240 and all(r[k] for r in replays) for k in ('content_accept_equal','selection_status_equal','selected_pose_equal')},
        **{k:max((r[k] for r in replays if r[k] is not None),default=None) for k in ('max_score_field_change','max_coordinate_field_change_px',
            'max_angle_field_change_deg','max_discrete_field_change','same_pose_selected_score_max_abs_error')},
        'atol':1e-5,'mixed_unit_maximum_removed':True}
    summary={'stage':STAGE,'mode':identity['mode'],'status':'completed' if complete==240 and not changed else 'incomplete',
        'planned_conditions':240,'completed_conditions':complete,'comparison':groups,'replay':replay,
        'missing_or_failed':[r for r in rows if r['status']!='completed'],'source_integrity':{'unchanged':not changed,'changed_paths':changed},
        'fixed_public_sampling_phases':PHASES,'coarse_candidates_kept':2,'refinement_identical_across_readers':True,
        'newly_generated_images':0,'optimization_updates':0,'loaded_models':['VAE encoder only'],
        'quality_scope':'same saved RGB; no new naturalness claim','threshold_status':'strict ranks unchanged; larger blind search is not calibrated FPR',
        'scientific_status':'development_diagnostic_only','automatic_expansion':False}
    a.atomic_json(root/'summary.json',summary)
    for name,data in (('paired_readout.csv',rows),('comparison.csv',groups),('scan_phase_counts.csv',phase_counts)):
        fields=list(dict.fromkeys(k for r in data for k in r));b.write_csv(root/name,[{k:r.get(k) for k in fields} for r in data])
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('inspect','read','report'));p.add_argument('--base',type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path(SOURCE));p.add_argument('--previous',type=Path,default=Path(PREVIOUS));p.add_argument('--synthetic',action='store_true')
    args=p.parse_args();root,identity=initialize(args.base,args.source,args.previous,args.synthetic);start=time.perf_counter();error=None
    try:
        if args.stage=='inspect':inspect_inputs(root,args.source,args.previous,identity,args.synthetic)
        elif args.stage=='read':
            if not a.read(root/'inputs.json')['ready']:raise ValueError('Inputs not ready')
            read_images(root,args.source,args.previous,args.synthetic)
    except Exception as exc:error={'type':type(exc).__name__,'message':str(exc)[:1000]};traceback.print_exc()
    finally:
        with (root/'execution.jsonl').open('a') as log:log.write(json.dumps({'stage':args.stage,'seconds':time.perf_counter()-start,'error':error})+'\n')
        s=report(root,args.source,args.previous,identity);print(json.dumps({k:v for k,v in s.items() if k not in ('comparison','missing_or_failed')},indent=2))
    if error:raise SystemExit(1)

if __name__=='__main__':main()
