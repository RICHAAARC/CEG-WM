"""Finite unknown-position / unknown-angle ABC versus AB-reference experiment."""
import argparse,importlib.metadata,json,math,os,platform,time,traceback,types,importlib.util
from pathlib import Path
import torch
from torch.nn import functional as F
from common import f,a,b,m,core,j,loop
import geometry as geo
from assets import Assets,MASTER,WRONG_MASTER,information
from blind import Detector
from source_runtime import SourceDtypeRuntime

HERE=Path(__file__).resolve().parent
VARIANTS=('ABC','AB_reference')
ARMS=('marker_only','reference_only','content_only','combined','unmarked')


def design():return a.read(HERE/'coordinate_config.json')
def assignments():return design()['assignments']
def image_path(root,variant,sid,arm):return root/variant/'images'/sid/arm/'image.png'
def output_path(root,variant,sid,arm,pose,key_id):return root/'readout'/variant/sid/arm/pose/key_id/'result.json'


def make_fields(parameters,z,assets,assignment):
    channel=assignment['channel'] if assets.variant=='ABC' else 0
    window=geo.support(z.device)
    units=[core.unit(core.rotate(parameters[:1]*window,-channel)*window),
           core.unit(parameters[1:2]*window),core.unit(parameters[2:3]*window)]
    return geo.mixtures(z,units,geo.SITES[assignment['site']],.048)


def initialization(assets,assignment):
    index=assets.identity_index(assignment['site'],assignment['channel'])
    return torch.cat([assets.carrier(assets.keys[index]),assets.carrier(assets.origin_key),assets.carrier(assets.content_key)])*96


def loss_update(rt,cache,param,assets,assignment):
    z=cache['z18'].to(rt.device).to(rt.dtype)
    site=geo.SITES[assignment['site']];channel=assignment['channel'] if assets.variant=='ABC' else 0
    idx=assets.identity_index(assignment['site'],assignment['channel']);margin=.015
    views={'marker_only':[('marker',(channel,))],
           'reference_only':[('reference',()),('reference',(10,-10))],
           'content_only':[('content',()),('content',(10,-10))],
           'combined':[('both',()),('both',(10,-10)),('marker',(channel,)),('wrong_reference',(10,)),('wrong_reference',(-10,))]}
    logs={}
    for arm,targets in views.items():
        fields,_=make_fields(param,z,assets,assignment)
        rgb=core.quantize_ste(rt.decode(rt.tail(fields[arm],cache)))
        leaf=rgb.detach().requires_grad_(True)
        for number,(target,angles) in enumerate(targets):
            view=j.view_rgb(leaf,angles);field=rt.encode(view);loss=leaf.sum()*0
            if target=='marker':
                scores=assets.scores(field,geo.move(site,sum(angles)),assets.marker_bank)
                loss=loss+j.rank_loss(scores,idx,margin)
            if target in ('reference','both'):
                loss=loss+j.rank_loss(assets.scores(field,geo.ORIGIN,assets.reference_bank),0,margin)
            if target in ('content','both'):
                loss=loss+j.rank_loss(assets.scores(field,geo.ORIGIN,assets.content_bank),0,margin)
            if target=='wrong_reference':
                scores=assets.scores(field,geo.ORIGIN,assets.reference_bank)
                loss=loss+F.relu(margin+scores[0]-scores[1:].max())
            if arm in ('marker_only','reference_only'):
                loss=loss+F.relu(assets.scores(field,geo.ORIGIN,assets.content_bank)[0])
            if not torch.isfinite(loss):raise ValueError('Nonfinite objective')
            logs[f'{arm}/{number}/{target}']=float(loss.detach());(loss/10).backward()
            del loss,field,view
        if leaf.grad is None or not torch.isfinite(leaf.grad).all():raise ValueError('Invalid view gradients')
        rgb.backward(leaf.grad);del rgb,leaf,fields
    if param.grad is None or not torch.isfinite(param.grad).all():raise ValueError('Invalid writer gradient')
    return logs


def optimize(rt,cache,assets,assignment,dest):
    dest.mkdir(parents=True,exist_ok=True);checkpoint=dest/'checkpoint.pt';ledger=dest/'attempts.json'
    param=torch.nn.Parameter(initialization(assets,assignment));optimizer=torch.optim.Adam([param],lr=.08)
    done=[];losses=[]
    if checkpoint.exists():
        state=m.load_tensor(checkpoint);param.data.copy_(state['parameters'].to(rt.device));optimizer.load_state_dict(state['optimizer'])
        done,losses=state['completed'],state['losses']
    reserved=a.read(ledger)['reserved'] if ledger.exists() else 0
    if done!=list(range(len(done))) or reserved!=len(done):raise ValueError('Uncommitted reserved update; no hidden replacement')
    previous_seconds=a.read(dest/'optimization.json').get('cumulative_seconds',0) if (dest/'optimization.json').exists() else 0
    if torch.cuda.is_available():torch.cuda.synchronize()
    started=time.perf_counter()
    try:
        while len(done)<16:
            step=m.reserve(ledger,16)
            if step is None:break
            optimizer.zero_grad(set_to_none=True);logs=loss_update(rt,cache,param,assets,assignment);optimizer.step()
            if not torch.isfinite(param).all():raise ValueError('Nonfinite parameter')
            done.append(step);losses.append(logs)
            m.save_tensor(checkpoint,{'parameters':param.detach().cpu(),'optimizer':optimizer.state_dict(),'completed':done,'losses':losses})
            print('Write',assignment['source'],assets.variant,step+1,'/16',flush=True)
    finally:
        if torch.cuda.is_available():torch.cuda.synchronize()
        elapsed=time.perf_counter()-started
        a.atomic_json(dest/'optimization.json',{'completed_updates':len(done),'reserved_updates':a.read(ledger)['reserved'] if ledger.exists() else 0,
            'planned_updates':16,'seconds_this_call':elapsed,'cumulative_seconds':previous_seconds+elapsed,
            'writer_branches_per_update':4,'VAE_views_per_update':10,
            'initialization':'public code carriers; no prior optimized parameter','selection':'final checkpoint only'})
    if done!=list(range(16)):raise ValueError('Update gap')
    return param.detach()


def initialize(base,source,synthetic):
    if base.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(base.resolve()):raise ValueError('Output overlaps source')
    paths=[source/'run.json']+[source/'sources'/x['source']/name for x in assignments() for name in ('cache.pt','complete.json')]
    versions={}
    for name in ('torch','diffusers','transformers','numpy','Pillow'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]='absent'
    identity={'stage':design()['stage'],'mode':'synthetic_engineering_only' if synthetic else 'sd35_real',
        'design':design(),'model_config':f.configuration(),'source':str(source),
        'input_manifest':{str(p.relative_to(source)):a.sha(p) if p.exists() else None for p in paths},
        'code':{p.name:a.sha(p) for p in HERE.glob('*.py')},'frozen_manifest':a.read(HERE/'frozen_manifest.json'),
        'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none','versions':versions,'python':platform.python_version()}
    root=base/'runs'/a.digest(identity)[:20];root.mkdir(parents=True,exist_ok=True)
    a.atomic_json(root/'run.json',identity);a.atomic_json(base/'latest_run.json',{'root':str(root)})
    torch.set_num_threads(2 if synthetic else 4);torch.manual_seed(f.configuration()['seed'])
    return root,identity


def inspect_inputs(root,source,synthetic):
    expected=a.read(HERE/'source_method.json');old=a.read(source/'run.json')
    for key in ('stage','config','geometry_keys','content_keys'):
        if old[key]!=expected[key]:raise ValueError('Source cache method mismatch: '+key)
    if old['mode']!=('synthetic_engineering_only' if synthetic else 'sd35_real'):raise ValueError('Mode mismatch')
    rows=[]
    for assignment in assignments():
        sid=assignment['source']
        try:
            cache=m.load_tensor(source/'sources'/sid/'cache.pt')
            if cache['z18'].shape!=(1,16,64,64) or not torch.isfinite(cache['z18']).all():raise ValueError('Invalid source state')
            if not synthetic and a.read(source/'sources'/sid/'complete.json')['generation_dtype']!=str(cache['z18'].dtype):raise ValueError('Source dtype mismatch')
            rows.append({'source':sid,'status':'ready','dtype':str(cache['z18'].dtype)})
        except Exception as exc:rows.append({'source':sid,'status':'failed','message':str(exc)[:800]})
    a.atomic_json(root/'inputs.json',{'sources':rows,'ready':sum(x['status']=='ready' for x in rows),'source_read_only':True})


def write(root,source,synthetic):
    ready={x['source'] for x in a.read(root/'inputs.json')['sources'] if x['status']=='ready'}
    pending=[(v,x) for v in VARIANTS for x in assignments() if x['source'] in ready and
        not all(image_path(root,v,x['source'],arm).exists() and image_path(root,v,x['source'],arm).with_name('embedding.json').exists() for arm in ARMS)
        and not (root/'optimization'/v/x['source']/'failure.json').exists()]
    if not pending:return
    dtype=m.load_tensor(source/'sources'/pending[0][1]['source']/'cache.pt')['z18'].dtype
    rt=m.ToyRuntime(f.configuration(),transformer=True) if synthetic else SourceDtypeRuntime(f.configuration(),dtype)
    try:
        for variant,assignment in pending:
            sid=assignment['source'];dest=root/'optimization'/variant/sid
            try:
                cache=m.load_tensor(source/'sources'/sid/'cache.pt')
                if cache['z18'].dtype!=dtype:raise ValueError('Mixed source precision')
                assets=Assets(rt.device,variant,training=True)
                params=optimize(rt,cache,assets,assignment,dest)
                z=cache['z18'].to(rt.device).to(rt.dtype)
                with torch.no_grad():
                    fields,allocation=make_fields(params,z,assets,assignment)
                    clean=core.to_image(rt.decode(rt.tail(z,cache)))
                a.atomic_json(root/variant/'images'/sid/'allocation.json',allocation)
                for arm in ARMS:
                    path=image_path(root,variant,sid,arm)
                    if path.exists() and path.with_name('embedding.json').exists():continue
                    with torch.no_grad():image=clean if arm=='unmarked' else core.to_image(rt.decode(rt.tail(fields[arm],cache)))
                    m.write_image(path,image)
                    a.atomic_json(path.with_name('embedding.json'),{'source':sid,'variant':variant,'arm':arm,
                        'relative_l2_union':0 if arm=='unmarked' else allocation['relative_l2'][arm],
                        'quality':None if arm=='unmarked' else m.image_quality(clean,image),
                        'original_marker_site':assignment['site'],'channel':assignment['channel'] if variant=='ABC' else 0,
                        'writer_dtype':str(rt.dtype),'total_updates':16})
            except Exception as exc:
                a.atomic_json(dest/'failure.json',{'type':type(exc).__name__,'message':str(exc)[:800]});traceback.print_exc();m.clear()
    finally:rt.close()


def cases():
    return [(variant,x,arm,pose,key_id) for variant in VARIANTS for x in assignments() for arm in ARMS for pose in design()['poses'] for key_id in ('main','wrong')]


def diagnostic(reader_assets,rt,observed,assignment,pose):
    theta=pose['angle'];t=[-pose['crop'][0],-pose['crop'][1]]
    canonical=rt.encode(core.quantize_ste(geo.rectify(observed,theta,t)))
    content=information(reader_assets.scores(canonical,geo.ORIGIN,reader_assets.content_bank))
    reference=information(reader_assets.scores(canonical,geo.ORIGIN,reader_assets.reference_bank))
    channel=assignment['channel'] if reader_assets.variant=='ABC' else 0
    point=geo.move(geo.SITES[assignment['site']],theta,t)
    marker_angle=theta-channel
    marker_t=geo.translation_from_anchor(point,geo.SITES[assignment['site']],marker_angle)
    marker_field=rt.encode(core.quantize_ste(geo.rectify(observed,marker_angle,marker_t)))
    marker=information(reader_assets.scores(marker_field,geo.SITES[assignment['site']],reader_assets.marker_bank),reader_assets.identity_index(assignment['site'],assignment['channel']))
    return {'content':content,'reference':reference,'marker':marker,'scope':'known-pose and known-identity diagnostic only; not selection evidence'}


def assess(result,assignment,pose,variant):
    selected=result['pose'];theta=pose['angle'];t=[-pose['crop'][0],-pose['crop'][1]]
    truth_marker=geo.move(geo.SITES[assignment['site']],theta,t);truth_origin=[geo.ORIGIN[i]+t[i] for i in range(2)]
    target_channel=assignment['channel'] if variant=='ABC' else 0
    proposals=result['proposals']
    base={'true_marker':truth_marker,'true_origin':truth_origin,'true_angle':theta,
        'proposal_identity_coverage':any(p['site']==assignment['site'] and p['channel']==target_channel for p in proposals),
        'proposal_pose_coverage':any(p['site']==assignment['site'] and p['channel']==target_channel and
            abs(p['coarse_angle']-theta)<=2 and math.dist(p['observed_point'],truth_marker)<=16 for p in proposals)}
    if selected is None:return {**base,'site_correct':False,'channel_correct':False,'joint_chain_success':False}
    base.update(site_correct=selected['site']==assignment['site'],channel_correct=selected['channel']==(assignment['channel'] if variant=='ABC' else 0),
        coarse_marker_error_px=math.dist(selected['coarse_observed_marker'],truth_marker),
        marker_error_px=math.dist(selected['predicted_observed_marker'],truth_marker),
        origin_error_px=math.dist(selected['predicted_observed_origin'],truth_origin),angle_error=selected['angle']-theta)
    base['joint_chain_success']=bool(base['site_correct'] and base['channel_correct'] and base['marker_error_px']<=4 and
        base['origin_error_px']<=4 and abs(base['angle_error'])<=.5 and result['content_accept'])
    return base


@torch.no_grad()
def read(root,synthetic):
    pending=[case for case in cases() if not output_path(root,case[0],case[1]['source'],case[2],case[3]['id'],case[4]).exists()]
    if not pending:return
    rt=(m.ToyRuntime if synthetic else m.Runtime)(f.configuration(),transformer=False)
    banks={(v,k):Assets(rt.device,v,MASTER if k=='main' else WRONG_MASTER) for v in VARIANTS for k in ('main','wrong')}
    try:
        for variant,assignment,arm,pose,key_id in pending:
            sid=assignment['source'];record={'variant':variant,'source':sid,'arm':arm,'pose_id':pose['id'],'detector_key':key_id}
            try:
                path=image_path(root,variant,sid,arm)
                with loop.Image.open(path) as image:rgb=core.from_image(image,rt.device)
                observed=core.quantize_ste(geo.attack(rgb,pose['angle'],pose['crop']))
                # Strict blind boundary: assets contain only public dictionaries, not assignment or pose.
                result=Detector(rt,banks[(variant,key_id)]).detect(observed)
                evaluation=assess(result,assignment,pose,variant)
                oracle=diagnostic(banks[(variant,key_id)],rt,observed,assignment,pose)
                record.update(status='completed',blind=result,assessment=evaluation,oracle=oracle,input_sha=a.sha(path),
                              observed_size=list(observed.shape[-2:]),origin_is_observed_center=False)
            except Exception as exc:record.update(status='failed',message=str(exc)[:800]);m.clear()
            a.atomic_json(output_path(root,variant,sid,arm,pose['id'],key_id),record)
            print('Blind',variant,sid,arm,pose['id'],key_id,record['status'],flush=True)
    finally:rt.close()


def report(root,source,identity):
    rows=[];updates=0;gaps=[]
    for variant in VARIANTS:
        for assignment in assignments():
            path=root/'optimization'/variant/assignment['source']/'optimization.json';value=a.read(path) if path.exists() else {}
            n=value.get('completed_updates',0);updates+=n
            if n!=16:gaps.append({'variant':variant,'source':assignment['source'],'completed':n})
    for variant,assignment,arm,pose,key_id in cases():
        path=output_path(root,variant,assignment['source'],arm,pose['id'],key_id)
        value=a.read(path) if path.exists() else {'status':'missing'}
        row={'variant':variant,'source':assignment['source'],'arm':arm,'pose_id':pose['id'],'detector_key':key_id,'status':value['status']}
        if value['status']=='completed':
            result=value['blind'];metrics=value['assessment'];content=result['content'] or {};reference=result['reference'] or {}
            row.update(selection_status=result['status'],content_accept=result['content_accept'],content_rank=content.get('rank'),content_margin=content.get('margin'),
                reference_rank=reference.get('rank'),reference_margin=reference.get('margin'),
                proposal_identity_coverage=metrics['proposal_identity_coverage'],proposal_pose_coverage=metrics['proposal_pose_coverage'],
                site_correct=metrics['site_correct'],channel_correct=metrics['channel_correct'],joint_chain_success=metrics['joint_chain_success'],
                marker_error_px=metrics.get('marker_error_px'),origin_error_px=metrics.get('origin_error_px'),angle_error=metrics.get('angle_error'),
                oracle_marker_pass=value['oracle']['marker']['pass'],oracle_marker_rank=value['oracle']['marker']['rank'],
                oracle_reference_pass=value['oracle']['reference']['pass'],oracle_reference_rank=value['oracle']['reference']['rank'],
                oracle_content_pass=value['oracle']['content']['pass'],oracle_content_rank=value['oracle']['content']['rank'],
                oracle_content_margin=value['oracle']['content']['margin'],**result['cost'])
            pose_value=result['pose'] or {}
            row.update(estimated_site=pose_value.get('site'),estimated_channel=pose_value.get('channel'),estimated_angle=pose_value.get('angle'),
                estimated_translation=pose_value.get('translation'),predicted_origin=pose_value.get('predicted_observed_origin'))
        else:row['message']=value.get('message')
        rows.append(row)
    groups=[]
    for variant in VARIANTS:
        for arm in ARMS:
            for key_id in ('main','wrong'):
                group=[r for r in rows if r['variant']==variant and r['arm']==arm and r['detector_key']==key_id and r['status']=='completed']
                groups.append({'variant':variant,'arm':arm,'detector_key':key_id,'planned':12,'completed':len(group),
                    'content_accept':sum(r['content_accept'] for r in group),'joint_chain_success':sum(r['joint_chain_success'] for r in group),
                    'site_correct':sum(r['site_correct'] for r in group),'oracle_content_pass':sum(r['oracle_content_pass'] for r in group),
                    'proposal_pose_coverage':sum(r['proposal_pose_coverage'] for r in group),
                    'angle_within_half_degree':sum(abs(r['angle_error'])<=.5 for r in group if r['angle_error'] is not None),
                    'origin_within_four_pixels':sum(r['origin_error_px']<=4 for r in group if r['origin_error_px'] is not None),
                    'oracle_reference_pass':sum(r['oracle_reference_pass'] for r in group),
                    'oracle_marker_pass':sum(r['oracle_marker_pass'] for r in group),
                    'mean_encodes':sum(r['vae_encodes'] for r in group)/len(group) if group else None,
                    'mean_seconds':sum(r['seconds'] for r in group)/len(group) if group else None})
    completed=sum(r['status']=='completed' for r in rows)
    images=sum(image_path(root,v,x['source'],arm).exists() for v in VARIANTS for x in assignments() for arm in ARMS)
    changed=[name for name,sha in identity['input_manifest'].items() if (a.sha(source/name) if (source/name).exists() else None)!=sha]
    summary={'stage':design()['stage'],'mode':identity['mode'],'status':'completed' if completed==240 and updates==128 and images==40 and not changed else 'incomplete',
        'planned_updates':128,'completed_updates':updates,'update_gaps':gaps,'planned_output_images':40,'completed_output_images':images,
        'planned_detector_runs':240,'completed_detector_runs':completed,'comparison':groups,
        'missing_or_failed':[r for r in rows if r['status']!='completed'],'source_integrity':{'unchanged':not changed,'changed_paths':changed},
        'new_generation_trajectories':0,'budget':'0.048 relative to union of two 24x24 host windows; overlap counted once; same across variants',
        'scope':'unknown xy, unknown angle, fixed-scale rotation plus off-center crop; only three declared attack poses',
        'threshold_status':'uncalibrated ranks; complete-search wrong-master and unmarked controls, not formal FPR',
        'scientific_status':'development_diagnostic_only','automatic_expansion':False,
        'quality_review':a.read(root/'review_status.json') if (root/'review_status.json').exists() else {'status':'pending'}}
    a.atomic_json(root/'summary.json',summary)
    fields=list(dict.fromkeys(k for r in rows for k in r));b.write_csv(root/'paired_readout.csv',[{k:r.get(k) for k in fields} for r in rows])
    b.write_csv(root/'comparison.csv',groups)
    quality=[];writer_cost=[]
    for variant in VARIANTS:
        for assignment in assignments():
            sid=assignment['source'];op=root/'optimization'/variant/sid/'optimization.json'
            if op.exists():writer_cost.append({'variant':variant,'source':sid,**a.read(op)})
            for arm in ARMS:
                ep=image_path(root,variant,sid,arm).with_name('embedding.json')
                if ep.exists():
                    e=a.read(ep);quality.append({'variant':variant,'source':sid,'arm':arm,'relative_l2_union':e['relative_l2_union'],
                        'quality':e['quality'],'scope':'descriptive metrics only; inspect full image and all three public windows'})
    b.write_csv(root/'quality.csv',quality);a.atomic_json(root/'writer_cost.json',writer_cost)
    return summary


def gallery(root,source):
    spec=importlib.util.spec_from_file_location('coordinate_gallery',HERE/'gallery.py')
    g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g);g.a,g.b=a,b
    g.loop=types.SimpleNamespace(ARMS=ARMS,image_path=lambda root,sid,arm:root/'images'/sid/arm/'image.png')
    g.design=lambda:{'routes':[{'id':v} for v in VARIANTS],'source_ids':[x['source'] for x in assignments()]}
    g.review_gallery(root,source)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('inspect','write','read','report'))
    parser.add_argument('--source',type=Path,default=Path(design()['source_run']));parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--synthetic',action='store_true');args=parser.parse_args()
    root,identity=initialize(args.base,args.source,args.synthetic);start=time.perf_counter();error=None
    try:
        if args.stage=='inspect':inspect_inputs(root,args.source,args.synthetic)
        elif args.stage=='write':write(root,args.source,args.synthetic)
        elif args.stage=='read':read(root,args.synthetic)
        elif args.stage=='report':gallery(root,args.source)
    except Exception as exc:error={'type':type(exc).__name__,'message':str(exc)[:800]};traceback.print_exc()
    finally:
        with (root/'execution.jsonl').open('a') as log:log.write(json.dumps({'stage':args.stage,'seconds':time.perf_counter()-start,'error':error,
            'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0})+'\n')
        summary=report(root,args.source,identity)
        print(json.dumps({k:v for k,v in summary.items() if k not in ('comparison','missing_or_failed')},indent=2))
    if error:raise SystemExit(1)


if __name__=='__main__':main()
