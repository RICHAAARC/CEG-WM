"""Independent6-image,96-update,32-physical/128-key-mode crop experiment."""
import argparse,json,time,sys,uuid,shutil,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent

def setup(worker,frozen):
 sys.path.insert(0,str(worker));sys.path.insert(0,str(frozen))
 global base,w,a,m,c,r
 import run_closure as base
 base.setup(worker);w,a,m=base.w,base.a,base.m
 import nine_method as c
 import nine_reader as r

def cases():return [{'source':sid,'arm':arm,'attack':attack,'case_id':sid+'/'+arm+'/'+attack['name']} for sid in c.CONFIG['sources'] for arm in c.CONFIG['arms'] for attack in c.CASES]
def path(root,case):return root/'readout'/case['case_id']/'result.json'
def image_path(root,source,case):return base.old_image(source,case['source']) if case['arm']=='unmarked' else root/'images'/case['source']/case['arm']/'image.png'
def records(root):return [a.read(path(root,x)) if path(root,x).exists() else {**x,'status':'missing'} for x in cases()]
def unchanged(root):return all(Path(p).exists() and a.sha(Path(p))==sha for p,sha in a.read(root/'source_snapshot.json').items())

def initialize(args):
 if args.base.resolve().is_relative_to(args.source.resolve()) or args.source.resolve().is_relative_to(args.base.resolve()):raise ValueError('Independent output required')
 identity={'stage':c.CONFIG['stage'],'mode':'synthetic_engineering_only' if args.synthetic else 'sd35_real','config':c.CONFIG,'reader_config':r.CONFIG,
  'source_run':str(args.source),'source_sha':a.sha(args.source/'run.json'),
  'code':{n:a.sha(HERE/n) for n in ('nine_method.py','nine_reader.py','run_nine.py')},
  'frozen_code':{n:a.sha(args.frozen/n) for n in ('coexist.py','joint_closure.py','closure_reader.py','run_closure.py','joint_reader.py','copy_method.py','copy_reader.py')}}
 root=args.base/'runs'/a.digest(identity)[:20];root.mkdir(parents=True,exist_ok=True)
 if (root/'run.json').exists() and a.read(root/'run.json')!=json.loads(json.dumps(identity)):raise ValueError('Identity mismatch')
 a.atomic_json(root/'run.json',identity);a.atomic_json(args.base/'latest_run.json',{'root':str(root)})
 w.torch.set_num_threads(2 if args.synthetic else 4);w.torch.manual_seed(w.f.configuration()['seed']);return root

def inspect(root,args):
 tick=time.perf_counter();origin=a.read(args.source/'run.json')
 if not args.synthetic:
  if args.source.name!='11d258d9f4175b307e9f' or origin['mode']!='sd35_real':raise ValueError('Wrong source')
  for name,sha in origin['resume_code'].items():
   if a.sha(args.worker/name)!=sha:raise ValueError('Frozen base changed '+name)
  roster=[x for x in origin['sources'] if x['id'] in c.CONFIG['sources']]
  if roster!=w.sources()[2:4]:raise ValueError('Source selection changed')
 geometry=c.support_geometry();inputs=[args.source/'run.json']
 for sid in c.CONFIG['sources']:inputs.extend([args.source/'sources'/sid/'cache.pt',args.source/'sources'/sid/'complete.json',base.old_image(args.source,sid)])
 snap={str(p):a.sha(p) for p in inputs}
 if (root/'source_snapshot.json').exists() and a.read(root/'source_snapshot.json')!=snap:raise ValueError('Source changed')
 a.atomic_json(root/'source_snapshot.json',snap);a.atomic_json(root/'support_geometry.json',geometry)
 draw_support(root)
 a.atomic_json(root/'inspection.json',{'status':'completed','planned_new_images':6,'planned_updates':96,'planned_physical_conditions':32,
   'planned_key_mode_conditions':128,'planned_paths':384,'planned_null_key_mode_conditions':96,
   'source_generation':False,'seconds':time.perf_counter()-tick,'quality_review':'all6 new images required'})

def draw_support(root):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.patches import Rectangle
 import geometry as geo
 z=w.torch.zeros(1,1,64,64)
 mask=w.torch.zeros_like(z)
 for i,point in enumerate((*geo.SITES,geo.ORIGIN)):
  mask=geo.insert(mask,(geo.support()>0).float()*(i+1),point)
 for slot,point in enumerate(c.COPY_POINTS,1):mask=geo.insert(mask,(c.content_mask(slot)>0).float()*(slot+3),point)
 fig,ax=plt.subplots(figsize=(7,7));ax.imshow(mask[0,0].numpy(),extent=(0,512,512,0),cmap='tab20',vmin=0,vmax=20,interpolation='nearest')
 for x in (512/3,1024/3):ax.axvline(x,color='white',ls='--',lw=1);ax.axhline(x,color='white',ls='--',lw=1)
 for slot,(x,y) in enumerate(c.COPY_POINTS,1):
  ax.add_patch(Rectangle((x-64,y-64),128,128,fill=False,edgecolor='black',lw=1));ax.text(x,y,str(slot),ha='center',va='center',bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
 ax.set_title('Nine regions: actual latent support / 128px read windows');ax.set_xlabel('Original x (pixels)');ax.set_ylabel('Original y (pixels)')
 fig.tight_layout();fig.savefig(root/'region_support.png',dpi=130);plt.close(fig)

def pending(root):
 todo=[]
 for case in cases():
  p=path(root,case)
  if not p.exists():todo.append(case);continue
  row=a.read(p)
  if row['case_id']!=case['case_id']:raise ValueError('Case mismatch')
  if row['status'] in ('completed','failed'):continue
  if row['status']!='started_unresolved':raise ValueError('Unknown status')
  dest=root/'interrupted_reads'/uuid.uuid4().hex;dest.mkdir(parents=True);shutil.copyfile(p,dest/'result.json')
  a.atomic_json(dest/'event.json',{'case_id':case['case_id'],'lost_seconds':None,'scope':'interrupted read replay, no extra writes'})
  p.unlink();todo.append(case)
 return todo

def execute(root,args):
 need=[(x,arm) for x in c.CONFIG['assignments'] for arm in ('single','nine','no_content') if not(root/'images'/x['source']/arm/'complete.json').exists() and not(root/'optimization'/x['source']/arm/'failure.json').exists()]
 todo=pending(root)
 if not need and not todo:return
 dtype=m.load_tensor(args.source/'sources'/c.CONFIG['sources'][0]/'cache.pt')['z18'].dtype
 from source_runtime import SourceDtypeRuntime
 tick=time.perf_counter();rt=m.ToyRuntime(w.f.configuration(),transformer=bool(need)) if args.synthetic else SourceDtypeRuntime(w.f.configuration(),dtype) if need else m.Runtime(w.f.configuration(),transformer=False)
 with (root/'model_load_history.jsonl').open('a') as f:f.write(json.dumps({'seconds':time.perf_counter()-tick,'transformer_loaded':bool(need)})+'\n')
 try:
  assets=c.Assets(rt.device,True)
  for i,(assignment,arm) in enumerate(need):
   tick=time.perf_counter();sid=assignment['source'];dest=root/'optimization'/sid/arm;dest.mkdir(parents=True,exist_ok=True)
   try:
    cache=m.load_tensor(args.source/'sources'/sid/'cache.pt')
    if cache['z18'].dtype!=dtype:raise ValueError('Mixed source dtype')
    params=c.optimize(rt,cache,assets,assignment,arm,dest)
    with w.torch.no_grad():
     z=cache['z18'].to(rt.device).to(rt.dtype);field,budget=c.make_field(params,z,assignment,arm,assets)
     rgb=rt.decode(rt.tail(field,cache));im=w.core.to_image(rgb)
    p=root/'images'/sid/arm/'image.png';m.write_image(p,im);c.synchronize()
    a.atomic_json(p.with_name('complete.json'),{'source':sid,'arm':arm,'image_sha256':a.sha(p),'budget':budget,'updates':16,
      'write_render_seconds':time.perf_counter()-tick,'naturalness_review':'pending'})
    print('Image',sid,arm,'completed; remaining write estimate seconds',round((time.perf_counter()-tick)*(len(need)-i-1),1),'measured per-image extrapolation',flush=True)
    del params,cache,z,field,rgb
   except Exception as e:a.atomic_json(dest/'failure.json',{'status':'failed','message':str(e),'no_auto_extra_updates':True});traceback.print_exc();m.clear()
  if hasattr(rt,'transformer'):rt.transformer=None
  del assets;m.clear();assets_by_key={'main':c.Assets(rt.device),'wrong':c.Assets(rt.device,master=c.WRONG_MASTER)}
  for i,case in enumerate(todo):
   tick=time.perf_counter();dest=path(root,case);row={**case,'status':'started_unresolved'};a.atomic_json(dest,row)
   try:
    p=image_path(root,args.source,case);expected=a.read(p.with_name('complete.json'))['image_sha256'] if case['arm']!='unmarked' else a.read(root/'source_snapshot.json')[str(p)]
    if a.sha(p)!=expected:raise ValueError('Image changed')
    if w.torch.cuda.is_available():w.torch.cuda.reset_peak_memory_stats()
    meter=c.CountedRuntime(rt)
    with w.torch.no_grad():
     with w.loop.Image.open(p) as im:rgb=w.core.from_image(im,rt.device)
     received=c.observed(rgb,case['attack']);scans,scan_cost=r.scan_shared(meter,received,assets_by_key);detections={}
     for key,assets in assets_by_key.items():
      before=meter.counts['encode'];start=time.perf_counter()
      # No source/arm/attack/true visible set in detector API.
      det=r.detect(meter,assets,received,scans[key]);c.synchronize()
      det['cost']={'vae_encodes':meter.counts['encode']-before,'seconds':time.perf_counter()-start};detections[key]=det
     # Oracle and truth audit cannot change either blind detector decision.
     oracle=r.truth_read(meter,assets_by_key,received,case['attack'])
     assignment=next(x for x in c.CONFIG['assignments'] if x['source']==case['source']);h,width=received.shape[-2:]
     for key,det in detections.items():
      det['oracle']=oracle[key];det['audit']=r.audit(det,scans[key],assignment,case['attack'],width,h,case['arm']!='unmarked')
     row.update(status='completed',image_sha256=expected,observed_size=[width,h],scan=scans,scan_cost=scan_cost,detections=detections,
      cost={'vae_encodes':meter.counts['encode'],'seconds':time.perf_counter()-tick,'peak_allocated_bytes':w.torch.cuda.max_memory_allocated() if w.torch.cuda.is_available() else 0})
     del rgb,received,scans
   except Exception as e:row.update(status='failed',message=str(e));traceback.print_exc();m.clear()
   row['attempt_seconds']=time.perf_counter()-tick;a.atomic_json(dest,row)
   a.atomic_json(root/'read_progress.json',{'case':case['case_id'],'remaining_this_attempt':len(todo)-i-1,'status':row['status']})
   print('Read',case['case_id'],row['status'],'remaining estimate seconds',round(row['attempt_seconds']*(len(todo)-i-1),1),'per-condition extrapolation',flush=True)
 finally:rt.close()

def report(root,args):
 rr=records(root);rows=[];paths=[];copies=[];candidates=[]
 for rec in rr:
  for key in ('main','wrong'):
   for mode in ('single','nine'):
    meta={k:rec[k] for k in ('source','arm','case_id','status')};meta.update(key=key,mode=mode,attack=rec['attack']['name']);row=dict(meta)
    if rec['status']=='completed':
     det=rec['detections'][key];audit=det['audit'];bd=det['blind']['decisions'][mode];ga=audit['modes'][mode]
     row.update(direct_accept=det['direct']['decisions'][mode]['accepted'],blind_accept=bd['accepted'],oracle_accept=det['oracle']['decisions'][mode]['accepted'],
      blind_status=bd['status'],acceptance_type=bd['acceptance_type'],top2=audit['top2'],strict_full_chain=ga['strict_full_chain'],
      **(ga['selected'] or {}))
     # Selected geometry already contains true_visible. Normalize once after
     # merging, including when there is no selected pose; never pass it twice.
     row['true_visible']=json.dumps(audit['true_visible'])
     if 'predicted_visible' in row:row['predicted_visible']=json.dumps(row['predicted_visible'])
     for route in ('direct','blind','oracle'):
      route_data=det[route];decision=route_data['decisions'][mode];idx=decision['selected_index'];selected=route_data['candidates'][idx] if idx is not None else None
      paths.append({**meta,'route':route,'accepted':decision['accepted'],'decision':decision['status'],'acceptance_type':decision['acceptance_type'],
       'support_count':decision['candidate_decisions'][idx]['support_count'] if idx is not None else None,
       'conflict_count':decision['candidate_decisions'][idx]['conflict_count'] if idx is not None else None,
       'estimated_angle':selected['pose']['angle'] if selected else None,'predicted_visible':json.dumps(selected['predicted_visible_copies']) if selected else None})
      for ci,candidate in enumerate(route_data['candidates']):
       decision_path=decision['candidate_decisions'][ci]
       candidates.append({**meta,'route':route,'candidate':ci,'selected':ci==idx,
        'pose_available':candidate.get('pose') is not None,'estimated_angle':candidate['pose']['angle'] if candidate.get('pose') else None,
        'reference_margin':candidate.get('reference',{}).get('margin') if candidate.get('reference') else None,
        **decision_path,'support_slots':json.dumps(decision_path['support_slots']),'conflict_slots':json.dumps(decision_path['conflict_slots']),
        'visible_in_mode':json.dumps(decision_path['visible_in_mode'])})
       for slot in range(1,10):
        value=candidate['copies'].get(str(slot));copies.append({**meta,'route':route,'candidate':ci,'copy':slot,
         'predicted_fully_visible':slot in candidate['predicted_visible_copies'],'required_in_mode':slot in decision['candidate_decisions'][ci]['visible_in_mode'],
         'read':value is not None,'rank':value['rank'] if value else None,'margin':value['margin'] if value else None,
         'copy_accept':value['accepted'] if value else None,'selected':ci==idx,
         'true_fully_visible':slot in audit['true_visible'],'predicted_readable':slot in candidate['predicted_readable_copies'],
         'visibility_category':next((v['category'] for v in candidate['region_visibility'] if v['slot']==slot),None),
         'edge_clearance_px':next((v['clearance_px'] for v in candidate['region_visibility'] if v['slot']==slot),None),
         'winner_identity':value['winner_identity'] if value else None,'winner_margin':value['winner_margin'] if value else None,
         'credible_conflict':value['credible_conflict'] if value else None})
    else:
     row['message']=rec.get('message','missing')
     for route in ('direct','blind','oracle'):paths.append({**meta,'route':route,'message':row['message']})
    rows.append(row)
 for name,data in [('paired_readout',rows),('content_paths',paths),('copy_readout',copies),('candidate_paths',candidates)]:base.write_csv(root/(name+'.csv'),data)
 def tally(q):return {'planned':len(q),'completed':sum(x['status']=='completed' for x in q),
  **{k:sum(bool(x.get(k)) for x in q) for k in ('direct_accept','blind_accept','oracle_accept','strict_full_chain','top2')},
  'ambiguous':sum(x.get('blind_status')=='ambiguous' for x in q),'single_copy_accepts':sum(x.get('acceptance_type')=='single_copy' for x in q),
  'multi_copy_accepts':sum(x.get('acceptance_type')=='multi_copy' for x in q)}
 groups=[{'arm':arm,'mode':mode,'key':key,'attack':attack['name'],**tally([x for x in rows if x['arm']==arm and x['mode']==mode and x['key']==key and x['attack']==attack['name']])}
  for arm in c.CONFIG['arms'] for mode in ('single','nine') for key in ('main','wrong') for attack in c.CASES]
 base.write_csv(root/'comparison.csv',groups)
 costs=[];images=[]
 for sid in c.CONFIG['sources']:
  for arm in ('single','nine','no_content'):
   p=root/'optimization'/sid/arm/'cost.json'
   if p.exists():costs.append({'source':sid,'arm':arm,**a.read(p)})
   p=root/'images'/sid/arm/'complete.json'
   if p.exists():images.append(a.read(p))
 a.atomic_json(root/'writer_cost.json',costs)
 nulls=[x for x in rows if x['arm'] in ('no_content','unmarked') or x['key']=='wrong']
 summary={'stage':c.CONFIG['stage'],'mode':a.read(root/'run.json')['mode'],'status':'completed' if all(x['status']=='completed' for x in rr) and len(images)==6 else 'incomplete',
  'planned_new_images':6,'completed_new_images':len(images),'planned_updates':96,'committed_updates':sum(x['committed'] for x in costs),
  'planned_physical_conditions':32,'completed_physical_conditions':sum(x['status']=='completed' for x in rr),
  'planned_key_mode_conditions':128,'completed_key_mode_conditions':sum(x['status']=='completed' for x in rows),'content_path_rows':len(paths),
  'primary_single':tally([x for x in rows if x['arm']==x['mode']=='single' and x['key']=='main']),
  'primary_nine':tally([x for x in rows if x['arm']==x['mode']=='nine' and x['key']=='main']),
  'nulls':tally(nulls),'source_unchanged':unchanged(root),'source_generation':False,
  'threshold':c.THRESHOLD,'threshold_status':'16x16 features and nine-region complete acceptance UNCALIBRATED; old scalar diagnostic only',
  'quality_review':'pending all6 new marked images, especially test04 sky','scientific_status':'two-source nine-region structure development; limited46degree range; not bits/ECC/generalization/FPR',
  'read_vae_encodes':sum(x.get('cost',{}).get('vae_encodes',0) for x in rr),'read_attempt_seconds':sum(x.get('attempt_seconds',0) for x in rr),
  'missing_or_failed':[x['case_id'] for x in rr if x['status']!='completed'],'automatic_expansion':False,'old_45_5_failure':'unchanged, not retested or repaired'}
 a.atomic_json(root/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(2,2,figsize=(12,7))
 for i,sid in enumerate(c.CONFIG['sources']):
  for k,mode in enumerate(('single','nine')):
   ax=axes[i,k]
   for route in ('direct','blind','oracle'):
    q=[x for x in paths if x['source']==sid and x['arm']==mode and x['mode']==mode and x['key']=='main' and x['route']==route]
    ax.plot(range(4),[int(x['accepted']) if x['status']=='completed' else float('nan') for x in q],'o-',label=route)
   ax.set_title(sid+' '+mode+' content acceptance');ax.set_xticks(range(4),['clean','46deg','mild crop','strong crop']);ax.set_ylim(-.05,1.05);ax.set_yticks([0,1]);ax.legend();ax.grid(alpha=.2)
 fig.tight_layout();fig.savefig(root/'comparison.png',dpi=140);plt.close(fig)

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['inspect','run','report'])
 for name in ('worker','frozen','source','base'):p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--synthetic',action='store_true');args=p.parse_args();setup(args.worker,args.frozen);root=initialize(args)
 if args.stage=='inspect':inspect(root,args);return
 if not (root/'inspection.json').exists() or not unchanged(root):raise ValueError('Inspect first; source must stay unchanged')
 if args.stage=='run':execute(root,args)
 report(root,args)
if __name__=='__main__':main()
