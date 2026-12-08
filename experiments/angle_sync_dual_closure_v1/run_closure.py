"""Independent two-source, four-write-image,30-image-condition closure diagnostic."""
import argparse,json,platform,shutil,sys,time,uuid,traceback,csv
from pathlib import Path
HERE=Path(__file__).resolve().parent

def setup(worker):
 sys.path.insert(0,str(worker))
 global w,c,r,a,m
 import run_confirmation as w
 import joint_closure as c
 import closure_reader as r
 a,m=w.a,w.m

def cases():return [{'source':x['source'],'arm':arm,'angle':angle,'case_id':f'{x["source"]}/{arm}/{angle}'} for x in c.CONFIG['assignments'] for arm in c.CONFIG['arms'] for angle in c.CONFIG['angles']]
def path(root,case):return root/'readout'/case['case_id']/'result.json'
def old_image(source,sid):return source/'ABC_spatial/images'/sid/'unmarked/image.png'
def image_path(root,source,case):return root/'images'/case['source']/case['arm']/'image.png' if case['arm']!='unmarked' else old_image(source,case['source'])
def read_records(root):return [a.read(path(root,x)) if path(root,x).exists() else {**x,'status':'missing'} for x in cases()]

def initialize(args):
 if args.base.resolve().is_relative_to(args.source.resolve()) or args.source.resolve().is_relative_to(args.base.resolve()):raise ValueError('Independent output required')
 identity={'stage':c.CONFIG['stage'],'mode':'synthetic_engineering_only' if args.synthetic else 'sd35_real',
  'config':c.CONFIG,'source_run':str(args.source),'source_identity_sha':a.sha(args.source/'run.json'),
  'code':{p.name:a.sha(p) for p in HERE.glob('*.py')}}
 root=args.base/'runs'/a.digest(identity)[:20];root.mkdir(parents=True,exist_ok=True)
 if (root/'run.json').exists() and a.read(root/'run.json')!=identity:raise ValueError('Identity changed')
 a.atomic_json(root/'run.json',identity);a.atomic_json(args.base/'latest_run.json',{'root':str(root)})
 w.torch.set_num_threads(2 if args.synthetic else 4);w.torch.manual_seed(w.f.configuration()['seed'])
 return root,identity

def inspect(root,args):
 started=time.perf_counter();original=a.read(args.source/'run.json')
 if not args.synthetic:
  if args.source.name!='11d258d9f4175b307e9f' or original['mode']!='sd35_real':raise ValueError('Wrong saved cache run')
  for name,sha in original['resume_code'].items():
   if a.sha(args.worker/name)!=sha:raise ValueError('Frozen worker changed: '+name)
 roster=original['sources'];selected=[s for s in roster if s['id'] in c.CONFIG['sources']]
 if len(selected)!=2 or [s['id'] for s in selected]!=c.CONFIG['sources']:raise ValueError('Fixed source selection mismatch')
 if not args.synthetic:
  if selected!=w.sources()[2:4]:raise ValueError('Source roster mismatch')
  for s in selected:
   if a.read(args.source/'sources'/s['id']/'complete.json')['source']!=s:raise ValueError('Source metadata mismatch')
 inputs=[args.source/'run.json']
 for sid in c.CONFIG['sources']:inputs.extend([args.source/'sources'/sid/'cache.pt',args.source/'sources'/sid/'complete.json',old_image(args.source,sid)])
 snap={str(p):a.sha(p) for p in inputs};dest=root/'source_snapshot.json'
 if dest.exists() and a.read(dest)!=snap:raise ValueError('Source inputs changed')
 a.atomic_json(dest,snap);a.atomic_json(root/'support_geometry.json',c.support_geometry())
 a.atomic_json(root/'inspection.json',{'status':'completed','sources':selected,'planned_new_images':4,'planned_updates':64,
  'planned_physical_conditions':30,'planned_key_conditions':60,'planned_route_comparisons':180,'source_generation':False,
  'budget_note':c.CONFIG['budget_denominator'],'scope':'two previously developed sources, not independent confirmation'})
 with (root/'preparation_cost.jsonl').open('a') as f:f.write(json.dumps({'seconds':time.perf_counter()-started,'source_generation_seconds':0})+'\n')

def unchanged(root):return all(Path(p).exists() and a.sha(Path(p))==sha for p,sha in a.read(root/'source_snapshot.json').items())

def pending(root):
 todo=[]
 for x in cases():
  p=path(root,x)
  if not p.exists():todo.append(x);continue
  v=a.read(p)
  if v['case_id']!=x['case_id']:raise ValueError('Case mismatch')
  if v['status'] in ('completed','failed'):continue
  if v['status']!='started_unresolved':raise ValueError('Unknown status')
  dest=root/'interrupted_reads'/uuid.uuid4().hex;dest.mkdir(parents=True);shutil.copyfile(p,dest/'result.json')
  if a.sha(p)!=a.sha(dest/'result.json'):raise ValueError('Interrupted archive mismatch')
  a.atomic_json(dest/'event.json',{'case_id':x['case_id'],'lost_seconds':None,'reason':'interrupted physical condition; same frozen retry'})
  p.unlink();todo.append(x)
 return todo

def execute(root,args):
 need=[(x,arm) for x in c.CONFIG['assignments'] for arm in ('combined','no_content') if not(root/'images'/x['source']/arm/'complete.json').exists() and not(root/'optimization'/x['source']/arm/'failure.json').exists()]
 todo=pending(root)
 if not need and not todo:return
 dtype=m.load_tensor(args.source/'sources'/c.CONFIG['sources'][0]/'cache.pt')['z18'].dtype
 from source_runtime import SourceDtypeRuntime
 started=time.perf_counter();rt=m.ToyRuntime(w.f.configuration(),transformer=bool(need)) if args.synthetic else SourceDtypeRuntime(w.f.configuration(),dtype) if need else m.Runtime(w.f.configuration(),transformer=False)
 with (root/'model_load_history.jsonl').open('a') as f:f.write(json.dumps({'seconds':time.perf_counter()-started,'transformer_loaded':bool(need)})+'\n')
 try:
  assets=c.Assets(rt.device,training=True)
  for i,(assignment,arm) in enumerate(need):
   sid=assignment['source'];dest=root/'optimization'/sid/arm;dest.mkdir(parents=True,exist_ok=True);tick=time.perf_counter()
   try:
    cache=m.load_tensor(args.source/'sources'/sid/'cache.pt')
    if cache['z18'].dtype!=dtype:raise ValueError('Cache dtype mismatch')
    params=c.optimize(rt,cache,assets,assignment,arm,dest);render=time.perf_counter()
    with w.torch.no_grad():
     z=cache['z18'].to(rt.device).to(rt.dtype);field,budget=c.make_field(params,z,assignment,arm);rgb=rt.decode(rt.tail(field,cache));im=w.core.to_image(rgb)
    c.synchronize();render_seconds=time.perf_counter()-render;p=root/'images'/sid/arm/'image.png';persist=time.perf_counter();m.write_image(p,im)
    a.atomic_json(p.with_name('complete.json'),{'source':sid,'arm':arm,'image_sha256':a.sha(p),'budget':budget,'updates':16,
     'render_calls':{'tail':1,'decode':1},'render_seconds':render_seconds,'image_persist_seconds':time.perf_counter()-persist,
     'write_and_render_seconds':time.perf_counter()-tick,'naturalness_review':'pending'})
    print('Image complete',sid,arm,'remaining write estimate seconds',round((time.perf_counter()-tick)*(len(need)-i-1),1),'single-image extrapolation',flush=True)
    del params,z,field,rgb,cache
   except Exception as e:a.atomic_json(dest/'failure.json',{'status':'failed','message':str(e),'no_auto_extra_updates':True});traceback.print_exc();m.clear()
  if hasattr(rt,'transformer'):rt.transformer=None
  m.clear();del assets
  assets_by_key={'main':c.Assets(rt.device),'wrong':c.Assets(rt.device,master=c.WRONG_MASTER)}
  for i,case in enumerate(todo):
   dest=path(root,case);row={**case,'status':'started_unresolved'};a.atomic_json(dest,row);tick=time.perf_counter()
   try:
    p=image_path(root,args.source,case)
    if case['arm']!='unmarked':
     if not p.with_name('complete.json').exists():raise ValueError('Missing marked image; writer failure retained')
     expected=a.read(p.with_name('complete.json'))['image_sha256']
    else:expected=a.read(root/'source_snapshot.json')[str(p)]
    if a.sha(p)!=expected:raise ValueError('Image changed')
    if w.torch.cuda.is_available():w.torch.cuda.reset_peak_memory_stats()
    meter=c.CountedRuntime(rt)
    with w.torch.no_grad():
     with w.loop.Image.open(p) as im:rgb=w.core.from_image(im,rt.device)
     received=c.dual.observed(rgb,case['angle'])
     scans,scan_cost=r.scan_shared(meter,received,assets_by_key)
     detections={}
     # Detector APIs below do not receive source identity, arm, attack angle, cache or original RGB.
     for key,assets in assets_by_key.items():
      before=meter.counts['encode'];t=time.perf_counter()
      direct=r.direct(meter,assets,received,scans[key]['reference_seed'])
      blind=r.blind(meter,assets,received,scans[key])
      c.synchronize();detections[key]={'direct':direct,'blind':blind,
       'backend_cost':{'vae_encodes':meter.counts['encode']-before,'seconds':time.perf_counter()-t}}
     # Both blind paths are fixed before evaluator-only oracle or geometry audit.
     oracle=r.truth_read(meter,assets_by_key,received,case['angle'])
     assignment=next(x for x in c.CONFIG['assignments'] if x['source']==case['source'])
     for key,result in detections.items():
      result['oracle']=oracle[key];result['geometry_audit']=r.assess(result['blind'],assignment,case['angle'])
      result['capture_audit']=c.dual.audit(scans[key],[],assignment,'dual' if case['arm']!='unmarked' else 'unmarked',case['angle'],assets_by_key[key])
     row.update(status='completed',detections=detections,scan=scans,scan_cost=scan_cost,image_sha256=expected,
      cost={'vae_encodes':meter.counts['encode'],'seconds':time.perf_counter()-tick,
       'peak_allocated_bytes':w.torch.cuda.max_memory_allocated() if w.torch.cuda.is_available() else 0})
     del rgb,received,scans
   except Exception as e:row.update(status='failed',message=str(e));traceback.print_exc();m.clear()
   row['attempt_seconds']=time.perf_counter()-tick;persist=time.perf_counter();a.atomic_json(dest,row)
   a.atomic_json(root/'read_progress.json',{'processed_this_attempt':i+1,'remaining_this_attempt':len(todo)-i-1,'last_case':case['case_id'],'status':row['status']})
   with (root/'read_persistence_cost.jsonl').open('a') as f:f.write(json.dumps({'case_id':case['case_id'],'seconds':time.perf_counter()-persist})+'\n')
   print('Read',case['case_id'],row['status'],'remaining estimate seconds',round(row['attempt_seconds']*(len(todo)-i-1),1),'single-condition estimate',flush=True)
 finally:rt.close()

def write_csv(p,rows):
 keys=list(dict.fromkeys(k for row in rows for k in row));tmp=p.with_suffix('.csv.tmp')
 with tmp.open('w',newline='',encoding='utf-8') as f:
  wr=csv.DictWriter(f,fieldnames=keys);wr.writeheader();wr.writerows(rows)
 tmp.replace(p)

def content_fields(record):
 v=record.get('content') or {}
 return {'content_rank':v.get('rank'),'content_margin':v.get('margin'),'rank_pass':v.get('pass'),'accepted':record.get('accepted',False)}

def report(root,args):
 rr=read_records(root);rows=[];paths=[];candidates=[];images=[];costs=[]
 for record in rr:
  for key in ('main','wrong'):
   meta={k:record[k] for k in ('case_id','source','arm','angle','status')};meta['key']=key;row=dict(meta)
   result=record.get('detections',{}).get(key)
   if record['status']=='completed':
    blind=result['blind'];audit=result['geometry_audit'];selected=blind['selected'] or {}
    row.update(direct_accept=result['direct']['accepted'],blind_accept=blind['accepted'],oracle_accept=result['oracle']['accepted'],
     blind_status=blind['status'],strict_full_chain=audit['strict_full_chain'],top2=result['capture_audit']['any_active_top2'],
     candidate_count=len(blind['candidates']),geometry_class_count=len(blind['classes']),
     content_gain=blind['accepted'] and not result['direct']['accepted'],content_loss=result['direct']['accepted'] and not blind['accepted'],
     oracle_available_blind_failed=result['oracle']['accepted'] and not blind['accepted'])
    for route in ('direct','blind','oracle'):
     v=selected if route=='blind' else result[route];p={**meta,'route':route,**content_fields(v),'accepted':row[route+'_accept']}
     pose=v.get('pose') or {};reference=v.get('reference') or {}
     p.update(reference_margin=reference.get('margin'),reference_rank=reference.get('rank'),estimated_angle=pose.get('angle'))
     paths.append(p)
    for i in range(2):
     out={**meta,'candidate_index':i,'present':i<len(blind['candidates'])}
     if out['present']:
      v=blind['candidates'][i];out.update(candidate_status=v['status'],**content_fields(v),**audit['candidates'][i])
      out.update(reference_rank=(v.get('reference') or {}).get('rank'),reference_margin=(v.get('reference') or {}).get('margin'),
       reference_angle_boundary=v.get('angle_boundary'),reference_translation_boundary=v.get('translation_boundary'),
       representative=any(g['representative']==i for g in blind['classes']),selected=blind['selected_index']==i)
     candidates.append(out)
   else:
    row['message']=record.get('message','missing')
    for route in ('direct','blind','oracle'):paths.append({**meta,'route':route,'message':row['message']})
    for i in range(2):candidates.append({**meta,'candidate_index':i,'present':None,'message':row['message']})
   rows.append(row)
 write_csv(root/'paired_readout.csv',rows);write_csv(root/'content_paths.csv',paths);write_csv(root/'candidate_paths.csv',candidates)
 comparison=[]
 for arm in c.CONFIG['arms']:
  for key in ('main','wrong'):
   for angle in c.CONFIG['angles']:
    q=[x for x in rows if x['arm']==arm and x['key']==key and x['angle']==angle]
    comparison.append({'arm':arm,'key':key,'angle':angle,'planned':2,'completed':sum(x['status']=='completed' for x in q),
     **{k:sum(bool(x.get(k,False)) for x in q) for k in ('direct_accept','blind_accept','oracle_accept','strict_full_chain','top2','content_gain','content_loss','oracle_available_blind_failed')},
     'ambiguous':sum(x.get('blind_status')=='ambiguous' for x in q)})
 write_csv(root/'comparison.csv',comparison)
 for sid in c.CONFIG['sources']:
  for arm in ('combined','no_content'):
   p=root/'optimization'/sid/arm/'cost.json'
   if p.exists():costs.append({'source':sid,'arm':arm,**a.read(p)})
   p=root/'images'/sid/arm/'complete.json'
   if p.exists():images.append(a.read(p))
 a.atomic_json(root/'writer_cost.json',costs)
 def sum_log(name):
  p=root/name
  return sum(json.loads(x)['seconds'] for x in p.read_text().splitlines() if x.strip()) if p.exists() else None
 a.atomic_json(root/'phase_costs.json',{'preparation_seconds':sum_log('preparation_cost.jsonl'),'model_load_seconds':sum_log('model_load_history.jsonl'),
  'committed_optimization_seconds':sum(x['seconds'] for x in costs),'write_render_io_seconds':sum(x['write_and_render_seconds'] for x in images),
  'read_attempt_seconds':sum(x.get('attempt_seconds',0) for x in rr),'read_vae_encodes':sum(x.get('cost',{}).get('vae_encodes',0) for x in rr),
  'scope':'overlapping components, do not add; scan encodings shared between keys; refinement and direct reads key-specific'})
 positives=[x for x in rows if x['arm']=='combined' and x['key']=='main'];nulls=[x for x in rows if x not in positives]
 rotated=[x for x in positives if x['angle']!=0]
 summary={'stage':c.CONFIG['stage'],'status':'completed' if all(x['status']=='completed' for x in rr) else 'incomplete',
  'planned_new_images':4,'completed_new_images':len(images),'planned_updates':64,'committed_updates':sum(x['committed'] for x in costs),
  'planned_physical_conditions':30,'completed_physical_conditions':sum(x['status']=='completed' for x in rr),
  'planned_key_conditions':60,'completed_key_conditions':sum(x['status']=='completed' for x in rows),
  'planned_content_path_rows':180,'content_path_rows':len(paths),'candidate_path_rows':len(candidates),
  'core_rotated':{'planned':8,**{k:sum(bool(x.get(k,False)) for x in rotated) for k in ('direct_accept','blind_accept','oracle_accept','strict_full_chain','top2','content_gain','content_loss')}},
  'zero_angle':{k:sum(bool(x.get(k,False)) for x in positives if x['angle']==0) for k in ('direct_accept','blind_accept','oracle_accept')},
  'nulls':{'planned':50,**{k:sum(bool(x.get(k,False)) for x in nulls) for k in ('direct_accept','blind_accept','oracle_accept')}},
  'missing_or_failed':[x['case_id'] for x in rr if x['status']!='completed'],
  'threshold':c.THRESHOLD,'threshold_status':'frozen previous scalar, no calibration/FPR guarantee for new writer and acceptance rule',
  'source_unchanged':unchanged(root),'quality_review':'pending all4 new images and all3 windows',
  'scientific_status':'two-source development closure diagnosis; keyed template attribution, not arbitrary message bits',
  'automatic_expansion':False,'next_stage_executed':False}
 a.atomic_json(root/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(2,2,figsize=(11,7))
 for i,sid in enumerate(c.CONFIG['sources']):
  for route,style in [('direct','o-'),('blind','s-'),('oracle','^-')]:
   q=[x for x in paths if x['source']==sid and x['arm']=='combined' and x['key']=='main' and x['route']==route]
   axes[i,0].plot(range(5),[int(x['accepted']) if x['status']=='completed' else float('nan') for x in q],style,label=route)
   axes[i,1].plot(range(5),[x.get('content_margin') if x.get('content_margin') is not None else float('nan') for x in q],style,label=route)
  axes[i,0].set_title(sid+' content acceptance');axes[i,0].set_ylim(-.05,1.05);axes[i,0].set_yticks([0,1])
  axes[i,1].set_title(sid+' selected content margin');axes[i,1].axhline(c.THRESHOLD,color='gray',linestyle='--',label='fixed threshold')
  for ax in axes[i]:ax.set_xticks(range(5),list(map(str,c.CONFIG['angles'])));ax.set_xlabel('Attack angle (categorical grid)');ax.legend();ax.grid(alpha=.25)
 fig.tight_layout();fig.savefig(root/'closure_comparison.png',dpi=140);plt.close(fig)

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['inspect','run','report'])
 for name in ('worker','base','source'):p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--synthetic',action='store_true');args=p.parse_args();setup(args.worker);root,identity=initialize(args)
 with (root/'runtime_attempts.jsonl').open('a') as f:f.write(json.dumps({'stage':args.stage,'time':time.time(),'python':platform.python_version(),'torch':w.torch.__version__,'gpu':w.torch.cuda.get_device_name(0) if w.torch.cuda.is_available() else 'none'})+'\n')
 if args.stage=='inspect':inspect(root,args);return
 if not(root/'inspection.json').exists() or not unchanged(root):raise ValueError('Inspect first; source must remain unchanged')
 if args.stage=='run':execute(root,args)
 report(root,args)
if __name__=='__main__':main()
