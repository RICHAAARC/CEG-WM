"""Opt-in real-model writer and fixed-denominator capture/closure experiment."""
import argparse,csv,gzip,json,sys,time,traceback,uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent

def setup(worker,frozen):
 sys.path[:0]=[str(HERE),str(frozen),str(worker)]
 global base,w,a,m,c,r,b
 import run_closure as base
 base.setup(worker);w,a,m=base.w,base.a,base.m
 import method21 as c
 import reader21 as r
 b=r.b

def append(path,row):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')

def cases():return [dict(source=s,arm=arm,angle=float(angle),case_id=f'{s}/{arm}/{float(angle):g}') for s in c.SOURCES for arm in c.ARMS for angle in c.ANGLES]
def keys(case):return ('main','wrong')
def main_key(key):return key.endswith('main')
def has_markers(case,key):return case['arm']!='unmarked' and main_key(key)
def bank_for_case(rt,case):
 return {key:c.Assets(rt.device,master=c.old.MASTER if key=='main' else c.old.WRONG_MASTER,radius=4.5) for key in keys(case)}

def recpath(root,case):return root/'capture'/case['case_id']/'result.json'
def image_path(root,args,case):return base.old_image(args.source,case['source']) if case['arm']=='unmarked' else root/'images'/case['source']/case['arm']/'image.png'
def unchanged(root):return all(Path(p).exists() and a.sha(Path(p))==v for p,v in a.read(root/'source_snapshot.json').items())

def initialize(args):
 if args.base.resolve().is_relative_to(args.source.resolve()) or args.source.resolve().is_relative_to(args.base.resolve()):raise ValueError('Independent output required')
 if args.base.resolve().is_relative_to(args.baseline.resolve()) or args.baseline.resolve().is_relative_to(args.base.resolve()):raise ValueError('Baseline must remain outside output tree')
 identity=dict(stage=c.CONFIG['stage'],mode='synthetic_engineering_only' if args.synthetic else 'sd35_real',config=c.CONFIG,
  baseline=str(args.baseline),baseline_sha256=a.sha(args.baseline/'run.json'),source=str(args.source),source_sha256=a.sha(args.source/'run.json'),reader=dict(reference=b.r.CONFIG,visibility=b.s.CONFIG),
  code={p.name:a.sha(p) for p in HERE.glob('*.py')},frozen_code={p.name:a.sha(p) for p in args.frozen.glob('*.py')},worker_code={p.name:a.sha(p) for p in args.worker.glob('*.py')})
 identity=json.loads(json.dumps(identity));root=args.base/'runs'/a.digest(identity)[:20];root.mkdir(parents=True,exist_ok=True)
 if (root/'run.json').exists() and a.read(root/'run.json')!=identity:raise ValueError('Run identity mismatch')
 a.atomic_json(root/'run.json',identity);a.atomic_json(args.base/'latest_run.json',dict(root=str(root)))
 w.torch.set_num_threads(2 if args.synthetic else 4);w.torch.manual_seed(w.f.configuration()['seed']);return root

def inspect(root,args):
 tick=time.perf_counter();origin=a.read(args.source/'run.json')
 if not args.synthetic:
  if args.source.name!='11d258d9f4175b307e9f' or origin['mode']!='sd35_real':raise ValueError('Wrong cached source run')
  for n,h in origin['resume_code'].items():
   if a.sha(args.worker/n)!=h:raise ValueError('Worker identity drift '+n)
  if [s for s in origin['sources'] if s['id'] in c.SOURCES]!=w.sources()[2:4]:raise ValueError('Source selection changed')
 inputs=[args.source/'run.json']
 for sid in c.SOURCES:inputs.extend([args.source/'sources'/sid/'cache.pt',args.source/'sources'/sid/'complete.json',base.old_image(args.source,sid)])
 snap={str(p):a.sha(p) for p in inputs}
 if (root/'source_snapshot.json').exists():
  previous=a.read(root/'source_snapshot.json')
  if any(previous.get(p)!=h for p,h in snap.items()):raise ValueError('Source changed')
  snap={**previous,**snap}
 import baseline_reuse
 baseline_reuse.prepare(root,args,a,c,r,snap)
 a.atomic_json(root/'source_snapshot.json',snap);geometry={sid:c.geometry_check(sid) for sid in c.SOURCES};a.atomic_json(root/'public_layout.json',dict(frozen=c.LAYOUT,geometry=geometry))
 draw_layout(root)
 a.atomic_json(root/'inspection.json',dict(status='completed',new_images=8,reused_images=4,updates=128,training_encode_backward_views=3072,
  planned_angles=c.ANGLES,planned_physical_conditions=len(cases()),planned_key_conditions=sum(len(keys(x)) for x in cases()),
  backend_angles=c.BACKEND_ANGLES,planned_backend_key_conditions=140,front_end_encodes=16*360,reused_front_physical=270,
  backend_max_reference_encodes=140*2*256,scope='upper bound excludes content/direct/oracle; exact-pose scores shared',
  source_generation=False,seconds=time.perf_counter()-tick))

def draw_layout(root):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(14,7))
 for ax,sid in zip(axes,c.SOURCES):
  z=w.torch.zeros(1,1,64,64)
  assets=c.Assets('cpu',True,radius=4.5,source=sid)
  for i,spec in enumerate(c.components(assets,'nine'),1):z=c.geo.insert(z,(c.mask_for(spec,'cpu')>0).float()*i,spec['point'])
  from matplotlib.colors import ListedColormap
  palette=ListedColormap(['#f8f8f8']+[plt.cm.tab20.colors[i%20] for i in range(31)])
  ax.imshow(z[0,0].numpy(),extent=(0,512,512,0),cmap=palette,vmin=0,vmax=31,interpolation='nearest')
  for idx in assets.active_indices:
   identity=c.IDENTITIES[idx];px,py=c.POINTS[identity['site']]
   ax.text(px,py,str(identity['channel']),ha='center',va='center',fontsize=8,bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
  for i,(x,y) in enumerate(c.old.COPY_POINTS,1):ax.text(x,y,'C'+str(i),ha='center',color='red')
  ax.text(256,256,'REF',ha='center',color='white');ax.set_title(sid+' subject-priority large supports')
 fig.tight_layout();fig.savefig(root/'public_layout.png',dpi=130);plt.close(fig)

def terminal(path):return path.exists() and a.read(path).get('status') in ('completed','failed')

def archive_interrupted(path,root):
 if path.exists() and not terminal(path):
  target=root/'interrupted_reads'/uuid.uuid4().hex;target.mkdir(parents=True);target.joinpath('record.json').write_bytes(path.read_bytes())
  append(root/'interruptions.jsonl',dict(path=str(path),archive=str(target),lost_seconds=None))

def execute(root,args):
 if not unchanged(root):raise ValueError('Source changed')
 need=[(sid,arm) for sid in c.SOURCES for arm in c.NEW_ARMS if not(root/'images'/sid/arm/'complete.json').exists() and not(root/'optimization'/sid/arm/'failure.json').exists()]
 todo=[x for x in cases() if not terminal(recpath(root,x))]
 back=[x for x in cases() if x['angle'] in c.BACKEND_ANGLES and not terminal(root/'closure'/x['case_id']/'result.json')]
 if not need and not todo and not back:return
 from source_runtime import SourceDtypeRuntime
 dtype=m.load_tensor(args.source/'sources'/c.SOURCES[0]/'cache.pt')['z18'].dtype
 tick=time.perf_counter();rt=m.ToyRuntime(w.f.configuration(),transformer=bool(need)) if args.synthetic else SourceDtypeRuntime(w.f.configuration(),dtype) if need else m.Runtime(w.f.configuration(),transformer=False)
 append(root/'model_load_history.jsonl',dict(seconds=time.perf_counter()-tick,transformer_loaded=bool(need),device=str(rt.device),dtype=str(rt.dtype)))
 try:
  assets=None
  for n,(sid,arm) in enumerate(need):
   tick=time.perf_counter();dest=root/'optimization'/sid/arm;dest.mkdir(parents=True,exist_ok=True)
   try:
    cache=m.load_tensor(args.source/'sources'/sid/'cache.pt')
    if cache['z18'].dtype!=dtype:raise ValueError('Mixed source dtype')
    radius,multiplier,content=c.ARMSPECS[arm]
    assets=c.Assets(rt.device,True,radius=radius,multiplier=multiplier,source=sid)
    assets.objective='direction' if arm.startswith('direction') else 'score'
    write_arm='nine' if content else 'no_content'
    params=c.optimize(rt,cache,assets,c.assignment(sid),write_arm,dest)
    with w.torch.no_grad():
     z=cache['z18'].to(rt.device).to(rt.dtype);field,budget=c.make_field(params,z,None,write_arm,assets);rgb=rt.decode(rt.tail(field,cache));im=w.core.to_image(rgb)
    p=root/'images'/sid/arm/'image.png';m.write_image(p,im)
    a.atomic_json(p.with_name('complete.json'),dict(source=sid,arm=arm,image_sha256=a.sha(p),updates=16,budget=budget,seconds=time.perf_counter()-tick,quality_review='pending'))
    print('Image complete',sid,arm,'remaining write estimate seconds',round((time.perf_counter()-tick)*(len(need)-n-1),1),'measured extrapolation',flush=True)
    del cache,params,z,field,rgb
   except Exception as e:
    a.atomic_json(dest/'failure.json',dict(status='failed',message=str(e),no_automatic_retry=True));traceback.print_exc();m.clear()
  if hasattr(rt,'transformer'):rt.transformer=None
  del assets;m.clear();banks={arm:bank_for_case(rt,dict(arm=arm)) for arm in c.ARMS}
  for n,case in enumerate(todo):
   assets_by_key=banks[case['arm']]
   tick=time.perf_counter();path=recpath(root,case);archive_interrupted(path,root);row={**case,'status':'started_unresolved'};a.atomic_json(path,row);meter=None
   try:
    p=image_path(root,args,case)
    expected=a.read(p.with_name('complete.json'))['image_sha256'] if case['arm']!='unmarked' else a.read(root/'source_snapshot.json')[str(p)]
    if a.sha(p)!=expected:raise ValueError('Image changed')
    if w.torch.cuda.is_available():w.torch.cuda.reset_peak_memory_stats()
    meter=c.CountedRuntime(rt)
    with w.torch.no_grad():
     with w.loop.Image.open(p) as im:rgb=w.core.from_image(im,rt.device)
     received=c.observed(rgb,case['angle']);scans,lattices,cost=r.scan_shared(meter,received,assets_by_key)
     # Freeze complete blind proposals before any truth diagnostic.
     audits={k:r.audit(scans[k],lattices[k],case['angle'],has_markers(case,k),case['source']) for k in assets_by_key}
     raw=json.dumps(scans,allow_nan=False).encode();cp=path.with_name('candidates.json.gz');tmp=cp.with_suffix('.tmp');tmp.write_bytes(gzip.compress(raw));tmp.replace(cp)
     row.update(status='completed',image_sha256=expected,candidates_sha256=a.sha(cp),audits=audits,
      scans={k:{x:v for x,v in scan.items() if x!='all_candidates'} for k,scan in scans.items()},cost=cost,
      peak_allocated_bytes=w.torch.cuda.max_memory_allocated() if w.torch.cuda.is_available() else 0)
     del rgb,received,scans,lattices
   except Exception as e:row.update(status='failed',message=str(e));traceback.print_exc();m.clear()
   row['attempt_seconds']=time.perf_counter()-tick;row['logical_calls_this_attempt']=meter.counts if meter is not None else {};a.atomic_json(path,row)
   append(root/'capture_cost_history.jsonl',dict(case_id=case['case_id'],status=row['status'],seconds=row['attempt_seconds'],logical_calls=row['logical_calls_this_attempt']))
   print('Capture',n+1,'/',len(todo),case['case_id'],row['status'],'remaining estimate seconds',round(row['attempt_seconds']*(len(todo)-n-1),1),flush=True)
  for n,case in enumerate(back):
   assets_by_key=banks[case['arm']]
   tick=time.perf_counter();path=root/'closure'/case['case_id']/'result.json';archive_interrupted(path,root);row={**case,'status':'started_unresolved'};a.atomic_json(path,row);cache=None
   try:
    cap=a.read(recpath(root,case))
    if cap['status']!='completed':raise ValueError('Capture failed or missing; fixed denominator retained')
    p=image_path(root,args,case)
    if a.sha(p)!=cap['image_sha256']:raise ValueError('Saved image changed')
    with w.torch.no_grad():
     with w.loop.Image.open(p) as im:rgb=w.core.from_image(im,rt.device)
     received=c.observed(rgb,case['angle'])
     ident=dict(run=a.sha(root/'run.json'),image_sha=cap['image_sha256'],case_id=case['case_id'])
     cache=b.ViewCache(rt,assets_by_key,received,root/'view_cache'/case['case_id']/'scores.json',ident,a.read,a.atomic_json)
     detections={};audits={}
     # Run all keys/controls, regardless of whether truth says capture succeeded.
     for key in assets_by_key:
      scan=cap['scans'][key];route=b.detect(cache,key,scan['proposals']);direct=r.direct(cache,key,scan['reference_seed'])
      detections[key]=dict(blind=route,direct=direct)
     # Oracle and truth are evaluated only AFTER both blind decisions are frozen.
     attack=dict(name='angle',angle=case['angle'],crop=[0,0,768,768])
     for key in assets_by_key:
      detections[key]['oracle']=r.route_for_pose(cache,key,b.r.old.pose_record(case['angle'],(128,128)))
      scan={**cap['scans'][key],'all_candidates':[]}
      audits[key]=b.audit(detections[key]['blind'],scan,c.assignment(case['source']),attack,768,768,has_markers(case,key))
     cache.flush();row.update(status='completed',detections=detections,audits=audits,
      cost=dict(new_backend_encodes=cache.new_encodes,cache_hits=cache.hits,encode_seconds=cache.seconds,peak_allocated_bytes=w.torch.cuda.max_memory_allocated() if w.torch.cuda.is_available() else 0))
     del rgb,received
   except Exception as e:row.update(status='failed',message=str(e));traceback.print_exc();m.clear()
   finally:
    if cache is not None:cache.flush()
   row['attempt_seconds']=time.perf_counter()-tick;a.atomic_json(path,row)
   append(root/'backend_cost_history.jsonl',dict(case_id=case['case_id'],status=row['status'],seconds=row['attempt_seconds'],**row.get('cost',{})))
   print('Closure',n+1,'/',len(back),case['case_id'],row['status'],'remaining estimate seconds',round(row['attempt_seconds']*(len(back)-n-1),1),flush=True)
 finally:rt.close()

def write_csv(path,rows):
 keys=list(dict.fromkeys(k for r in rows for k in r));path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='',encoding='utf-8-sig') as f:
  writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
  for row in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})

def report(root,args):
 captures=[];channels=[];closures=[];regions=[];candidate_rows=[];missing=[]
 for case in cases():
  path=recpath(root,case);rec=a.read(path) if path.exists() else dict(status='missing')
  if rec['status']!='completed':missing.append(case['case_id'])
  for key in keys(case):
   meta={**case,'key':key};row={**meta,'status':rec['status']}
   if rec['status']=='completed':
    audit=rec['audits'][key];row.update({k:v for k,v in audit.items() if k not in ('channels','scope')})
    row.update(raw_candidate_count=rec['scans'][key]['raw_candidate_count'],**rec['cost'])
    for cr in audit['channels']:channels.append({**meta,'status':rec['status'],**cr})
   else:
    for identity in c.assignment(case['source'])['markers']:channels.append({**meta,**identity,'status':rec['status'],'message':rec.get('message','missing')})
   captures.append(row)
  if case['angle'] not in c.BACKEND_ANGLES:continue
  path=root/'closure'/case['case_id']/'result.json';rec=a.read(path) if path.exists() else dict(status='not_executed')
  for key in keys(case):
   meta={**case,'key':key};row={**meta,'status':rec['status']}
   if rec['status']=='completed':
    det=rec['detections'][key];info=rec['audits'][key]['modes']['nine'];row.update(strict_full_chain=info['strict_full_chain'],geometry=info['selected'])
    for route,value in det.items():
     decision=value['decisions']['nine'];row[route+'_accepted']=decision['accepted'];row[route+'_decision']=decision['status'];row[route+'_acceptance_type']=decision['acceptance_type']
     for i,cr in enumerate(value['candidates']):
      decision_path=decision['candidate_decisions'][i];candidate_rows.append({**meta,'route':route,'candidate':i,'selected':i==decision['selected_index'],**decision_path,'pose':cr.get('pose')})
      for slot in range(1,10):regions.append({**meta,'route':route,'candidate':i,'slot':slot,'read':str(slot) in cr['copies'],
       'predicted_readable':slot in cr['predicted_readable_copies'],'truth_retained':True,'statistics':cr['copies'].get(str(slot))})
   closures.append(row)
 for name,rows in [('capture_curves',captures),('channel_curves',channels),('closure_readout',closures),('candidate_paths',candidate_rows),('region_readout',regions)]:write_csv(root/(name+'.csv'),rows)
 positive=[x for x in captures if x['arm']!='unmarked' and x['key']=='main'];centers=[x for x in positive if x['angle'] in c.CHANNELS]
 pp=[x for x in closures if x['arm'] in c.POSITIVE_ARMS and x['key']=='main'];null=[x for x in closures if not(x['arm'] in c.POSITIVE_ARMS and x['key']=='main')]
 costs=[];images=[]
 for sid in c.SOURCES:
  for arm in c.ARMSPECS:
   p=root/'optimization'/sid/arm/'cost.json'
   if p.exists():costs.append(dict(source=sid,arm=arm,**a.read(p)))
   p=root/'images'/sid/arm/'complete.json'
   if p.exists():images.append(a.read(p))
 a.atomic_json(root/'writer_cost.json',costs)
 summary=dict(stage=c.CONFIG['stage'],mode=a.read(root/'run.json')['mode'],status='completed' if not missing and all(x['status']=='completed' for x in closures) and len(images)==12 else 'incomplete_or_failed',
  planned_new_images=8,completed_new_images=sum(x['arm'] in c.NEW_ARMS for x in images),planned_reused_images=4,completed_reused_images=sum(x['arm'] not in c.NEW_ARMS for x in images),planned_updates=128,committed_updates=sum(x['committed'] for x in costs),
  planned_physical_conditions=len(cases()),completed_physical_conditions=sum(terminal(recpath(root,x)) and a.read(recpath(root,x))['status']=='completed' for x in cases()),
  planned_key_conditions=len(captures),completed_key_conditions=sum(x['status']=='completed' for x in captures),
  marker_positive_planned=len(positive),marker_pose_compatible_top2=sum(bool(x.get('pose_compatible_top2')) for x in positive),
  channel_center_planned=len(centers),channel_center_identity_top2=sum(bool(x.get('center_identity_top2')) for x in centers),
  planned_backend_key_conditions=len(closures),completed_backend_key_conditions=sum(x['status']=='completed' for x in closures),
  core_closure_planned=len(pp),core_content_accepted=sum(bool(x.get('blind_accepted')) for x in pp),core_strict_full_chain=sum(bool(x.get('strict_full_chain')) for x in pp),
  null_planned=len(null),null_accepted=sum(bool(x.get('blind_accepted')) for x in null),
  source_unchanged=unchanged(root),source_generation=False,missing_or_failed_capture=missing,
  missing_or_failed_backend=[{k:x[k] for k in ('case_id','key','status')} for x in closures if x['status']!='completed'],
  backend_outside_fixed_subset='not_planned; not counted as passed',quality_review='pending all8 new images; prior baseline review retained',
  scientific_status='two-source fixed per-image optimizer development; no continuous coverage, calibrated FPR or one-pass generalization claim',automatic_expansion=False)
 summary['numerical_gate_pass']=bool(summary['status']=='completed' and summary['source_unchanged'] and summary['marker_pose_compatible_top2']==len(positive) and summary['channel_center_identity_top2']==len(centers) and summary['core_content_accepted']==len(pp) and summary['core_strict_full_chain']==len(pp) and summary['null_accepted']==0)
 summary['route_comparison']={arm:dict(core_planned=sum(x['arm']==arm for x in pp),
   core_content_accepted=sum(x['arm']==arm and bool(x.get('blind_accepted')) for x in pp),
   core_strict_full_chain=sum(x['arm']==arm and bool(x.get('strict_full_chain')) for x in pp),
   marker_front_planned=sum(x['arm']==arm for x in positive),
   marker_front_captured=sum(x['arm']==arm and bool(x.get('pose_compatible_top2')) for x in positive),
   wrong_planned=sum(x['arm']==arm and not main_key(x['key']) for x in closures),
   wrong_accepted=sum(x['arm']==arm and not main_key(x['key']) and bool(x.get('blind_accepted')) for x in closures)) for arm in c.ARMSPECS}
 from objective_report import enrich
 enrich(summary,captures,channels,closures,write_csv,root)
 from factorial_report import paired
 paired(channels,closures,captures,write_csv,root)
 a.atomic_json(root/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))

def main():
 parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['inspect','run','report'])
 for key in ('worker','frozen','source','base','baseline'):parser.add_argument('--'+key,type=Path,required=True)
 parser.add_argument('--synthetic',action='store_true');args=parser.parse_args();setup(args.worker,args.frozen);root=initialize(args)
 import fcntl
 with (root/'execution.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);start=time.perf_counter()
  try:
   if args.stage=='inspect':inspect(root,args)
   elif args.stage=='run':execute(root,args)
   else:report(root,args)
  finally:append(root/'execution_history.jsonl',dict(stage=args.stage,seconds=time.perf_counter()-start))

if __name__=='__main__':main()
