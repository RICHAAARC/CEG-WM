"""Four preselected caches, four new marker images, 88 original-view blind scans."""
import argparse,json,platform,shutil,sys,time,uuid,traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent

def setup(worker):
 sys.path.insert(0,str(worker))
 global w,c,a,m
 import run_confirmation as w
 import capture as c
 a,m=w.a,w.m

def cases():return [{'source':x['source'],'arm':arm,'angle':angle,'case_id':f'{x["source"]}/{arm}/{angle}'} for x in c.CONFIG['assignments'] for arm in ('marked','unmarked') for angle in c.CONFIG['angles']]
def path(root,case):return root/'readout'/case['case_id']/'result.json'
def old_image(source,sid):return source/'ABC_spatial/images'/sid/'unmarked/image.png'
def image_path(root,source,case):return root/'images'/case['source']/'marked.png' if case['arm']=='marked' else old_image(source,case['source'])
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
 started=time.perf_counter()
 original=a.read(args.source/'run.json')
 if not args.synthetic:
  if args.source.name!='11d258d9f4175b307e9f' or original['mode']!='sd35_real':raise ValueError('Wrong saved cache run')
  for name,sha in original['resume_code'].items():
   if a.sha(args.worker/name)!=sha:raise ValueError('Frozen CEG worker changed: '+name)
  if [s['id'] for s in original['sources'][2:6]]!=c.CONFIG['sources']:raise ValueError('Fixed next-four source selection mismatch')
 roster=original['sources'];selected=[s for s in roster if s['id'] in c.CONFIG['sources']]
 if len(selected)!=4 or [s['id'] for s in selected]!=c.CONFIG['sources']:raise ValueError('Four fixed sources required')
 for key in ('id','seed','prompt'):
  if len({s[key] for s in roster[:6]})!=6:raise ValueError('Source ID/seed/prompt overlap with development or within confirmation')
 if not args.synthetic:
  frozen=w.sources()[2:6]
  if selected!=frozen:raise ValueError('Cached roster differs from frozen public roster')
  for s in selected:
   if a.read(args.source/'sources'/s['id']/'complete.json')['source']!=s:raise ValueError('Cache source metadata mismatch')
 inputs=[args.source/'run.json']
 for sid in c.CONFIG['sources']:inputs.extend([args.source/'sources'/sid/'cache.pt',args.source/'sources'/sid/'complete.json',old_image(args.source,sid)])
 snap={str(p):a.sha(p) for p in inputs};dest=root/'source_snapshot.json'
 if dest.exists() and a.read(dest)!=snap:raise ValueError('Source inputs changed')
 a.atomic_json(dest,snap);a.atomic_json(root/'support_geometry.json',c.support_geometry())
 a.atomic_json(root/'inspection.json',{'status':'completed','sources':c.CONFIG['sources'],'planned_new_images':4,
  'planned_updates':64,'planned_reads':88,'source_generation':False,'support_clipping_excluded':True,
  'source_selection_independent_of_outcomes':True,'ids_seeds_prompts_disjoint_from_test01_test02':True,
  'source_scope':c.CONFIG['source_scope'],
  'budget_note':c.CONFIG['budget_denominator'],'source_roster':[s for s in original.get('sources',[]) if s['id'] in c.CONFIG['sources']]})
 with (root/'preparation_cost.jsonl').open('a') as f:f.write(json.dumps({'seconds':time.perf_counter()-started,'source_generation_seconds':0,'scope':'metadata validation, existing-file hash reads and inspection writes; previous source generation excluded'})+'\n')

def unchanged(root):return all(Path(p).exists() and a.sha(Path(p))==sha for p,sha in a.read(root/'source_snapshot.json').items())

def pending(root):
 todo=[]
 for x in cases():
  p=path(root,x)
  if not p.exists():todo.append(x);continue
  r=a.read(p)
  if r['case_id']!=x['case_id']:raise ValueError('Saved case mismatch')
  if r['status'] in ('completed','failed'):continue
  if r['status']!='started_unresolved':raise ValueError('Unknown record status')
  archive=root/'interrupted_reads'/uuid.uuid4().hex;archive.mkdir(parents=True)
  shutil.copyfile(p,archive/'result.json')
  if a.sha(p)!=a.sha(archive/'result.json'):raise ValueError('Archive mismatch')
  a.atomic_json(archive/'event.json',{'case_id':x['case_id'],'lost_seconds':None,'reason':'interrupted read, same frozen retry'})
  p.unlink();todo.append(x)
 return todo

def execute(root,args):
 source=args.source;assignments=c.CONFIG['assignments']
 need=[x for x in assignments if not (root/'images'/x['source']/'complete.json').exists() and not (root/'optimization'/x['source']/'failure.json').exists()]
 todo=pending(root)
 if not need and not todo:return
 dtype=m.load_tensor(source/'sources'/c.CONFIG['sources'][0]/'cache.pt')['z18'].dtype
 from source_runtime import SourceDtypeRuntime
 started=time.perf_counter()
 rt=m.ToyRuntime(w.f.configuration(),transformer=bool(need)) if args.synthetic else SourceDtypeRuntime(w.f.configuration(),dtype) if need else m.Runtime(w.f.configuration(),transformer=False)
 load_cost={'seconds':time.perf_counter()-started,'transformer_loaded':bool(need),'vae_loaded_once_this_attempt':True}
 a.atomic_json(root/'model_load.json',load_cost)
 with (root/'model_load_history.jsonl').open('a') as f:f.write(json.dumps(load_cost)+'\n')
 try:
  assets=c.Assets45(rt.device,training=True)
  for number,x in enumerate(need):
   sid=x['source'];dest=root/'optimization'/sid;dest.mkdir(parents=True,exist_ok=True);tick=time.perf_counter()
   try:
    cache=m.load_tensor(source/'sources'/sid/'cache.pt')
    if cache['z18'].dtype!=dtype:raise ValueError('Source dtype mismatch')
    params=c.optimize(rt,cache,assets,x,dest)
    render_started=time.perf_counter()
    with w.torch.no_grad():
     z=cache['z18'].to(rt.device).to(rt.dtype);field,budget=c.make_field(params,z,x['site']);rgb=rt.decode(rt.tail(field,cache));im=w.core.to_image(rgb)
    c.synchronize();render_seconds=time.perf_counter()-render_started;persist_started=time.perf_counter()
    target=root/'images'/sid/'marked.png';m.write_image(target,im)
    a.atomic_json(target.with_name('complete.json'),{'source':sid,'image_sha256':a.sha(target),'budget':budget,'updates':16,
     'render_calls':{'tail':1,'decode':1},'render_seconds':render_seconds,'image_persist_seconds':time.perf_counter()-persist_started,
     'write_and_render_seconds':time.perf_counter()-tick,'naturalness_review':'pending'})
    print('Image complete:',sid,'remaining writing estimate seconds:',round((time.perf_counter()-tick)*(len(need)-number-1),1),'; reading ETA available after first measured condition',flush=True)
    del cache,params,z,field,rgb
   except Exception as e:
    a.atomic_json(dest/'failure.json',{'status':'failed','message':str(e),'no_auto_extra_updates':True});traceback.print_exc()
  # Keep the same VAE; drop only the transformer before whole-image scans.
  if hasattr(rt,'transformer'):rt.transformer=None
  m.clear();del assets;assets=c.Assets45(rt.device,training=False)
  for i,x in enumerate(todo):
   dest=path(root,x);row={**x,'status':'started_unresolved'};a.atomic_json(dest,row);tick=time.perf_counter()
   try:
    p=image_path(root,source,x)
    if x['arm']=='marked':
     if not p.with_name('complete.json').exists():raise ValueError('Missing marked image; failed writer retained')
     expected=a.read(p.with_name('complete.json'))['image_sha256']
    else:expected=a.read(root/'source_snapshot.json')[str(p)]
    if a.sha(p)!=expected:raise ValueError('Image changed')
    if w.torch.cuda.is_available():w.torch.cuda.reset_peak_memory_stats()
    with w.torch.no_grad():
     with w.loop.Image.open(p) as im:rgb=w.core.from_image(im,rt.device)
     received=c.observed(rgb,x['angle'])
     # Frozen detector gets only received RGB and the full public codebook.
     scan,lattices=c.ObjectiveScanner(rt,assets).scan(received)
     assignment=next(y for y in assignments if y['source']==x['source'])
     evaluated=c.audit(scan,lattices,assignment,x['angle'],assets)
    row.update(status='completed',audit=evaluated,proposals=scan['proposals'],raw_candidate_count=scan['raw_candidate_count'],
     phase_counts=scan['phase_counts'],cost=scan['cost'],image_sha256=expected,
     peak_allocated_bytes=w.torch.cuda.max_memory_allocated() if w.torch.cuda.is_available() else 0)
    del rgb,received,scan,lattices
   except Exception as e:row.update(status='failed',message=str(e));traceback.print_exc();m.clear()
   row['attempt_seconds']=time.perf_counter()-tick;persist_started=time.perf_counter();a.atomic_json(dest,row)
   a.atomic_json(root/'read_progress.json',{'processed_this_attempt':i+1,'remaining_this_attempt':len(todo)-i-1,'last_case':x['case_id'],'status':row['status'],'time':time.time()})
   with (root/'read_persistence_cost.jsonl').open('a') as f:f.write(json.dumps({'case_id':x['case_id'],'seconds':time.perf_counter()-persist_started,'scope':'result and progress serialization/write; cloud sync completion not timed'})+'\n')
   print('Read',x['case_id'],row['status'],'remaining estimate seconds',round(row['attempt_seconds']*(len(todo)-i-1),1),'single-condition extrapolation, not a guarantee',flush=True)
 finally:rt.close()

def intervals(angles):
 out=[]
 for angle in sorted(angles):
  if out and angle==out[-1][-1]+1:out[-1].append(angle)
  else:out.append([angle])
 return [[v[0],v[-1]] for v in out]

def report(root,args):
 rr=read_records(root);rows=[];curves={};costs=[]
 for r in rr:
  row={k:r[k] for k in ('case_id','source','arm','angle','status')}
  if r['status']=='completed':
   row.update({k:v for k,v in r['audit'].items() if not isinstance(v,(dict,list))})
   row.update(seconds=r['cost']['seconds'],vae_encodes=r['cost']['vae_encodes'],peak_allocated_bytes=r['peak_allocated_bytes'],proposal_count=len(r['proposals']))
  rows.append(row)
 w.b.write_csv(root/'capture_curves.csv',rows)
 for sid in c.CONFIG['sources']:
  q=[r for r in rows if r['source']==sid and r['arm']=='marked'];ok=[r['angle'] for r in q if r.get('top2',False)]
  bands=intervals(ok);band=next((x for x in bands if x[0]<=45<=x[1]),None)
  curves[sid]={'completed_marked':sum(r['status']=='completed' for r in q),'target45_captured':45 in ok,
   'all_top2_intervals_on_1deg_grid':bands,'interval_containing45':band,'observed_symmetric_halfwidth':min(45-band[0],band[1]-45) if band else None,
   'scope':'sampled angle grid only, not continuous guarantee; edge success is censored by tested range'}
  p=root/'optimization'/sid/'cost.json'
  if p.exists():costs.append({'source':sid,**a.read(p)})
 a.atomic_json(root/'writer_cost.json',costs)
 def sum_log(name):
  p=root/name
  return sum(json.loads(line)['seconds'] for line in p.read_text().splitlines() if line.strip()) if p.exists() else 0
 images=[a.read(root/'images'/sid/'complete.json') for sid in c.CONFIG['sources'] if (root/'images'/sid/'complete.json').exists()]
 a.atomic_json(root/'phase_costs.json',{
  'preparation_seconds_all_inspections':sum_log('preparation_cost.jsonl'),'new_source_generation_seconds':0,
  'model_load_seconds_all_attempts':sum_log('model_load_history.jsonl'),
  'committed_optimization_seconds':sum(x['seconds'] for x in costs),
  'image_render_seconds':sum(x['render_seconds'] for x in images),
  'image_persist_seconds':sum(x['image_persist_seconds'] for x in images),
  'write_render_and_io_seconds_completed_images':sum(x['write_and_render_seconds'] for x in images),
  'scan_seconds_completed_conditions':sum(r['cost']['seconds'] for r in rr if r['status']=='completed'),
  'read_attempt_seconds_retained_records':sum(r.get('attempt_seconds',0) for r in rr),
  'read_persistence_seconds_all_logged_attempts':sum_log('read_persistence_cost.jsonl'),
  'read_vae_encodes':sum(r['cost']['vae_encodes'] for r in rr if r['status']=='completed'),
  'scope':'overlapping components, not additive wall time; optimize ticks exclude checkpoint persistence; write/render/IO includes it; hard-interruption lost time remains unknown; Drive cloud-sync completion not measurable here'})
 s={'stage':c.CONFIG['stage'],'status':'completed' if all(r['status']=='completed' for r in rr) else 'incomplete',
  'planned_conditions':88,'completed_conditions':sum(r['status']=='completed' for r in rr),
  'planned_new_images':4,'completed_new_images':sum((root/'images'/sid/'complete.json').exists() for sid in c.CONFIG['sources']),
  'committed_updates':sum(x['committed'] for x in costs),'planned_updates':64,'curves':curves,
  'source_unchanged':unchanged(root),'source_generation':False,'quality_review':'pending all four new marked images',
  'scientific_status':'four new-to-ABC45 sources; fixed per-image optimizer; no FPR, payload, precision-geometry or one-pass generalization claim',
  'automatic_expansion':False,'missing_or_failed':[r['case_id'] for r in rr if r['status']!='completed']}
 common=set(c.CONFIG['angles'])
 for sid in c.CONFIG['sources']:common&={r['angle'] for r in rows if r['source']==sid and r['arm']=='marked' and r.get('top2',False)}
 s['target45_captured_sources']=sum(x['target45_captured'] for x in curves.values())
 s['common_top2_intervals_on_1deg_grid']=intervals(common)
 s['next_stage_executed']=False
 a.atomic_json(root/'summary.json',s);print(json.dumps(s,ensure_ascii=False,indent=2))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(4,3,figsize=(14,12))
 for i,sid in enumerate(c.CONFIG['sources']):
  for arm,style in [('marked','-o'),('unmarked','--x')]:
   q=[r for r in rows if r['source']==sid and r['arm']==arm]
   axes[i,0].plot([r['angle'] for r in q],[int(r['top2']) if r['status']=='completed' else float('nan') for r in q],style,label=arm)
   axes[i,2].plot([r['angle'] for r in q],[r['margin_gap'] if r.get('margin_gap') is not None else float('nan') for r in q],style,label=arm)
   metrics=[('true_margin','true marker'),('highest_false_location_margin','false location')] if arm=='marked' else [('maximum_legal_margin','unmarked maximum')]
   for key,label in metrics:axes[i,1].plot([r['angle'] for r in q],[r.get(key) if r.get(key) is not None else float('nan') for r in q],style,label=label)
  axes[i,0].set_title(sid+' identity + location in top2');axes[i,1].set_title(sid+' identity margins');axes[i,2].set_title(sid+' true - false margin gap')
  axes[i,0].set_ylim(-.05,1.05);axes[i,0].set_yticks([0,1])
  for ax in axes[i]:ax.set_xlabel('Attack angle (deg)');ax.set_xlim(40,50);ax.legend();ax.grid(alpha=.3)
 fig.tight_layout();fig.savefig(root/'capture_curves.png',dpi=140);plt.close(fig)

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['inspect','run','report'])
 for name in ('worker','base','source'):p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--synthetic',action='store_true');args=p.parse_args();setup(args.worker);root,identity=initialize(args)
 with (root/'runtime_attempts.jsonl').open('a') as f:f.write(json.dumps({'stage':args.stage,'time':time.time(),'python':platform.python_version(),'torch':w.torch.__version__,'gpu':w.torch.cuda.get_device_name(0) if w.torch.cuda.is_available() else 'none'})+'\n')
 if args.stage=='inspect':inspect(root,args);return
 if not (root/'inspection.json').exists() or not unchanged(root):raise ValueError('Inspect first; original inputs must remain unchanged')
 if args.stage=='run':execute(root,args)
 report(root,args)
if __name__=='__main__':main()
