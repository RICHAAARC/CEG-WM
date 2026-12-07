"""CPU-only report reconstruction from frozen JSON; never load or execute a model."""
import argparse,csv,hashlib,json,math,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

EXPECTED_CODE={'capture.py':'859da5c157fb9ed1b8019b5f2bb6fc69eb9f10758a3759a154bd561c0fb44086',
 'run_capture.py':'1462807e18533990e562ae1fcc4ee2f7575c85e6965aedc6151ed177135cde92'}
SOURCES=['test03','test04','test05','test06']
STRUCTURED={'correct_candidate','strongest_false_location','nearest_phase_diagnostics','nominal_target'}

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
 tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)

def rows_for(records):
 rows=[]
 for r in records:
  row={k:r[k] for k in ('case_id','source','arm','angle','status')}
  if r['status']=='completed':
   # Exclude structural fields by meaning, even when their value is None.
   row.update({k:v for k,v in r['audit'].items() if k not in STRUCTURED and not isinstance(v,(dict,list))})
   row.update(seconds=r['cost']['seconds'],vae_encodes=r['cost']['vae_encodes'],
    peak_allocated_bytes=r['peak_allocated_bytes'],proposal_count=len(r['proposals']))
  elif r.get('message'):row['message']=r['message']
  rows.append(row)
 return rows

def write_csv(p,rows):
 # A fixed union handles completed, failed and missing rows in any order.
 fields=list(dict.fromkeys(k for row in rows for k in row))
 tmp=p.with_suffix(p.suffix+'.tmp')
 with tmp.open('w',newline='',encoding='utf-8') as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
 tmp.replace(p)

def intervals(angles):
 result=[]
 for angle in sorted(angles):
  if result and angle==result[-1][1]+1:result[-1][1]=angle
  else:result.append([angle,angle])
 return result

def summarize(records,costs,images,config,source_unchanged):
 rows=rows_for(records);curves={};common=set(config['angles'])
 for sid in SOURCES:
  q=[r for r in rows if r['source']==sid and r['arm']=='marked'];ok={r['angle'] for r in q if r.get('top2',False)}
  common&=ok;bands=intervals(ok);band=next((x for x in bands if x[0]<=45<=x[1]),None)
  curves[sid]={'completed_marked':sum(r['status']=='completed' for r in q),'target45_captured':45 in ok,
   'all_top2_intervals_on_1deg_grid':bands,'interval_containing45':band,
   'observed_symmetric_halfwidth':min(45-band[0],band[1]-45) if band else None,
   'scope':'sampled angle grid only, not continuous guarantee; edge success is censored by tested range'}
 s={'stage':config['stage'],'status':'completed' if all(r['status']=='completed' for r in records) else 'incomplete',
  'planned_conditions':88,'completed_conditions':sum(r['status']=='completed' for r in records),
  'planned_new_images':4,'completed_new_images':len(images),'committed_updates':sum(x['committed'] for x in costs),'planned_updates':64,
  'curves':curves,'source_unchanged':source_unchanged,'source_generation':False,'quality_review':'pending all four new marked images',
  'scientific_status':'four new-to-ABC45 sources; fixed per-image optimizer; no FPR, payload, precision-geometry or one-pass generalization claim',
  'automatic_expansion':False,'missing_or_failed':[r['case_id'] for r in records if r['status']!='completed'],
  'target45_captured_sources':sum(x['target45_captured'] for x in curves.values()),
  'common_top2_intervals_on_1deg_grid':intervals(common),'next_stage_executed':False}
 return s,rows

def plot(destination,rows):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(4,3,figsize=(14,12))
 for i,sid in enumerate(SOURCES):
  for arm,style in [('marked','-o'),('unmarked','--x')]:
   q=[r for r in rows if r['source']==sid and r['arm']==arm]
   axes[i,0].plot([r['angle'] for r in q],[int(r['top2']) if r['status']=='completed' else math.nan for r in q],style,label=arm)
   axes[i,2].plot([r['angle'] for r in q],[r['margin_gap'] if r.get('margin_gap') is not None else math.nan for r in q],style,label=arm)
   metrics=[('true_margin','true marker'),('highest_false_location_margin','false location')] if arm=='marked' else [('maximum_legal_margin','unmarked maximum')]
   for key,label in metrics:axes[i,1].plot([r['angle'] for r in q],[r.get(key) if r.get(key) is not None else math.nan for r in q],style,label=label)
  axes[i,0].set_title(sid+' identity + location in top2');axes[i,1].set_title(sid+' identity margins');axes[i,2].set_title(sid+' true - false margin gap')
  axes[i,0].set_ylim(-.05,1.05);axes[i,0].set_yticks([0,1])
  for ax in axes[i]:ax.set_xlabel('Attack angle (deg)');ax.set_xlim(40,50);ax.legend();ax.grid(alpha=.3)
 fig.tight_layout();fig.savefig(destination/'capture_curves.png',dpi=140);plt.close(fig)

def repair(root,synthetic=False):
 started=time.perf_counter();identity=read(root/'run.json');config=identity['config']
 if config['stage']!='ABC45_marker_only_four_source_confirmation_v1' or config['sources']!=SOURCES or config['angles']!=list(range(40,51)):
  raise ValueError('Not the frozen four-source capture run')
 if config['updates']!=16 or config['relative_l2_union']!=.048:raise ValueError('Unexpected budget')
 if not synthetic and (identity['mode']!='sd35_real' or identity['code']!=EXPECTED_CODE):raise ValueError('Unexpected original code identity')
 # No initialize/execute/optimizer/encoder path exists in this module.
 protected={root/'run.json':sha(root/'run.json')};missing=[]
 def tracked(p):
  if not p.exists():missing.append(str(p));return None
  data=p.read_bytes();protected[p]=hashlib.sha256(data).hexdigest();return json.loads(data)
 records=[]
 for sid in SOURCES:
  for arm in ('marked','unmarked'):
   for angle in config['angles']:
    case=f'{sid}/{arm}/{angle}';meta={'case_id':case,'source':sid,'arm':arm,'angle':angle}
    raw=tracked(root/'readout'/case/'result.json')
    if raw is None:r={**meta,'status':'missing'}
    elif any(raw.get(k)!=v for k,v in meta.items()):raise ValueError('Case identity mismatch: '+case)
    else:r=raw
    records.append(r)
 costs=[];images=[]
 for sid in SOURCES:
  cost=tracked(root/'optimization'/sid/'cost.json');complete=tracked(root/'images'/sid/'complete.json')
  if cost is not None:costs.append({'source':sid,**cost})
  if complete is not None:
   png=root/'images'/sid/'marked.png'
   if not png.exists() or sha(png)!=complete['image_sha256']:raise ValueError('Marked image missing or changed: '+sid)
   protected[png]=complete['image_sha256'];images.append(complete)
 snapshot=tracked(root/'source_snapshot.json')
 def check(item):
  p,expected=item;p=Path(p);return p.exists() and sha(p)==expected
 with ThreadPoolExecutor(max_workers=4) as pool:source_unchanged=bool(snapshot) and all(pool.map(check,snapshot.items()))
 if not source_unchanged:raise ValueError('Original cached source inputs changed or missing')
 def sum_log(name):
  p=root/name
  if not p.exists():return None
  data=p.read_bytes();protected[p]=hashlib.sha256(data).hexdigest()
  return sum(json.loads(line)['seconds'] for line in data.decode().splitlines() if line.strip())
 phase={'preparation_seconds_all_inspections':sum_log('preparation_cost.jsonl'),'new_source_generation_seconds':0,
  'model_load_seconds_all_attempts':sum_log('model_load_history.jsonl'),
  'committed_optimization_seconds':sum(x['seconds'] for x in costs),
  'image_render_seconds':sum(x['render_seconds'] for x in images),'image_persist_seconds':sum(x['image_persist_seconds'] for x in images),
  'write_render_and_io_seconds_completed_images':sum(x['write_and_render_seconds'] for x in images),
  'scan_seconds_completed_conditions':sum(r['cost']['seconds'] for r in records if r['status']=='completed'),
  'read_attempt_seconds_retained_records':sum(r.get('attempt_seconds',0) for r in records),
  'read_persistence_seconds_all_logged_attempts':sum_log('read_persistence_cost.jsonl'),
  'read_vae_encodes':sum(r['cost']['vae_encodes'] for r in records if r['status']=='completed'),
  'scope':'overlapping components, not additive wall time; optimize ticks exclude checkpoint persistence; write/render/IO includes it; hard-interruption lost time unknown; missing log totals are null'}
 summary,rows=summarize(records,costs,images,config,source_unchanged)
 destination=root/'report_repair_v1';destination.mkdir(exist_ok=True)
 write_csv(destination/'capture_curves.csv',rows);plot(destination,rows)
 save(destination/'writer_cost.json',costs);save(destination/'phase_costs.json',phase)
 with ThreadPoolExecutor(max_workers=4) as pool:unchanged=all(pool.map(check,protected.items()))
 if not unchanged:raise ValueError('Input changed during report repair; do not use this report')
 receipt={'stage':'ABC45_confirm4_report_only_repair_v1','source_run':str(root),'original_run_identity_unchanged':True,
  'scientific_inputs_unchanged':unchanged,'protected_files':len(protected),'missing_input_paths':missing,
  'newly_generated_images':0,'optimization_updates':0,'model_calls':0,'loaded_models':[],
  'fix':'exclude structural fields regardless of None; CSV union across all rows; retain missing scalar values',
  'seconds':time.perf_counter()-started,'repair_code_sha256':sha(Path(__file__))}
 summary['report_repair']=receipt
 save(destination/'repair_receipt.json',receipt);save(destination/'summary.json',summary)
 print('Repaired report:',destination);print(json.dumps(summary,ensure_ascii=False,indent=2))
 return destination,summary

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args();repair(args.run)
