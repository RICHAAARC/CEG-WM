"""RGB-only top2 marker closure; all geometry selection precedes content scoring."""
import math,time
import numpy as np
import torch
from torch.nn import functional as F
from common import core
import geometry as geo
from assets import information
from readers import suppress,synchronize
from phase_reader import PHASES
from acceptance import accept
from joint_closure import ANGLES,OFFSETS,THRESHOLD

def encode(rt,rgb):return rt.encode(core.quantize_ste(rgb))

@torch.no_grad()
def scan_shared(rt,rgb,assets_by_key):
 """Same original-view marker arithmetic; extra reference matching shares16 VAE encodes."""
 synchronize();started=time.perf_counter();h,w=rgb.shape[-2:]
 padded=F.pad(rgb,(32,32,32,32),value=128/255);points=geo.grid(*padded.shape[-2:],padded.device)
 view=geo.rotate_canvas(padded,0)  # Preserve the frozen scanner's zero-angle resampling arithmetic.
 outputs={key:{'all_candidates':[],'phase_counts':[],'reference_seed':None} for key in assets_by_key}
 for dx,dy in PHASES:
  shifted=view if dx==dy==0 else geo.sample(view,points+view.new_tensor((dx,dy)))
  field=encode(rt,shifted);fh,fw=field.shape[-2:];cols=fw-23
  windows=F.unfold(field,kernel_size=24).transpose(1,2).reshape(-1,16,24,24)
  for key,assets in assets_by_key.items():
   scores=torch.cat([assets.marker_bank(windows[k:k+64]) for k in range(0,len(windows),64)])
   refs=torch.cat([assets.reference_bank(windows[k:k+64]) for k in range(0,len(windows),64)])
   if not torch.isfinite(scores).all() or not torch.isfinite(refs).all():raise ValueError('Nonfinite scan')
   values,indices=scores.topk(2,dim=1);margins=values[:,0]-values[:,1]
   offsets=((indices[:,0]<len(assets.identities))&(margins>0)).nonzero().flatten()
   records=torch.stack((offsets,indices[offsets,0],margins[offsets],values[offsets,0],values[offsets,1]),1).cpu().tolist();count=0
   for offset,index,margin,first,second in records:
    offset,index=int(offset),int(index);point=[(offset%cols+12)*8+dx-32,(offset//cols+12)*8+dy-32]
    if not(0<=point[0]<w and 0<=point[1]<h):continue
    identity=assets.identities[index];theta=identity['channel']
    if not assets.angle_bounds[0]<=theta<=assets.angle_bounds[1]:continue
    outputs[key]['all_candidates'].append({'site':identity['site'],'channel':theta,'marker_index':index,'observed_point':point,
     'coarse_angle':theta,'scan_view_angle':0,'marker_margin':margin,'sampling_phase':[dx,dy],
     'winner_score':first,'runner_score':second});count+=1
   outputs[key]['phase_counts'].append({'phase':[dx,dy],'valid_candidates':count})
   # Direct/no-rotation baseline: locate the reference globally, never use the received center.
   offsets=torch.arange(len(windows),device=field.device);xx=(offsets%cols+12)*8+dx-32;yy=(offsets//cols+12)*8+dy-32
   valid=(xx>=84)&(xx<=w-84)&(yy>=84)&(yy<=h-84);rm=refs[:,0]-refs[:,1:].max(1).values
   masked=rm.masked_fill(~valid,float('-inf'));value,idx=masked.max(0)
   if torch.isfinite(value):
    idx=int(idx);seed={'observed_origin':[float(xx[idx]),float(yy[idx])],'reference':information(refs[idx]),'sampling_phase':[dx,dy]}
    old=outputs[key]['reference_seed']
    if old is None or seed['reference']['margin']>old['reference']['margin']:outputs[key]['reference_seed']=seed
   del scores,refs
  del field,windows
 for key,result in outputs.items():
  result['all_candidates'].sort(key=lambda x:-x['marker_margin']);result['proposals']=suppress(result['all_candidates'],2)
  result['raw_candidate_count']=len(result['all_candidates']);result['observed_size']=[w,h]
 synchronize();return outputs,{'vae_encodes':len(PHASES),'seconds':time.perf_counter()-started,
  'scope':'one shared original-view16-phase encode pass for main/wrong keys and direct-reference baseline; no angle search'}

def visible(rgb,t):
 h,w=rgb.shape[-2:];x,y=geo.ORIGIN[0]+t[0],geo.ORIGIN[1]+t[1]
 return 84<=x<=w-84 and 84<=y<=h-84

def pose_record(angle,t):
 return {'angle':float(angle),'translation':list(t),'predicted_observed_origin':geo.move(geo.ORIGIN,angle,t),
  'predicted_observed_sites':[geo.move(p,angle,t) for p in geo.SITES]}

@torch.no_grad()
def refine(rt,assets,rgb,proposal):
 best=None;best_field=None;curve=[];ties=0
 for da in ANGLES:
  angle=proposal['coarse_angle']+da
  if not assets.angle_bounds[0]<=angle<=assets.angle_bounds[1]:continue
  base=geo.translation_from_anchor(proposal['observed_point'],geo.SITES[proposal['site']],angle)
  for dy in OFFSETS:
   for dx in OFFSETS:
    t=geo.shift_translation(base,angle,dx,dy)
    if not visible(rgb,t):continue
    # Resample ORIGINAL observed RGB, not a previous angle/xy trial.
    field=encode(rt,geo.rectify(rgb,angle,t));ref=information(assets.scores(field,geo.ORIGIN,assets.reference_bank))
    row={'pose':pose_record(angle,t),'reference':ref,'angle_offset':da,'translation_offset':[dx,dy],
     'angle_boundary':abs(da)==2,'translation_boundary':abs(dx)==2 or abs(dy)==2}
    curve.append(row)
    if best is None or ref['margin']>best['reference']['margin']:best,best_field,ties=row,field,1
    elif ref['margin']==best['reference']['margin']:ties+=1
 if best is None:return {'status':'no_visible_reference_pose','proposal':proposal,'pose':None,'reference_curve':curve},None
 # No rank, angle-boundary or truth-precision prerequisite for evaluating content.
 return {'status':'pose_available','proposal':proposal,**best,'reference_ties':ties,'reference_curve':curve,
  'selection':'maximum reference margin, stable traversal tie break; content not evaluated during selection'},best_field

@torch.no_grad()
def direct(rt,assets,rgb,seed):
 if seed is None:return {'status':'no_reference_seed','pose':None,'reference':None,'content':None,'accepted':False}
 base=[seed['observed_origin'][i]-geo.ORIGIN[i] for i in range(2)];best=None;best_field=None;curve=[]
 for dy in OFFSETS:
  for dx in OFFSETS:
   t=[base[0]+dx,base[1]+dy]
   if not visible(rgb,t):continue
   field=encode(rt,geo.rectify(rgb,0,t));ref=information(assets.scores(field,geo.ORIGIN,assets.reference_bank))
   row={'pose':pose_record(0,t),'reference':ref,'offset':[dx,dy]};curve.append(row)
   if best is None or ref['margin']>best['reference']['margin']:best,best_field=row,field
 if best is None:return {'status':'no_visible_reference_pose','pose':None,'reference':None,'content':None,'accepted':False}
 content=information(assets.scores(best_field,geo.ORIGIN,assets.content_bank))
 return {'status':'read','seed':seed,**best,'reference_curve':curve,'content':content,'accepted':accept({'content':content},THRESHOLD),
  'scope':'no rotation; reference-only blind position search and translation alignment; no true origin or center assumption'}

def equivalent(p,q):
 if abs(p['angle']-q['angle'])>.5:return False
 return max(math.dist(geo.move(x,p['angle'],p['translation']),geo.move(x,q['angle'],q['translation'])) for x in (*geo.SITES,geo.ORIGIN))<=4

def pose_classes(candidates):
 """Pure geometry/reference selection, invoked BEFORE any content scores exist."""
 classes=[]
 for i,c in enumerate(candidates):
  if c.get('pose') is None:continue
  for group in classes:
   if all(equivalent(c['pose'],candidates[k]['pose']) for k in group):group.append(i);break
  else:classes.append([i])
 return [{'members':g,'representative':max(g,key=lambda i:candidates[i]['reference']['margin'])} for g in classes]

def decide(candidates,classes):
 passing=[g['representative'] for g in classes if candidates[g['representative']].get('accepted',False)]
 return {'status':'accepted' if len(passing)==1 else 'ambiguous' if passing else 'rejected',
  'accepted':len(passing)==1,'selected_index':passing[0] if len(passing)==1 else None,'passing_representatives':passing,
  'classes':classes,'selection':'one content-positive geometry class; representatives frozen by reference before content'}

@torch.no_grad()
def blind(rt,assets,rgb,scan):
 if len(scan['proposals'])>2:raise ValueError('More than fixed top2')
 candidates=[];fields=[]
 for p in scan['proposals']:
  record,field=refine(rt,assets,rgb,p);candidates.append(record);fields.append(field)
 classes=pose_classes(candidates)
 for r,field in zip(candidates,fields):
  r['content']=information(assets.scores(field,geo.ORIGIN,assets.content_bank)) if field is not None else None
  r['accepted']=accept(r,THRESHOLD)
 decision=decide(candidates,classes);idx=decision['selected_index']
 return {**decision,'candidates':candidates,'selected':candidates[idx] if idx is not None else None,
  'proposals':scan['proposals'],'raw_candidate_count':scan['raw_candidate_count']}

@torch.no_grad()
def truth_read(rt,assets_by_key,rgb,angle):
 """Evaluator-only API. Never called inside blind or direct detection."""
 field=encode(rt,geo.rectify(rgb,angle,(128,128)));result={}
 for key,assets in assets_by_key.items():
  content=information(assets.scores(field,geo.ORIGIN,assets.content_bank));ref=information(assets.scores(field,geo.ORIGIN,assets.reference_bank))
  result[key]={'pose':pose_record(angle,(128,128)),'reference':ref,'content':content,'accepted':accept({'content':content},THRESHOLD),
   'scope':'oracle evaluation only; same content preprocessing/bank/threshold'}
 return result

def assess(result,assignment,true_angle):
 """Truth enters only after all candidate paths and decisions have been frozen."""
 out=[]
 for c in result['candidates']:
  if c.get('pose') is None:out.append({'pose_available':False,'strict_geometry':False});continue
  p=c['proposal'];pose=c['pose'];ident=any(p['site']==m['site'] and p['channel']==m['channel'] for m in assignment['markers'])
  origin_error=math.dist(pose['predicted_observed_origin'],geo.move(geo.ORIGIN,true_angle,(128,128)))
  marker_error=math.dist(geo.move(geo.SITES[p['site']],pose['angle'],pose['translation']),geo.move(geo.SITES[p['site']],true_angle,(128,128)))
  angle_error=pose['angle']-true_angle
  out.append({'pose_available':True,'identity_correct':ident,'angle_error':angle_error,'origin_error_px':origin_error,
   'marker_error_px':marker_error,'strict_geometry':ident and abs(angle_error)<=.5 and origin_error<=4 and marker_error<=4})
 idx=result['selected_index'];return {'candidates':out,'selected':out[idx] if idx is not None else None,
  'strict_full_chain':bool(idx is not None and result['accepted'] and out[idx]['strict_geometry'])}
