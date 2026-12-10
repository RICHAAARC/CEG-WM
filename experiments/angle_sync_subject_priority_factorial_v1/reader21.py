"""Original-view shared encoding. Truth is used only by the separate audit."""
import math,time
import numpy as np
import torch
from torch.nn import functional as F
import method21 as c
import geometry as geo
from common import core
from readers import suppress,synchronize
from phase_reader import PHASES
from assets import information
import backend as b

def encode(rt,rgb):return rt.encode(core.quantize_ste(rgb))

@torch.no_grad()
def scan_shared(rt,rgb,assets_by_key):
 synchronize();tick=time.perf_counter();h,w=rgb.shape[-2:]
 padded=F.pad(rgb,(32,32,32,32),value=128/255);points=geo.grid(*padded.shape[-2:],padded.device)
 view=geo.rotate_canvas(padded,0)
 outputs={k:dict(all_candidates=[],phase_counts=[],reference_seed=None) for k in assets_by_key};lattices={k:[] for k in assets_by_key}
 for dx,dy in PHASES:
  shifted=view if dx==dy==0 else geo.sample(view,points+view.new_tensor((dx,dy)))
  field=encode(rt,shifted);fh,fw=field.shape[-2:];cols=fw-c.SIDE+1
  windows=F.unfold(field,kernel_size=c.SIDE).transpose(1,2).reshape(-1,16,c.SIDE,c.SIDE)
  refs_windows=F.unfold(field,kernel_size=24).transpose(1,2).reshape(-1,16,24,24)
  first=next(iter(assets_by_key.values()))
  features=[first.marker_bank.feature(windows[k:k+64]) for k in range(0,len(windows),64)]
  ref_features=[first.reference_bank.feature(refs_windows[k:k+64]) for k in range(0,len(refs_windows),64)]
  for key,assets in assets_by_key.items():
   scores=torch.cat([v@assets.marker_bank.template.T for v in features])
   refs=torch.cat([v@assets.reference_bank.template.T for v in ref_features])
   if not torch.isfinite(scores).all() or not torch.isfinite(refs).all():raise ValueError('Nonfinite scan')
   values,indices=scores.topk(2,dim=1);margins=values[:,0]-values[:,1]
   offsets=((indices[:,0]<len(assets.identities))&(margins>0)).nonzero().flatten()
   records=torch.stack((offsets,indices[offsets,0],margins[offsets],values[offsets,0],values[offsets,1]),1).cpu().tolist();count=0
   for offset,index,margin,first,second in records:
    offset,index=int(offset),int(index);point=[(offset%cols+6)*8+dx-32,(offset//cols+6)*8+dy-32]
    if not(0<=point[0]<w and 0<=point[1]<h):continue
    identity=assets.identities[index];theta=identity['channel']
    outputs[key]['all_candidates'].append(dict(site=identity['site'],channel=theta,marker_index=index,observed_point=point,
     coarse_angle=theta,scan_view_angle=0,marker_margin=margin,sampling_phase=[dx,dy],winner_score=first,runner_score=second));count+=1
   outputs[key]['phase_counts'].append(dict(phase=[dx,dy],valid_candidates=count))
   lattices[key].append(dict(phase=[dx,dy],rows=fh-c.SIDE+1,cols=cols,scores=scores.cpu().numpy()))
   rc=fw-23;offsets=torch.arange(len(refs_windows),device=field.device);xx=(offsets%rc+12)*8+dx-32;yy=(offsets//rc+12)*8+dy-32
   valid=(xx>=84)&(xx<=w-84)&(yy>=84)&(yy<=h-84);rm=refs[:,0]-refs[:,1:].max(1).values
   value,idx=rm.masked_fill(~valid,float('-inf')).max(0)
   if torch.isfinite(value):
    idx=int(idx);seed=dict(observed_origin=[float(xx[idx]),float(yy[idx])],reference=information(refs[idx]),sampling_phase=[dx,dy])
    old=outputs[key]['reference_seed']
    if old is None or seed['reference']['margin']>old['reference']['margin']:outputs[key]['reference_seed']=seed
   del scores,refs
  del field,windows,refs_windows,features,ref_features
 for scan in outputs.values():
  # Exact latest tie rule: stable score ordering of the stable margin ordering.
  scan['all_candidates'].sort(key=lambda x:-x['marker_margin'])
  scan['all_candidates'].sort(key=lambda x:-x['winner_score'])
  scan['proposals']=suppress(scan['all_candidates'],2);scan['raw_candidate_count']=len(scan['all_candidates']);scan['observed_size']=[w,h]
 synchronize()
 return outputs,lattices,dict(vae_encodes=len(PHASES),seconds=time.perf_counter()-tick,scope='one shared16-phase original-view encoding for both keys/all templates')

def full_nms(candidates):
 """Same predicate/order as suppress(), spatial hash for full audit ranks."""
 selected=[];buckets={}
 for p in candidates:
  x,y=p['observed_point'];bx,by=math.floor(x/16),math.floor(y/16);blocked=False
  for dx in (-1,0,1):
   for dy in (-1,0,1):
    for q in buckets.get((p['site'],bx+dx,by+dy),[]):
     if abs(q['coarse_angle']-p['coarse_angle'])<=2 and math.dist(q['observed_point'],p['observed_point'])<=16:blocked=True;break
    if blocked:break
   if blocked:break
  if not blocked:selected.append(p);buckets.setdefault((p['site'],bx,by),[]).append(p)
 return selected

def audit(scan,lattices,angle,has_markers,source):
 """No access from detector to this function or its outputs."""
 candidates=scan['all_candidates'];nms=full_nms(candidates);pp=scan['proposals'];rows=[]
 active=c.LAYOUT['assignments'][source]
 targets={i:c.point(c.IDENTITIES[i]['site'],angle) for i in active}
 false=[p for p in candidates if not has_markers or all(math.dist(p['observed_point'],q)>16 for q in targets.values())]
 fs=max((p['winner_score'] for p in false),default=None);fm=max((p['marker_margin'] for p in false),default=None)
 false_pose=[p for p in candidates if not has_markers or p['marker_index'] not in targets or math.dist(p['observed_point'],targets[p['marker_index']])>16]
 for idx in active:
  identity=c.IDENTITIES[idx]
  target=targets[idx]
  def matches(p):return p['marker_index']==idx and math.dist(p['observed_point'],target)<=16
  good=[p for p in candidates if matches(p)];near=[]
  for l in lattices:
   dx,dy=l['phase'];x=round((target[0]-dx+32)/8-6);y=round((target[1]-dy+32)/8-6)
   if not(0<=x<l['cols'] and 0<=y<l['rows']):continue
   values=l['scores'][y*l['cols']+x];other=np.delete(values,idx)
   near.append(dict(phase=[dx,dy],target_score=float(values[idx]),target_margin=float(values[idx]-other.max()),identity_rank=1+int((other>=values[idx]).sum())))
  ts=max((p['winner_score'] for p in good),default=None);tm=max((p['marker_margin'] for p in good),default=None)
  rows.append(dict(**identity,nominal_top2=any(matches(p) for p in pp),top2=has_markers and any(matches(p) for p in pp),
   label_compatible=abs(angle-identity['channel'])<=2,first_correct_raw_rank=next((i+1 for i,p in enumerate(candidates) if matches(p)),None),
   first_correct_nms_rank=next((i+1 for i,p in enumerate(nms) if matches(p)),None),true_score=ts,true_margin=tm,
   highest_false_location_score=fs,highest_false_location_margin=fm,score_gap=ts-fs if ts is not None and fs is not None else None,
   margin_gap=tm-fm if tm is not None and fm is not None else None,nearest_phase_diagnostics=near,
   best_nearest_phase_diagnostic=max(near,key=lambda v:v['target_margin']) if near else None,
   correct_candidate_location_error_px=math.dist(good[0]['observed_point'],target) if good else None))
 real_off_direction=[p for p in pp if has_markers and p['marker_index'] in targets and math.dist(p['observed_point'],targets[p['marker_index']])<=16 and abs(angle-p['channel'])>2]
 all_off_direction=[p for p in candidates if has_markers and p['marker_index'] in targets and math.dist(p['observed_point'],targets[p['marker_index']])<=16 and abs(angle-p['channel'])>2]
 return dict(highest_real_off_direction_score=max((p['winner_score'] for p in all_off_direction),default=None),highest_real_off_direction_margin=max((p['marker_margin'] for p in all_off_direction),default=None),off_direction_real_top2=real_off_direction,channels=rows,any_top2=any(x['top2'] for x in rows),pose_compatible_top2=any(x['top2'] and x['label_compatible'] for x in rows),
  center_identity_top2=next((x['top2'] for x in rows if x['channel']==angle),None),
  highest_false_location_score=fs,highest_false_location_margin=fm,maximum_legal_score=max((p['winner_score'] for p in candidates),default=None),
  highest_false_identity_or_location_score=max((p['winner_score'] for p in false_pose),default=None),
  highest_false_identity_or_location_margin=max((p['marker_margin'] for p in false_pose),default=None),
  scope='post-detection only; best phase uses truth, never candidate selection; null candidate responses are not FPR')

def route_for_pose(cache,key,pose):
 rec=dict(pose=pose,reference=None)
 b.r.visibility_before_content([rec],cache.rgb.shape[-1],cache.rgb.shape[-2])
 rec['support_visibility']=b.s.visibility(pose,cache.rgb.shape[-1],cache.rgb.shape[-2])
 rec['predicted_readable_copies']=[v['slot'] for v in rec['support_visibility'] if v['readable']]
 rec['copies']=cache.content(pose,key,rec['predicted_readable_copies']) if rec['predicted_readable_copies'] else {}
 classes=[dict(members=[0],representative=0)]
 return dict(candidates=[rec],classes=classes,decisions={'nine':b.r.decide([rec],classes,'nine')})

def direct(cache,key,seed):
 if seed is None:return dict(candidates=[],classes=[],decisions={'nine':b.r.decide([],[],'nine')})
 best=None;base=[seed['observed_origin'][i]-geo.ORIGIN[i] for i in range(2)];curve=[]
 for dy in b.r.old.OFFSETS:
  for dx in b.r.old.OFFSETS:
   t=[base[0]+dx,base[1]+dy]
   if not b.r.old.visible(cache.rgb,t):continue
   pose=b.r.old.pose_record(0,t);ref=cache.reference(pose,key);row=dict(pose=pose,reference=ref);curve.append(row)
   if best is None or ref['margin']>best['reference']['margin']:best=row
 if best is None:return dict(candidates=[],classes=[],decisions={'nine':b.r.decide([],[],'nine')})
 out=route_for_pose(cache,key,best['pose']);out['candidates'][0].update(reference=best['reference'],reference_curve=curve)
 return out
