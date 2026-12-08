"""Two distinct spatial anchors with neighboring direction labels; no closure backend."""
import math,time
import numpy as np
import torch
from torch.nn import functional as F
from common import a,core,j,m
import geometry as geo
from matched_assets import Assets as MatchedAssets,MASTER
from spatial_writer import CountedRuntime,score_margins
from spatial_reader import ObjectiveScanner
from readers import suppress,synchronize

CONFIG={'stage':'ABC_adjacent_45_47_dual_marker_v1','sources':['test03','test04'],
 'assignments':[
  {'source':'test03','markers':[{'site':0,'channel':45},{'site':1,'channel':47}]},
  {'source':'test04','markers':[{'site':1,'channel':45},{'site':0,'channel':47}]}],
 'arms':['single45','single47','dual','unmarked'],'angles':list(range(43,50)),
 'source_scope':'predeclared first two four-source confirmation entries; development stress comparison, not independent TEST',
 'layout':'two disjoint original 24x24 latent marker windows at (128,128),(384,128); no origin marker',
 'relative_l2_union':.048,'updates':16,'learning_rate':.08,'identity_margin':.015,'spatial_margin':.015,
 'spatial_weight':1.,'exclusion_radius_px':16.,'canvas_side':768,'padding_each_side':128,'fill':128/255,
 'budget_denominator':'host norm over union of both fixed noncentral 24x24 windows, identical for every arm; differs from old marker+origin denominator',
 'allocation':'single uses whole cap; dual equal squared-norm shares, amplitude cap/sqrt(2); one joint optimizer, 16 updates total',
 'initialization':'matching original keyed carriers times96, no previous optimized checkpoint',
 'codebook':'4 distinct original carriers: legacy +10->45, -10->47, at both sites; TRAIN8/EVAL32 unchanged; all arms use same bank',
 'training_views':'each active channel at its own cancellation center; mean per-view rank+spatial loss; no intermediate-angle fitting',
 'spatial_objective':'false-location competition excludes all active true-location disks; another active marker is not a false peak',
 'reader_views':[0],'reader_phases':16,'max_proposals':2,'capture_radius_px':16.,
 'automatic_expansion':False}

class Assets(MatchedAssets):
 def __init__(self,device,training=False):
  super().__init__(device,'ABC',MASTER,training)
  self.identities=[{'site':s,'channel':c} for s in range(2) for c in (47,45)]
  self.angle_bounds=(-90.,90.);self.scan_angles=(0,)

def active_markers(assignment,arm):
 if arm=='unmarked':return []
 if arm=='dual':return assignment['markers']
 if arm in ('single45','single47'):return [x for x in assignment['markers'] if x['channel']==int(arm[6:])]
 raise ValueError(arm)

def observed(rgb,angle):
 if rgb.shape[-2:]!=(512,512):raise ValueError('Expected 512 RGB')
 return core.quantize_ste(geo.rotate_canvas(F.pad(rgb,(128,128,128,128),value=128/255),angle))

def point(site,angle):return [x+128 for x in geo.move(geo.SITES[site],angle)]

def support_geometry():
 rows=[]
 for site in range(2):
  for angle in CONFIG['angles']:
   corners=[geo.move((geo.SITES[site][0]+dx,geo.SITES[site][1]+dy),angle,(128,128)) for dx in (-96,96) for dy in (-96,96)]
   full=[geo.move((x,y),angle,(128,128)) for x in (0,512) for y in (0,512)]
   ok=all(0<=x<=768 and 0<=y<=768 for x,y in corners+full)
   if not ok:raise ValueError('Nominal marker or original frame clipped')
   rows.append({'site':site,'angle':angle,'support_inside':ok,'edge_clearance':min(min(x,y,768-x,768-y) for x,y in corners)})
 return rows

def union_mask(z):
 mask=torch.zeros_like(z[:,:1],dtype=torch.bool)
 for site in geo.SITES:
  x,y=(int(v/8) for v in site);mask[...,y-12:y+12,x-12:x+12]=True
 return mask

def make_field(parameters,z,markers):
 if len(parameters)!=len(markers) or not markers:raise ValueError('Active parameters mismatch')
 window=geo.support(z.device);units=[]
 for param,marker in zip(parameters,markers):
  unit=core.unit(core.rotate(param[None]*window,-marker['channel'])*window)
  units.append(geo.insert(torch.zeros_like(z,dtype=torch.float32),unit,geo.SITES[marker['site']]))
 # Disjoint windows ensure equal unit norms mean equal squared-norm shares.
 delta=sum(units)/math.sqrt(len(units));denominator=(z.float()*union_mask(z)).norm();limit=denominator*.048
 alpha=limit/delta.norm().clamp_min(1e-12)
 for _ in range(10):
  field=(z.float()+alpha*delta).to(z.dtype);actual=field.float()-z.float();n=actual.norm()
  if float(n.detach())<=float(limit.detach())*(1+1e-6):
   local={str(s):float(geo.patch(actual,site).norm().detach()) for s,site in enumerate(geo.SITES)}
   return field,{'relative_l2_union':float((n/denominator).detach()),'global_relative_l2':float((n/z.float().norm()).detach()),
    'host_union_norm':float(denominator.detach()),'site_delta_norms':local,
    'site_energy_shares':{s:v*v/max(float(n.detach())**2,1e-20) for s,v in local.items()},'union_latent_pixels':int(union_mask(z).sum())}
  alpha=alpha*min(1.,float(limit.detach())/float(n.detach())*.995)
 raise ValueError('Stored-dtype union budget exceeded')

def spatial_competition(field,assets,target,index,active_points):
 if assets.marker_bank.carriers.shape[0]!=len(assets.identities)+8:raise ValueError('TRAIN bank required')
 windows=F.unfold(field,kernel_size=24).transpose(1,2).reshape(-1,16,24,24)
 scores=torch.cat([assets.marker_bank(windows[k:k+64]) for k in range(0,len(windows),64)])
 cols=field.shape[-1]-23;offsets=torch.arange(len(windows),device=field.device)
 points=torch.stack(((offsets%cols+12)*8,(offsets//cols+12)*8),1)
 outside=torch.ones(len(windows),device=field.device,dtype=torch.bool)
 for p in active_points:outside &= (points-torch.as_tensor(p,device=field.device,dtype=field.dtype)).square().sum(1)>16**2
 margins,legal=score_margins(scores,len(assets.identities));eligible=outside&legal&(margins>0)
 highest=torch.where(eligible,margins,torch.zeros_like(margins)).max()
 local=assets.scores(field,target,assets.marker_bank);other=torch.cat((local[:index],local[index+1:]));gap=local[index]-other.max()
 loss=F.relu(.015+highest-gap)
 return loss,{'target_score':float(local[index].detach()),'target_margin':float(gap.detach()),
  'highest_false_location_margin':float(highest.detach()),'excluded_active_locations':len(active_points),'eligible_false_windows':int(eligible.sum())}

def optimize(rt,cache,assets,assignment,arm,dest):
 markers=active_markers(assignment,arm);dest.mkdir(parents=True,exist_ok=True);ck=dest/'checkpoint.pt';ledger=dest/'attempts.json'
 params=torch.nn.Parameter(torch.cat([assets.carrier(assets.keys[assets.identity_index(x['site'],x['channel'])])*96 for x in markers]))
 opt=torch.optim.Adam([params],lr=.08);done=[];logs=[];costs=[]
 if ck.exists():
  state=m.load_tensor(ck);params.data.copy_(state['parameters'].to(rt.device));opt.load_state_dict(state['optimizer'])
  done,logs,costs=state['completed'],state['logs'],state['costs']
 reserved=a.read(ledger)['reserved'] if ledger.exists() else 0
 if done!=list(range(len(done))) or reserved!=len(done):raise ValueError('Uncommitted write attempt retained; no automatic update17')
 z=cache['z18'].to(rt.device).to(rt.dtype);meter=CountedRuntime(rt)
 if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
 try:
  while len(done)<16:
   step=m.reserve(ledger,16);tick=time.perf_counter();before=dict(meter.counts);opt.zero_grad(set_to_none=True)
   field,budget=make_field(params,z,markers);rgb=core.quantize_ste(meter.decode(meter.tail(field,cache)))
   leaf=rgb.detach().requires_grad_(True);details=[]
   for marker in markers:
    angle=marker['channel'];encoded=meter.encode(observed(leaf,angle));target=point(marker['site'],angle)
    index=assets.identity_index(marker['site'],marker['channel']);scores=assets.scores(encoded,target,assets.marker_bank)
    local=j.rank_loss(scores,index,.015);extra,info=spatial_competition(encoded,assets,target,index,[point(x['site'],angle) for x in markers])
    loss=(local+extra)/len(markers)
    if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
    loss.backward();details.append({'channel':angle,'weighted_loss':float(loss.detach()),**info})
    del encoded,scores,local,extra,loss
   if leaf.grad is None or not torch.isfinite(leaf.grad).all():raise ValueError('Invalid leaf gradient')
   rgb.backward(leaf.grad)
   if params.grad is None or not torch.isfinite(params.grad).all():raise ValueError('Invalid parameter gradient')
   opt.step()
   if not torch.isfinite(params).all():raise ValueError('Nonfinite parameters')
   synchronize();costs.append({**{k:meter.counts[k]-before[k] for k in before},'seconds':time.perf_counter()-tick})
   logs.append({'step':step,'view_losses':details,**budget});done.append(step)
   m.save_tensor(ck,{'parameters':params.detach().cpu(),'optimizer':opt.state_dict(),'completed':done,'logs':logs,'costs':costs})
   a.atomic_json(dest/'progress.json',{'completed':len(done),'planned':16,'last_step_seconds':costs[-1]['seconds']})
   print('Write',assignment['source'],arm,len(done),'/16',flush=True);del rgb,leaf,field
 finally:
  a.atomic_json(dest/'cost.json',{'committed':len(done),'reserved':a.read(ledger)['reserved'] if ledger.exists() else 0,
   'seconds':sum(x['seconds'] for x in costs),'logical_calls':{k:sum(x[k] for x in costs) for k in ('encode','decode','tail')},
   'peak_allocated_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
   'scope':'one joint16-step optimizer; dual has two encode/backward views per step; checkpoint recomputation in elapsed time','updates':logs})
 return params.detach()

def audit(scan,lattices,assignment,arm,angle,assets):
 active=active_markers(assignment,arm);nominal=assignment['markers']
 targets={x['channel']:point(x['site'],angle) for x in nominal};indices={x['channel']:assets.identity_index(x['site'],x['channel']) for x in nominal}
 def matches(c,x):return c['marker_index']==indices[x['channel']] and math.dist(c['observed_point'],targets[x['channel']])<=16
 candidates=scan['all_candidates'];nms=suppress(candidates);proposals=scan['proposals']
 # Null nominal locations are diagnostics only, never an acceptance rule.
 exclusion=active or nominal
 false=[c for c in candidates if all(math.dist(c['observed_point'],targets[x['channel']])>16 for x in exclusion)]
 false_pose=[c for c in candidates if not any(matches(c,x) for x in active)]
 fake=false[0] if false else None;max_false_score=max((x['winner_score'] for x in false),default=None)
 channel_rows=[]
 for marker in nominal:
  channel=marker['channel'];idx=indices[channel];target=targets[channel];good=[c for c in candidates if matches(c,marker)];true=good[0] if good else None
  near=[]
  for l in lattices:
   dx,dy=l['phase'];x=round((target[0]-dx+32)/8-12);y=round((target[1]-dy+32)/8-12)
   if not(0<=x<l['cols'] and 0<=y<l['rows']):continue
   scores=l['scores'][y*l['cols']+x];other=np.delete(scores,idx)
   near.append({'phase':[dx,dy],'target_score':float(scores[idx]),'target_margin':float(scores[idx]-other.max()),'identity_rank':1+int((other>=scores[idx]).sum())})
  channel_rows.append({'channel':channel,'site':marker['site'],'active':marker in active,
   'top1':bool(proposals and matches(proposals[0],marker)),'top2':any(matches(c,marker) for c in proposals),
   'first_correct_raw_rank':next((i+1 for i,c in enumerate(candidates) if matches(c,marker)),None),
   'first_correct_nms_rank':next((i+1 for i,c in enumerate(nms) if matches(c,marker)),None),
   'true_margin':true['marker_margin'] if true else None,'true_score':true['winner_score'] if true else None,
   'highest_false_location_margin':fake['marker_margin'] if fake else None,'highest_false_location_score':max_false_score,
   'margin_gap':true['marker_margin']-fake['marker_margin'] if true and fake else None,
   'score_gap':true['winner_score']-max_false_score if true and max_false_score is not None else None,
   'correct_candidate_location_error_px':math.dist(true['observed_point'],target) if true else None,
   'angle_label_error':channel-angle,'correct_candidate':true,'nearest_phase_diagnostics':near})
 hits=[x for x in channel_rows if x['active'] and x['top2']]
 return {'channels':channel_rows,'any_active_top2':bool(hits),'all_active_top2':bool(active) and len(hits)==len(active),
  'active_channels_captured':[x['channel'] for x in hits], 'nominal_any_top2':any(x['top2'] for x in channel_rows),
  'highest_false_location_margin':fake['marker_margin'] if fake else None,
  'highest_false_identity_or_location_margin':false_pose[0]['marker_margin'] if false_pose else None,
  'maximum_legal_margin':candidates[0]['marker_margin'] if candidates else None,
  'false_proposals':sum(not any(matches(c,x) for x in active) for c in proposals),
  'scope':'post-scan truth audit only; two correct active proposals are not ambiguity; unmarked nominal hits are not FPR'}
