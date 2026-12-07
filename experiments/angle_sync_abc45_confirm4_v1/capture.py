"""One-marker 45-degree capture probe; no backend, content or calibration."""
import math,time
import numpy as np
import torch
from torch.nn import functional as F
from common import a,core,j,m
import geometry as geo
from matched_assets import Assets as MatchedAssets,MASTER
from spatial_writer import spatial_loss,CountedRuntime
from spatial_reader import ObjectiveScanner
from readers import suppress,synchronize

CONFIG={'stage':'ABC45_marker_only_four_source_confirmation_v1','sources':['test03','test04','test05','test06'],
 'assignments':[{'source':sid,'site':i%2,'channel':45} for i,sid in enumerate(['test03','test04','test05','test06'])],
 'source_selection':'fixed next four cached roster entries after test01/test02; no selection by capture outcomes',
 'source_scope':'new to this frozen ABC45 capture probe, previously used in small-angle research; not an untouched final TEST',
 'angles':list(range(40,51)),'target_attack_angle':45,'pre_rotation':-45,
 'canvas_side':768,'padding_each_side':128,'fill':128/255,'scale':1,
 'marker_window_latent':24,'relative_l2_union':.048,'updates':16,'learning_rate':.08,
 'identity_margin':.015,'spatial_margin':.015,'spatial_weight':1.,'exclusion_radius':16.,
 'budget_denominator':'unchanged original union of marker and origin 24x24 windows; only marker window is modified',
 'objective':'one +45 observed-view marker identity rank + full-field spatial competition; no other arms/objectives, no MSE',
 'initialization':'original matching base carrier times 96; no previous optimized parameter',
 'codebook':'four original matched carriers: legacy +/-10 labels remapped publicly to +/-45; TRAIN8/EVAL32 unchanged',
 'capture_rule':'exact marker identity and observed location <=16px in blind top2; no angle-error gate',
 'reader_views':[0],'reader_phases':16,'max_proposals':2,'automatic_expansion':False}

class Assets45(MatchedAssets):
 def __init__(self,device,training=False):
  super().__init__(device,'ABC',MASTER,training)
  self.identities=[{'site':s,'channel':c} for s in range(2) for c in (-45,45)]
  self.angle_bounds=(-90.,90.);self.scan_angles=(0,)

def observed(rgb,angle):
 if rgb.shape[-2:]!=(512,512):raise ValueError('Expected original 512 RGB')
 return core.quantize_ste(geo.rotate_canvas(F.pad(rgb,(128,128,128,128),value=128/255),angle))

def point(site,angle):return [v+128 for v in geo.move(geo.SITES[site],angle)]

def support_geometry():
 rows=[]
 for site in range(2):
  for angle in CONFIG['angles']:
   corners=[geo.move((geo.SITES[site][0]+dx,geo.SITES[site][1]+dy),angle,(128,128)) for dx in (-96,96) for dy in (-96,96)]
   full=[geo.move((x,y),angle,(128,128)) for x in (0,512) for y in (0,512)]
   ok=all(0<=x<=768 and 0<=y<=768 for x,y in corners+full)
   if not ok:raise ValueError('Clipped nominal support or original frame')
   rows.append({'site':site,'angle':angle,'marker_center':point(site,angle),'support_inside':ok,
    'edge_clearance':min(min(x,y,768-x,768-y) for x,y in corners)})
 return rows

def make_field(param,z,site):
 window=geo.support(z.device)
 unit=core.unit(core.rotate(param*window,-45)*window)
 delta=geo.insert(torch.zeros_like(z,dtype=torch.float32),unit,geo.SITES[site])
 denominator=(z.float()*geo.union_mask(z,geo.SITES[site])).norm();limit=denominator*.048
 alpha=limit/delta.norm().clamp_min(1e-12)
 for _ in range(10):
  field=(z.float()+alpha*delta).to(z.dtype);actual=field.float()-z.float();n=actual.norm()
  if float(n)<=float(limit)*(1+1e-6):
   patch_norm=geo.patch(z.float(),geo.SITES[site]).norm()
   return field,{'relative_l2_union':float(n/denominator),'relative_l2_marker_patch':float(n/patch_norm),
    'global_relative_l2':float(n/z.float().norm()),'denominator':float(denominator),'only_marker_written':True}
  alpha=alpha*min(1.,float(limit)/float(n)*.995)
 raise ValueError('Stored-dtype budget exceeded')

def optimize(rt,cache,assets,assignment,dest):
 dest.mkdir(parents=True,exist_ok=True);ck=dest/'checkpoint.pt';ledger=dest/'attempts.json'
 idx=assets.identity_index(assignment['site'],45)
 param=torch.nn.Parameter(assets.carrier(assets.keys[idx])*96)
 opt=torch.optim.Adam([param],lr=.08);done=[];logs=[];costs=[]
 if ck.exists():
  state=m.load_tensor(ck);param.data.copy_(state['parameters'].to(rt.device));opt.load_state_dict(state['optimizer'])
  done,logs,costs=state['completed'],state['logs'],state['costs']
 reserved=a.read(ledger)['reserved'] if ledger.exists() else 0
 # Do not silently exceed the authorized 16 attempts after a lost write update.
 if done!=list(range(len(done))) or reserved!=len(done):raise ValueError('Uncommitted write attempt retained; checkpoint review required, no automatic extra update')
 z=cache['z18'].to(rt.device).to(rt.dtype);meter=CountedRuntime(rt)
 if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
 try:
  while len(done)<16:
   step=m.reserve(ledger,16);tick=time.perf_counter();before=dict(meter.counts);opt.zero_grad(set_to_none=True)
   field,budget=make_field(param,z,assignment['site']);rgb=core.quantize_ste(meter.decode(meter.tail(field,cache)))
   leaf=rgb.detach().requires_grad_(True);encoded=meter.encode(observed(leaf,45));target=point(assignment['site'],45)
   scores=assets.scores(encoded,target,assets.marker_bank)
   local=j.rank_loss(scores,idx,.015);competition,details=spatial_loss(encoded,assets,target,idx,.015,16.)
   loss=local+competition
   if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
   loss.backward()
   if leaf.grad is None or not torch.isfinite(leaf.grad).all():raise ValueError('Invalid RGB gradient')
   rgb.backward(leaf.grad)
   if param.grad is None or not torch.isfinite(param.grad).all():raise ValueError('Invalid parameter gradient')
   opt.step()
   if not torch.isfinite(param).all():raise ValueError('Nonfinite parameter')
   synchronize();costs.append({**{k:meter.counts[k]-before[k] for k in before},'seconds':time.perf_counter()-tick})
   logs.append({'step':step,'loss':float(loss.detach()),'identity_loss':float(local.detach()),'spatial':details,**budget});done.append(step)
   m.save_tensor(ck,{'parameters':param.detach().cpu(),'optimizer':opt.state_dict(),'completed':done,'logs':logs,'costs':costs})
   a.atomic_json(dest/'progress.json',{'completed':len(done),'planned':16,'last_step_seconds':costs[-1]['seconds']})
   print('Write',assignment['source'],len(done),'/16',flush=True)
   del encoded,rgb,leaf,field,loss,local,competition
 finally:
  a.atomic_json(dest/'cost.json',{'committed':len(done),'reserved':a.read(ledger)['reserved'] if ledger.exists() else 0,
   'seconds':sum(c['seconds'] for c in costs),'logical_calls':{k:sum(c[k] for c in costs) for k in ('encode','decode','tail')},
   'peak_allocated_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
   'scope':'logical calls; checkpoint recomputation included in seconds, uncommitted lost compute not assumed zero','updates':logs})
 return param.detach()

def audit(scan,lattices,assignment,angle,assets):
 # Called strictly after blind scan. No truth goes to the scanner or ranking.
 target=point(assignment['site'],angle);idx=assets.identity_index(assignment['site'],45)
 def correct(c):return c['marker_index']==idx and math.dist(c['observed_point'],target)<=16
 candidates=scan['all_candidates'];nms=suppress(candidates)
 good=[c for c in candidates if correct(c)];false=[c for c in candidates if math.dist(c['observed_point'],target)>16]
 wrong_identity=[c for c in candidates if c['marker_index']!=idx]
 true=good[0] if good else None;fake=false[0] if false else None
 max_false_score=max((c['winner_score'] for c in false),default=None)
 nearest=[]
 for l in lattices:
  dx,dy=l['phase'];x=round((target[0]-dx+32)/8-12);y=round((target[1]-dy+32)/8-12)
  if not (0<=x<l['cols'] and 0<=y<l['rows']):continue
  scores=l['scores'][y*l['cols']+x];others=np.delete(scores,idx)
  nearest.append({'phase':[dx,dy],'target_score':float(scores[idx]),'target_margin':float(scores[idx]-others.max()),
   'rank':1+int((others>=scores[idx]).sum()),'scope':'truth-nearest grid diagnostic only, never candidate selection'})
 return {'top1':bool(scan['proposals'] and correct(scan['proposals'][0])),'top2':any(correct(c) for c in scan['proposals']),
  'first_correct_raw_rank':next((i+1 for i,c in enumerate(candidates) if correct(c)),None),
  'first_correct_nms_rank':next((i+1 for i,c in enumerate(nms) if correct(c)),None),
  'correct_candidate_location_error_px':math.dist(true['observed_point'],target) if true else None,
  'top1_location_error_px':math.dist(scan['proposals'][0]['observed_point'],target) if scan['proposals'] else None,
  'true_margin':true['marker_margin'] if true else None,'true_score':true['winner_score'] if true else None,
  'highest_false_location_margin':fake['marker_margin'] if fake else None,'highest_false_location_score':max_false_score,
  'highest_wrong_identity_margin':wrong_identity[0]['marker_margin'] if wrong_identity else None,
  'margin_gap':true['marker_margin']-fake['marker_margin'] if true and fake else None,
  'score_gap':true['winner_score']-max_false_score if true and max_false_score is not None else None,
  'strongest_false_location':fake,'correct_candidate':true,'nearest_phase_diagnostics':nearest,
  'nominal_target':target,'identity_index':idx,'angle_label_error':45-angle,
  'opposite_direction_top2':sum(c['channel']==-45 for c in scan['proposals']),
  'maximum_legal_margin':candidates[0]['marker_margin'] if candidates else None,
  'null_scope':'on unmarked RGB the target is only a paired nominal location, not a true watermark; not FPR'}
