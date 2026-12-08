"""Four components, three public windows, one fixed 16-update sampling writer."""
import copy,time,math
import torch
from torch.nn import functional as F
from common import core,j,a,m
import geometry as geo
import coexist as dual
from matched_assets import MASTER,WRONG_MASTER
from spatial_writer import CountedRuntime
from readers import synchronize

CONFIG={**copy.deepcopy(dual.CONFIG),'stage':'ABC_dual_reference_content_minimal_closure_v1',
 'arms':['combined','no_content','unmarked'],'angles':[0,45,45.5,46,47],
 'layout':'24x24 latent windows at both original noncentral sites and original origin; reference/content share origin window',
 'budget_denominator':'host norm over fixed union of both marker windows AND origin window for both writing arms; overlapping square pixels counted once; differs from dual-marker-only denominator',
 'allocation':'marker45 25%, marker47 25%, origin group50% squared norm; normalize reference+content sum at origin; no_content gives origin share to reference alone',
 'training_views':'marker spatial ranking at45 and47; origin reference/content at clean and true roundtrips45,47; 5 encoder views per joint update',
 'controls':'no_content independently optimized16 steps for sync/reference only, no content objective or suppression; same total cap',
 'quality_pixel_loss':0.,'reference_pose_search':'9 angles coarse+-2 step0.5, each9 xy offsets -2,0,2; joint reference-only maximum;81 views per candidate',
 'content_threshold':0.027525536715984344,
 'threshold_identity':'unchanged scalar from fixed-top2 run0a4fc91ae307609c562d; diagnostic reuse only, no calibration guarantee for new configuration',
 'direct_baseline':'original-view zero-reference spatial scan, one reference-only translation polish, no rotation; never assume image center is original origin',
 'candidate_equivalence':'before content: angle difference<=0.5 and maximum mapped origin/site distance<=4px; representative highest reference margin, stable first index tie break',
 'acceptance':'representative content rank1 and margin>frozen threshold; one passing pose class accepts, none rejects, distinct passing classes ambiguous; reference rank and boundary are diagnostics only',
 'zero_angle_scope':'basic readable-content check using direct/oracle paths; no claim that45/47 marker channels cover0',
 'automatic_expansion':False}
THRESHOLD=CONFIG['content_threshold']
ANGLES=[i*.5 for i in range(-4,5)]
OFFSETS=(-2,0,2)

class Assets(dual.Assets):
 def __init__(self,device,training=False,master=MASTER):
  # Same parent carrier seeds and TRAIN/EVAL banks, with new public meanings only.
  from matched_assets import Assets as Base
  Base.__init__(self,device,'ABC',master,training)
  self.identities=[{'site':s,'channel':c} for s in range(2) for c in (47,45)]
  self.angle_bounds=(-90.,90.);self.scan_angles=(0,)

def initial_parameters(assets,assignment,arm):
 keys=[assets.keys[assets.identity_index(x['site'],x['channel'])] for x in assignment['markers']]+[assets.origin_key]
 if arm=='combined':keys.append(assets.content_key)
 if arm not in ('combined','no_content'):raise ValueError(arm)
 return torch.cat([assets.carrier(k)*96 for k in keys])

def union_mask(z):
 mask=torch.zeros_like(z[:,:1],dtype=torch.bool)
 for pt in (*geo.SITES,geo.ORIGIN):
  x,y=(int(v/8) for v in pt);mask[...,y-12:y+12,x-12:x+12]=True
 return mask

def make_field(params,z,assignment,arm):
 if len(params)!=(4 if arm=='combined' else 3):raise ValueError('Wrong component count')
 support=geo.support(z.device);groups=[]
 for p,marker in zip(params[:2],assignment['markers']):
  unit=core.unit(core.rotate(p[None]*support,-marker['channel'])*support)
  groups.append(geo.insert(torch.zeros_like(z,dtype=torch.float32),unit,geo.SITES[marker['site']])*.5)
 origin_units=[core.unit(p[None]*support) for p in params[2:]]
 origin=core.unit(sum(origin_units));groups.append(geo.insert(torch.zeros_like(z,dtype=torch.float32),origin,geo.ORIGIN)*math.sqrt(.5))
 raw=sum(groups);denominator=(z.float()*union_mask(z)).norm();limit=.048*denominator
 alpha=limit/raw.norm().clamp_min(1e-12)
 # The radial supports are disjoint even though their bounding squares overlap.
 for _ in range(10):
  field=(z.float()+alpha*raw).to(z.dtype);delta=field.float()-z.float();norm=delta.norm()
  if float(norm.detach())<=float(limit.detach())*(1+1e-6):
   shares={}
   for name,group in zip(('marker45','marker47','origin'),groups):
    mask=group.abs().sum(1,keepdim=True)>0
    shares[name]=float((delta*mask).square().sum().detach()/norm.detach().square().clamp_min(1e-20))
   return field,{'relative_l2_union':float((norm/denominator).detach()),'host_union_norm':float(denominator.detach()),
    'global_relative_l2':float((norm/z.float().norm()).detach()),'union_latent_pixels':int(union_mask(z).sum()),
    'group_energy_shares':shares,'origin_mixture_pre_normalization_norm':float(sum(origin_units).norm().detach())}
  alpha=alpha*min(1.,float(limit.detach())/float(norm.detach())*.995)
 raise ValueError('Total stored-dtype budget exceeded')

def support_geometry():
 result=[]
 for angle in CONFIG['angles']:
  for name,pt in [('site0',geo.SITES[0]),('site1',geo.SITES[1]),('origin',geo.ORIGIN)]:
   corners=[geo.move((pt[0]+dx,pt[1]+dy),angle,(128,128)) for dx in (-96,96) for dy in (-96,96)]
   ok=all(0<=x<=768 and 0<=y<=768 for x,y in corners)
   if not ok:raise ValueError('Support clipped')
   result.append({'angle':angle,'region':name,'support_inside':ok})
 return result

def optimize(rt,cache,assets,assignment,arm,dest):
 dest.mkdir(parents=True,exist_ok=True);ck=dest/'checkpoint.pt';ledger=dest/'attempts.json'
 params=torch.nn.Parameter(initial_parameters(assets,assignment,arm));opt=torch.optim.Adam([params],lr=.08)
 done=[];logs=[];costs=[]
 if ck.exists():
  state=m.load_tensor(ck);params.data.copy_(state['parameters'].to(rt.device));opt.load_state_dict(state['optimizer'])
  done,logs,costs=state['completed'],state['logs'],state['costs']
 reserved=a.read(ledger)['reserved'] if ledger.exists() else 0
 if done!=list(range(len(done))) or reserved!=len(done):raise ValueError('Uncommitted update retained; no hidden17th update')
 if assets.reference_bank.carriers.shape[0]!=9:raise ValueError('TRAIN banks only')
 z=cache['z18'].to(rt.device).to(rt.dtype);meter=CountedRuntime(rt)
 if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
 try:
  while len(done)<16:
   step=m.reserve(ledger,16);started=time.perf_counter();before=dict(meter.counts);opt.zero_grad(set_to_none=True)
   field,budget=make_field(params,z,assignment,arm);rgb=core.quantize_ste(meter.decode(meter.tail(field,cache)))
   leaf=rgb.detach().requires_grad_(True);detail=[]
   # Mean of two marker tasks and three origin readback tasks. All components share one optimizer.
   for marker in assignment['markers']:
    angle=marker['channel'];encoded=meter.encode(dual.observed(leaf,angle));pt=dual.point(marker['site'],angle)
    idx=assets.identity_index(marker['site'],marker['channel']);scores=assets.scores(encoded,pt,assets.marker_bank)
    extra,info=dual.spatial_competition(encoded,assets,pt,idx,[dual.point(x['site'],angle) for x in assignment['markers']])
    loss=(j.rank_loss(scores,idx,.015)+extra)/5
    if not torch.isfinite(loss):raise ValueError('Nonfinite marker objective')
    loss.backward();detail.append({'task':'marker','angle':angle,'loss':float(loss.detach()),**info})
    del encoded,scores,extra,loss
   for angle in (0,45,47):
    view=leaf if angle==0 else core.quantize_ste(geo.rectify(dual.observed(leaf,angle),angle,(128,128)))
    encoded=meter.encode(view);ref=assets.scores(encoded,geo.ORIGIN,assets.reference_bank)
    loss=j.rank_loss(ref,0,.015);terms={'reference_rank_loss':float(loss.detach())}
    if arm=='combined':
     content=assets.scores(encoded,geo.ORIGIN,assets.content_bank);cl=j.rank_loss(content,0,.015)
     terms['content_rank_loss']=float(cl.detach());loss=(loss+cl)/2
    loss=loss/5
    if not torch.isfinite(loss):raise ValueError('Nonfinite origin objective')
    loss.backward();detail.append({'task':'origin','angle':angle,'loss':float(loss.detach()),**terms})
    del view,encoded,ref,loss
   if leaf.grad is None or not torch.isfinite(leaf.grad).all():raise ValueError('Invalid image gradient')
   rgb.backward(leaf.grad)
   if params.grad is None or not torch.isfinite(params.grad).all():raise ValueError('Invalid parameter gradient')
   opt.step()
   if not torch.isfinite(params).all():raise ValueError('Nonfinite parameters')
   synchronize();costs.append({**{k:meter.counts[k]-before[k] for k in before},'seconds':time.perf_counter()-started})
   logs.append({'step':step,'tasks':detail,**budget});done.append(step)
   m.save_tensor(ck,{'parameters':params.detach().cpu(),'optimizer':opt.state_dict(),'completed':done,'logs':logs,'costs':costs})
   a.atomic_json(dest/'progress.json',{'completed':len(done),'planned':16,'last_step_seconds':costs[-1]['seconds']})
   print('Write',assignment['source'],arm,len(done),'/16',flush=True);del field,rgb,leaf
 finally:
  a.atomic_json(dest/'cost.json',{'committed':len(done),'reserved':a.read(ledger)['reserved'] if ledger.exists() else 0,
   'seconds':sum(x['seconds'] for x in costs),'logical_calls':{k:sum(x[k] for x in costs) for k in ('encode','decode','tail')},
   'calls_this_attempt_including_uncommitted':meter.counts,'updates':logs,
   'peak_allocated_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
   'scope':'5 leaf backwards,1 tail backward per joint step; recomputation included in time; no pixel-MSE objective'})
 return params.detach()
