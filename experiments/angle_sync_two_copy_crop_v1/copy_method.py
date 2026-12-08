"""Three writer arms; fixed old absolute budget, separated positional content codes."""
import copy, math, time
import torch
from common import core,j,a,m
import geometry as geo
import joint_closure as old
from joint_closure import CountedRuntime, synchronize, MASTER, WRONG_MASTER, THRESHOLD

COPY_POINTS=((96.,416.),(416.,416.))
CASES=[{'name':'clean','angle':0,'crop':[0,0,768,768]},
       {'name':'rotate46','angle':46,'crop':[0,0,768,768]},
       {'name':'drop_copy1','angle':46,'crop':[16,16,752,524]},
       {'name':'drop_copy2','angle':46,'crop':[16,16,524,752]}]
CONFIG={**copy.deepcopy(old.CONFIG),'stage':'two_copy_content_crop_closure_v1','arms':['single','dual','no_content','unmarked'],
 'cases':CASES,'copy_points':COPY_POINTS,'layout':'old two marker sites and origin reference unchanged; copy1=(96,416), copy2=(416,416); all24x24 latent windows',
 'budget_denominator':'EXACT old three-window union norm, not the expanded five-window union; absolute limit0.048*old_host_norm',
 'allocation':'squared amplitudes relative to same old absolute cap: marker45=.25, marker47=.25, reference=.25, content total=.25; single=.25, dual=.125 each; no_content omits content with no reallocation',
 'content_identity':'master:content, position-derived keys master:content:copy:1 and :2; both must match their expected position code; not arbitrary bit equality/ECC',
 'visibility':'all four corners of original24x24 latent read window (192px square) inside received RGB bounds, BEFORE content; padding excluded',
 'crop_scope':'axis-aligned crop after46deg padded rotation, no resize; dropped code nominal radius84px support completely removed; its192px read window partially remains; VAE has noncompact RGB transfer',
 'modes':['single','dual'],'acceptance':'single public mode uses copy1 only; dual mode requires every predicted fully visible copy; zero copies reject; multiple passing incompatible poses ambiguous',
 'automatic_expansion':False}

class Assets(old.Assets):
 def __init__(self,device,training=False,master=MASTER):
  super().__init__(device,training,master)
  ns,n=('TRAIN',8) if training else ('EVAL',32)
  self.copy_keys=[self.content_key+':copy:'+str(i+1) for i in range(2)]
  self.copy_banks=[self.bank([key]+[f'{master}:{ns}:copy:{i+1}:wrong:{k}' for k in range(n)]) for i,key in enumerate(self.copy_keys)]

def components(assets,assignment,arm):
 if arm not in ('single','dual','no_content'):raise ValueError(arm)
 out=[{'name':'marker'+str(x['channel']),'key':assets.keys[assets.identity_index(x['site'],x['channel'])],
       'point':geo.SITES[x['site']],'angle':-x['channel'],'share':.25} for x in assignment['markers']]
 out.append({'name':'reference','key':assets.origin_key,'point':geo.ORIGIN,'angle':0,'share':.25})
 count={'single':1,'dual':2,'no_content':0}[arm]
 out.extend({'name':'copy'+str(i+1),'key':assets.copy_keys[i],'point':COPY_POINTS[i],'angle':0,'share':.25/count} for i in range(count))
 return out

def initial_parameters(assets,assignment,arm):
 return torch.cat([assets.carrier(x['key'])*96 for x in components(assets,assignment,arm)])

def make_field(params,z,assignment,arm,assets):
 specs=components(assets,assignment,arm)
 if len(params)!=len(specs):raise ValueError('Component count')
 units=[];support=geo.support(z.device)
 for param,s in zip(params,specs):
  local=param[None]*support
  if s['angle']:local=core.rotate(local,s['angle'])*support
  units.append(geo.insert(torch.zeros_like(z,dtype=torch.float32),core.unit(local),s['point']))
 masks=[u.abs().sum(1,keepdim=True)>0 for u in units]
 if any(bool((x&y).any()) for i,x in enumerate(masks) for y in masks[i+1:]):raise ValueError('Nominal supports overlap')
 denominator=(z.float()*old.union_mask(z)).norm();absolute_cap=.048*denominator
 raw=sum(u*math.sqrt(s['share']) for u,s in zip(units,specs));alpha=absolute_cap
 for _ in range(12):
  field=(z.float()+alpha*raw).to(z.dtype);delta=field.float()-z.float();norm=delta.norm()
  limits=[absolute_cap*math.sqrt(s['share']) for s in specs];actual=[(delta*mask).norm() for mask in masks]
  limit=absolute_cap*math.sqrt(sum(s['share'] for s in specs))
  ratio=min([float(limit.detach())/max(float(norm.detach()),1e-20)]+[float(l.detach())/max(float(v.detach()),1e-20) for l,v in zip(limits,actual)])
  if ratio>=1-1e-6:
   return field,{'old_host_union_norm':float(denominator.detach()),'old_union_pixels':int(old.union_mask(z).sum()),
     'absolute_cap':float(absolute_cap.detach()),'actual_delta_norm':float(norm.detach()),'relative_l2_old_union':float((norm/denominator).detach()),
     'global_relative_l2':float((norm/z.float().norm()).detach()),'allocated_energy_fraction':sum(s['share'] for s in specs),
     'component_norms':{s['name']:float(v.detach()) for s,v in zip(specs,actual)},'component_caps':{s['name']:float(v.detach()) for s,v in zip(specs,limits)}}
  alpha=alpha*min(1.,ratio*.995)
 raise ValueError('Stored dtype component/total budget violation')

def observed(rgb,case):
 full=old.dual.observed(rgb,case['angle']);left,top,right,bottom=case['crop']
 return full[...,top:bottom,left:right]

def pose_truth(case):return case['angle'],[128-case['crop'][0],128-case['crop'][1]]

def corners(point,angle,t):return [geo.move((point[0]+dx,point[1]+dy),angle,t) for dx in (-96,96) for dy in (-96,96)]
def visible_copies(pose,width,height):
 return [i+1 for i,pt in enumerate(COPY_POINTS) if all(0<=x<=width and 0<=y<=height for x,y in corners(pt,pose['angle'],pose['translation']))]

def support_geometry():
 rows=[]
 for case in CASES:
  angle,t=pose_truth(case);l,top,r,b=case['crop'];width,height=r-l,b-top
  full={name:all(0<=x<=width and 0<=y<=height for x,y in corners(pt,angle,t)) for name,pt in [('marker0',geo.SITES[0]),('marker1',geo.SITES[1]),('reference',geo.ORIGIN),('copy1',COPY_POINTS[0]),('copy2',COPY_POINTS[1])]}
  visible=visible_copies({'angle':angle,'translation':t},width,height)
  expected=[2] if case['name']=='drop_copy1' else [1] if case['name']=='drop_copy2' else [1,2]
  if visible!=expected or not all(full[k] for k in ('marker0','marker1','reference')):raise ValueError('Crop geometry not feasible')
  clearance=None
  if case['name'].startswith('drop'):
   i=0 if case['name']=='drop_copy1' else 1;center=geo.move(COPY_POINTS[i],angle,t)
   clearance=center[1]-84-height if i==0 else center[0]-84-width
   if clearance<=0:raise ValueError('Dropped nominal carrier support not fully outside')
  rows.append({'case':case,'observed_size':[width,height],'full_read_windows':full,'expected_visible':visible,
     'dropped_nominal_support_clearance_px':clearance,'scope':'geometric support diagnostic, not proof VAE RGB signal has compact support'})
 return rows

def optimize(rt,cache,assets,assignment,arm,dest):
 dest.mkdir(parents=True,exist_ok=True);ck=dest/'checkpoint.pt';ledger=dest/'attempts.json'
 params=torch.nn.Parameter(initial_parameters(assets,assignment,arm));opt=torch.optim.Adam([params],lr=.08)
 done=[];logs=[];costs=[]
 if ck.exists():
  saved=m.load_tensor(ck);params.data.copy_(saved['parameters'].to(rt.device));opt.load_state_dict(saved['optimizer'])
  done,logs,costs=saved['completed'],saved['logs'],saved['costs']
 reserved=a.read(ledger)['reserved'] if ledger.exists() else 0
 if done!=list(range(len(done))) or reserved!=len(done):raise ValueError('Uncommitted update retained; no hidden17th step')
 if assets.reference_bank.carriers.shape[0]!=9:raise ValueError('TRAIN banks required')
 z=cache['z18'].to(rt.device).to(rt.dtype);meter=CountedRuntime(rt)
 if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
 try:
  while len(done)<16:
   step=m.reserve(ledger,16);tick=time.perf_counter();before=dict(meter.counts);opt.zero_grad(set_to_none=True)
   field,budget=make_field(params,z,assignment,arm,assets);rgb=core.quantize_ste(meter.decode(meter.tail(field,cache)))
   leaf=rgb.detach().requires_grad_(True);details=[]
   for marker in assignment['markers']:
    angle=marker['channel'];encoded=meter.encode(old.dual.observed(leaf,angle));pt=old.dual.point(marker['site'],angle)
    idx=assets.identity_index(marker['site'],marker['channel']);scores=assets.scores(encoded,pt,assets.marker_bank)
    extra,info=old.dual.spatial_competition(encoded,assets,pt,idx,[old.dual.point(x['site'],angle) for x in assignment['markers']])
    loss=(j.rank_loss(scores,idx,.015)+extra)/5
    if not torch.isfinite(loss):raise ValueError('Nonfinite marker loss')
    loss.backward();details.append({'task':'marker','angle':angle,'loss':float(loss.detach()),**info});del encoded,scores,extra,loss
   for angle in (0,45,47):
    view=leaf if angle==0 else core.quantize_ste(geo.rectify(old.dual.observed(leaf,angle),angle,(128,128)))
    encoded=meter.encode(view);ref=assets.scores(encoded,geo.ORIGIN,assets.reference_bank)
    loss=.5*j.rank_loss(ref,0,.015);count={'single':1,'dual':2,'no_content':0}[arm]
    for i in range(count):loss=loss+.5/count*j.rank_loss(assets.scores(encoded,COPY_POINTS[i],assets.copy_banks[i]),0,.015)
    loss=loss/5
    if not torch.isfinite(loss):raise ValueError('Nonfinite reference/content loss')
    loss.backward();details.append({'task':'reference_and_copies','angle':angle,'copies':count,'loss':float(loss.detach())});del encoded,ref,view,loss
   if leaf.grad is None or not torch.isfinite(leaf.grad).all():raise ValueError('Invalid leaf gradient')
   rgb.backward(leaf.grad)
   if params.grad is None or not torch.isfinite(params.grad).all():raise ValueError('Invalid parameter gradient')
   opt.step()
   if not torch.isfinite(params).all():raise ValueError('Nonfinite params')
   synchronize();costs.append({**{k:meter.counts[k]-before[k] for k in before},'seconds':time.perf_counter()-tick})
   logs.append({'step':step,'tasks':details,**budget});done.append(step)
   m.save_tensor(ck,{'parameters':params.detach().cpu(),'optimizer':opt.state_dict(),'completed':done,'logs':logs,'costs':costs})
   a.atomic_json(dest/'progress.json',{'completed':len(done),'planned':16,'last_step_seconds':costs[-1]['seconds']})
   print('Write',assignment['source'],arm,len(done),'/16',flush=True);del field,rgb,leaf
 finally:
  a.atomic_json(dest/'cost.json',{'committed':len(done),'reserved':a.read(ledger)['reserved'] if ledger.exists() else 0,
    'seconds':sum(x['seconds'] for x in costs),'logical_calls':{k:sum(x[k] for x in costs) for k in ('encode','decode','tail')},
    'calls_this_attempt':meter.counts,'updates':logs,'peak_allocated_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0})
 return params.detach()
