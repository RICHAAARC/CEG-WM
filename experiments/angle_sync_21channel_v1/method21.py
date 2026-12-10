"""21 dispersed pre-rotated identities. Public layout, frozen old absolute cap."""
import copy,math,time,json
import numpy as np
import torch
from torch.nn import functional as F
from common import a,core,j,m
import geometry as geo
import nine_method as old
from spatial_writer import CountedRuntime,score_margins
from readers import synchronize

# Freeze existing content supports BEFORE replacing the public marker dictionary.
COPY_MASKS=[old.content_mask(i).clone() for i in range(1,10)]
OLD_SITES=((128.,128.),(384.,128.))
POINTS=((136,48),(376,464),(464,136),(48,376),(280,152),(232,360),
        (128,216),(464,328),(360,48),(152,464),(360,256),(48,136),
        (136,320),(184,136),(376,160),(320,392),(400,384),(120,392),
        (112,112),(416,88),(328,104))
CHANNELS=list(range(-20,21,2))
# Consecutive directions jump eight positions in the dispersed packing order.
IDENTITIES=[dict(site=(i*8)%21,channel=c) for i,c in enumerate(CHANNELS)]
FRACTIONAL=sorted(round(float(x),3) for x in np.random.default_rng(20261210).uniform(-20,20,4))
ANGLES=sorted(set(CHANNELS+list(range(-19,20,2))+FRACTIONAL))
BACKEND_ANGLES=[-20,-9,0,9,20]
SOURCES=['test03','test04']
ARMS=['nine','no_content','unmarked']
SIDE=12
CONFIG=dict(stage='ABC21_dispersed_nine_region_coexistence_v1',sources=SOURCES,arms=ARMS,
 channels=CHANNELS,points=POINTS,identities=IDENTITIES,pre_rotation='minus channel, entire identity template',
 marker_read_side_latent=12,marker_support_outer_radius=3.5,marker_support_inner_radius=2.5,
 marker_template='center12 crop of independently keyed24 carrier, radial support, unit normalize; distinct site/channel keys',
 packing='deterministic public mask-only farthest-point packing; no image/model outcomes; fixed positions below',
 channel_assignment='direction index i -> public site (8*i)%21; fixed all sources; no embed record input',
 angles=ANGLES,fractional_seed=20261210,fractional_angles=FRACTIONAL,backend_angles=BACKEND_ANGLES,
 source_generation=False,updates=16,relative_l2=.048,learning_rate=.08,
 denominator='EXACT old three24x24 window union at(128,128),(384,128),(256,256):1600 cells',
 allocation='21 markers share .5 squared amplitude equally; reference .25; nine contents share .25; no_content omits .25 without redistribution',
 support='nominal latent nonzero supports disjoint; windows may overlap; original reference and nine content masks/keys unchanged',
 training='each of21 cancellation centers rank+existing margin spatial competition, total weight.4; reference/content true roundtrips -20/0/20 total weight.6;24 encoded/backprop views per joint update',
 initialization='fixed keyed templates times96, fresh per-image16 committed updates, no old optimized checkpoint',
 reader='original received RGB,16 phases, legal winner_score stable order,NMS,top2; no pre-discovery rotation search',
 content_threshold=old.THRESHOLD,threshold_status='unchanged development scalar,21-channel full rule not calibrated',
 automatic_expansion=False,quality_review='all4 new images pending, no PSNR gate')

def marker_mask(device='cpu'):
 y,x=torch.meshgrid(torch.arange(SIDE,device=device)-5.5,torch.arange(SIDE,device=device)-5.5,indexing='ij')
 return ((3.5-torch.hypot(x,y))/1.).clamp(0,1)[None,None]

def copy_mask(slot,device='cpu'):return COPY_MASKS[slot-1].to(device)

def activate():
 # Only this new opt-in process; frozen source files are never changed.
 geo.SITES=POINTS;old.content_mask=copy_mask

activate()

class Assets(old.Assets):
 def __init__(self,device,training=False,master=old.MASTER):
  super().__init__(device,training,master)
  self.identities=copy.deepcopy(IDENTITIES)
  self.keys=[f'{master}:abc21-v1:site:{x["site"]}:channel:{x["channel"]}' for x in self.identities]
  namespace,n=('TRAIN',8) if training else ('EVAL',32)
  self.marker_keys=self.keys+[f'{master}:abc21-v1:{namespace}:wrong:{i}' for i in range(n)]
  self.marker_bank=core.Correlation(torch.cat([self.marker_carrier(k) for k in self.marker_keys]))
  self.angle_bounds=(-20.,20.);self.scan_angles=(0,)
 def marker_carrier(self,key):return core.unit(j.carrier(key,self.device)[...,6:18,6:18]*marker_mask(self.device))

def assignment(source):return dict(source=source,markers=copy.deepcopy(IDENTITIES))

def union_mask(z):
 mask=torch.zeros_like(z[:,:1],dtype=torch.bool)
 for pt in (*OLD_SITES,geo.ORIGIN):
  x,y=(int(v/8) for v in pt);mask[...,y-12:y+12,x-12:x+12]=True
 return mask

def components(assets,arm):
 if arm not in ('nine','no_content'):raise ValueError(arm)
 out=[dict(name='marker'+str(x['channel']),key=assets.keys[i],point=POINTS[x['site']],angle=-x['channel'],side=12,share=.5/21) for i,x in enumerate(IDENTITIES)]
 out.append(dict(name='reference',key=assets.origin_key,point=geo.ORIGIN,angle=0,side=24,share=.25))
 if arm=='nine':out.extend(dict(name='copy'+str(s),key=assets.copy_keys[s-1],point=old.COPY_POINTS[s-1],angle=0,side=16,share=.25/9,slot=s) for s in range(1,10))
 return out

def mask_for(spec,device):
 return marker_mask(device) if spec['side']==12 else geo.support(device) if spec['side']==24 else copy_mask(spec['slot'],device)

def initial_parameters(assets,arm):
 out=[]
 for s in components(assets,arm):
  value=assets.marker_carrier(s['key']) if s['side']==12 else assets.carrier(s['key']) if s['side']==24 else assets.copy_carrier(s['key'],s['slot'])
  p=(24-s['side'])//2;out.append(F.pad(value,(p,p,p,p))*96)
 return torch.cat(out)

def make_field(params,z,assignment_unused,arm,assets):
 specs=components(assets,arm);units=[];masks=[]
 if len(params)!=len(specs):raise ValueError('Wrong component count')
 for param,s in zip(params,specs):
  start=(24-s['side'])//2;mask=mask_for(s,z.device)
  value=param[None,...,start:start+s['side'],start:start+s['side']]*mask
  if s['angle']:value=core.rotate(value,s['angle'])*mask
  units.append(geo.insert(torch.zeros_like(z,dtype=torch.float32),core.unit(value),s['point']))
  masks.append(geo.insert(torch.zeros_like(z[:,:1],dtype=torch.float32),(mask>0).float(),s['point']).bool())
 denom=(z.float()*union_mask(z)).norm();cap=.048*denom
 raw=sum(u*math.sqrt(s['share']) for u,s in zip(units,specs));alpha=cap
 for _ in range(12):
  field=(z.float()+alpha*raw).to(z.dtype);delta=field.float()-z.float();norm=delta.norm()
  actual=[(delta*mask).norm() for mask in masks];limits=[cap*math.sqrt(s['share']) for s in specs]
  limit=cap*math.sqrt(sum(s['share'] for s in specs))
  ratio=min([float(limit.detach())/max(float(norm.detach()),1e-20)]+[float(l.detach())/max(float(v.detach()),1e-20) for l,v in zip(limits,actual)])
  if ratio>=1-1e-6:
   return field,dict(old_host_union_norm=float(denom.detach()),old_union_pixels=int(union_mask(z).sum()),absolute_cap=float(cap.detach()),
    actual_delta_norm=float(norm.detach()),relative_l2_old_union=float((norm/denom).detach()),allocated_energy_fraction=sum(s['share'] for s in specs),
    component_norms={s['name']:float(v.detach()) for s,v in zip(specs,actual)},component_caps={s['name']:float(v.detach()) for s,v in zip(specs,limits)},
    content_actual_energy=sum(float(v.detach())**2 for s,v in zip(specs,actual) if s['side']==16),stored_dtype=str(z.dtype),support_disjoint=True)
  alpha=alpha*min(1.,ratio*.995)
 raise ValueError('Stored-dtype budget violation')

def geometry_check():
 specs=components(Assets('cpu',True),'nine');used=torch.zeros(1,1,64,64,dtype=torch.bool);rows=[]
 for s in specs:
  mask=mask_for(s,'cpu')>0;full=geo.insert(torch.zeros(1,1,64,64),mask.float(),s['point']).bool()
  if (used&full).any():raise ValueError('Overlapping actual supports '+s['name'])
  used|=full;rows.append({**s,'nonzero_cells':int(mask.sum())})
 for angle in ANGLES:
  points=[geo.move(p,angle,(128,128)) for p in ((0,0),(512,0),(0,512),(512,512))]
  if not all(0<=x<=768 and 0<=y<=768 for x,y in points):raise ValueError('Original frame clipped')
 if int(union_mask(torch.zeros(1,16,64,64)).sum())!=1600:raise ValueError('Budget denominator drift')
 return dict(components=rows,old_union_cells=1600,actual_union_cells=int(used.sum()),supports_disjoint=True,frame_preserved_all_angles=True)

observed=old.previous.old.dual.observed
def point(site,angle):return geo.move(POINTS[site],angle,(128,128))

def spatial_competition(field,assets,target,index,active_points):
 windows=F.unfold(field,kernel_size=SIDE).transpose(1,2).reshape(-1,16,SIDE,SIDE)
 scores=torch.cat([assets.marker_bank(windows[k:k+64]) for k in range(0,len(windows),64)])
 cols=field.shape[-1]-SIDE+1;offsets=torch.arange(len(windows),device=field.device)
 points=torch.stack(((offsets%cols+SIDE//2)*8,(offsets//cols+SIDE//2)*8),1)
 outside=torch.ones(len(windows),device=field.device,dtype=torch.bool)
 for p in active_points:outside&=(points-torch.as_tensor(p,device=field.device)).square().sum(1)>16**2
 margins,legal=score_margins(scores,len(assets.identities));eligible=outside&legal&(margins>0)
 highest=torch.where(eligible,margins,torch.zeros_like(margins)).max()
 local=assets.scores(field,target,assets.marker_bank);other=torch.cat((local[:index],local[index+1:]));gap=local[index]-other.max()
 return F.relu(.015+highest-gap),dict(target_score=float(local[index].detach()),target_margin=float(gap.detach()),highest_false_location_margin=float(highest.detach()))

def optimize(rt,cache,assets,assign,arm,dest):
 dest.mkdir(parents=True,exist_ok=True);ck=dest/'checkpoint.pt';ledger=dest/'attempts.json'
 params=torch.nn.Parameter(initial_parameters(assets,arm));opt=torch.optim.Adam([params],lr=.08);done=[];logs=[];costs=[]
 if ck.exists():
  state=m.load_tensor(ck);params.data.copy_(state['parameters'].to(rt.device));opt.load_state_dict(state['optimizer'])
  done,logs,costs=state['completed'],state['logs'],state['costs']
 if done!=list(range(len(done))):raise ValueError('Invalid committed steps')
 reserved=a.read(ledger)['reserved'] if ledger.exists() else 0
 if reserved!=len(done):
  # A killed iteration never committed parameters/Adam state. Retain reservation
  # history, restore the last committed state, and account recomputation explicitly.
  if reserved!=len(done)+1:raise ValueError('Unexpected reservation history')
  event=dict(abandoned_reservation=reserved,committed=len(done),reason='interrupted before atomic checkpoint; replay from committed state')
  with (dest/'interrupted_updates.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
  state=a.read(ledger);state['reserved']=len(done);a.atomic_json(ledger,state)
 z=cache['z18'].to(rt.device).to(rt.dtype);meter=CountedRuntime(rt);attempt_started=time.perf_counter();initial_committed=len(done)
 if assets.reference_bank.carriers.shape[0]!=9:raise ValueError('TRAIN banks required')
 if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
 try:
  while len(done)<16:
   step=m.reserve(ledger,16);tick=time.perf_counter();before=dict(meter.counts);opt.zero_grad(set_to_none=True)
   field,budget=make_field(params,z,assign,arm,assets);rgb=core.quantize_ste(meter.decode(meter.tail(field,cache)))
   leaf=rgb.detach().requires_grad_(True);details=[]
   for idx,marker in enumerate(IDENTITIES):
    angle=marker['channel'];encoded=meter.encode(observed(leaf,angle));pt=point(marker['site'],angle)
    scores=assets.scores(encoded,pt,assets.marker_bank)
    extra,info=spatial_competition(encoded,assets,pt,idx,[point(x['site'],angle) for x in IDENTITIES])
    loss=(j.rank_loss(scores,idx,.015)+extra)*(.4/21)
    if not torch.isfinite(loss):raise ValueError('Nonfinite marker loss')
    loss.backward();details.append(dict(task='marker',channel=angle,loss=float(loss.detach()),**info));del encoded,scores,loss,extra
   for angle in (-20,0,20):
    view=leaf if angle==0 else core.quantize_ste(geo.rectify(observed(leaf,angle),angle,(128,128)))
    encoded=meter.encode(view);loss=.5*j.rank_loss(assets.scores(encoded,geo.ORIGIN,assets.reference_bank),0,.015)
    if arm=='nine':
     for slot in range(1,10):loss=loss+.5/9*j.rank_loss(assets.scores(encoded,old.COPY_POINTS[slot-1],assets.copy_banks[slot-1]),0,.015)
    loss=loss*.2
    if not torch.isfinite(loss):raise ValueError('Nonfinite content/reference loss')
    loss.backward();details.append(dict(task='reference_content',angle=angle,loss=float(loss.detach())));del encoded,loss,view
   if leaf.grad is None or not torch.isfinite(leaf.grad).all():raise ValueError('Invalid leaf gradient')
   rgb.backward(leaf.grad)
   if params.grad is None or not torch.isfinite(params.grad).all():raise ValueError('Invalid parameters gradient')
   opt.step();synchronize()
   if not torch.isfinite(params).all():raise ValueError('Nonfinite parameters')
   costs.append({**{k:meter.counts[k]-before[k] for k in before},'seconds':time.perf_counter()-tick})
   logs.append(dict(step=step,tasks=details,**budget));done.append(step)
   m.save_tensor(ck,dict(parameters=params.detach().cpu(),optimizer=opt.state_dict(),completed=done,logs=logs,costs=costs))
   a.atomic_json(dest/'progress.json',dict(completed=len(done),planned=16,last_step_seconds=costs[-1]['seconds']))
   print('Write',assign['source'],arm,len(done),'/16; seconds',round(costs[-1]['seconds'],1),flush=True);del field,rgb,leaf
 finally:
  with (dest/'execution_attempts.jsonl').open('a') as f:f.write(json.dumps(dict(initial_committed=initial_committed,final_committed=len(done),
   logical_calls=meter.counts,seconds=time.perf_counter()-attempt_started,scope='includes uncommitted work before ordinary interruption; hard-kill elapsed may be unknown'))+'\n')
  a.atomic_json(dest/'cost.json',dict(committed=len(done),reserved=a.read(ledger)['reserved'] if ledger.exists() else 0,seconds=sum(x['seconds'] for x in costs),
   logical_calls={k:sum(x[k] for x in costs) for k in ('encode','decode','tail')},calls_this_attempt=meter.counts,updates=logs,
   backward_calls_committed=25*len(done),peak_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0))
 return params.detach()
