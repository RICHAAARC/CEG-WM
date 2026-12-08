"""Nine public regions; fixed old absolute budget, disjoint latent supports."""
import copy
import torch
from torch.nn import functional as F
from common import core, j
import geometry as geo
import copy_method as previous
from copy_method import CountedRuntime, synchronize, MASTER, WRONG_MASTER, THRESHOLD

COPY_SIDE = 16
COPY_POINTS = ((64.,64.),(256.,64.),(448.,64.),(64.,256.),(320.,320.),
               (448.,256.),(64.,448.),(256.,448.),(448.,448.))
SINGLE_SLOT = 7
CASES = [dict(name='clean',angle=0,crop=[0,0,768,768]),
         dict(name='rotate46',angle=46,crop=[0,0,768,768]),
         dict(name='crop_mild',angle=46,crop=[0,0,768,568]),
         dict(name='crop_strong',angle=46,crop=[0,0,600,568])]
BOUNDARY_BAND_PX = 8.
CONFIG = {**copy.deepcopy(previous.CONFIG), 'stage':'nine_region_sampling_closure_v1',
 'arms':['single','nine','no_content','unmarked'], 'cases':CASES,
 'angles':[0,46],
 'modes':['single','nine'], 'copy_points':COPY_POINTS, 'copy_side_latent':COPY_SIDE,
 'single_slot':SINGLE_SLOT, 'layout':'public row-major3x3 cells; content centers64/256/448 except middle cell at320,320;16x16 content windows;24x24 marker/reference windows unchanged',
 'carrier_support':'content radial taper radius6.5latent, inner4.5; exclude BOTH fixed marker and reference radial supports before normalization, in all arms and keys; windows may overlap but nominal nonzero latent supports do not',
 'budget_denominator':'EXACT archived three-window host union1600latent pixels; .048 upper bound; not nine-region union',
 'allocation':'marker45=.25, marker47=.25, reference=.25, content total=.25 squared amplitude quotas; single slot7=.25; nine slots=.25/9 each; no_content omits .25 without redistribution; stored dtype actuals logged',
 'content_identity':'master:content, position-derived nine-v1:slot:N; alternate identities coherent across slots but TRAIN8 and EVAL32 disjoint; repeated attribution not bits/ECC',
 'controls':'no_content separately optimized16 total steps for two markers and reference; content quota omitted, not redistributed; unmarked and independent wrong master run complete detector',
 'training_views':'marker spatial competition at45/47; shared reference/content encodings atclean/45/47; mean over active content copies;5views per total update',
 'reference_pose_search':'up to81 coarse+175 fine reference-only views per top2-derived candidate; no4px measured-anchor hard exclusion; fixed channel bounds',
 'visibility':'full128px read-window corners before content: clearance>=8 interior,[-8,8) boundary_uncertain read once with fixed gray fill,<-8 excluded; no content-dependent location or visibility selection',
 'boundary_band_px':BOUNDARY_BAND_PX,
 'acceptance':'single public mode uses slot7; nine mode requires>=2 supports and no credible competing identity in ANY read region; exactly1 readable region can report single_copy only; >=2 readable with1 support rejects; incompatible passing pose classes ambiguous',
 'threshold_identity':'0.027525536715984344 is a predeclared development scalar only;16x16 new feature dimension and aggregation UNCALIBRATED; no fixed FPR or cross-window calibration claim',
 'crop_scope':'fixed padded46degree rotation then one-sided bottom / bottom+right crop, no resize; surviving full windows have>=16px truth clearance; missing/partial supports audited before model',
 'reader_changes':'bounded reference-only coarse+fine pose search; no uncalibrated4px observed-anchor exclusion during refinement; final true geometry .5deg/4px diagnostic unchanged',
 'automatic_expansion':False}


def content_mask(slot, device='cpu'):
    blocked = torch.zeros(1,1,64,64,device=device)
    for point in (*geo.SITES,geo.ORIGIN):
        blocked = geo.insert(blocked,(geo.support(device)>0).float(),point)
    yy,xx=torch.meshgrid(torch.arange(16,device=device)-7.5,torch.arange(16,device=device)-7.5,indexing='ij')
    radial=((6.5-torch.hypot(xx,yy))/2).clamp(0,1)[None,None]
    return radial*(geo.patch(blocked,COPY_POINTS[slot-1],16)==0)


class Assets(previous.old.Assets):
    def __init__(self,device,training=False,master=MASTER):
        super().__init__(device,training,master)
        namespace,n=('TRAIN',8) if training else ('EVAL',32)
        self.copy_keys=[f'{self.content_key}:nine-v1:slot:{s}' for s in range(1,10)]
        self.copy_masks=[content_mask(s,device) for s in range(1,10)]
        self.copy_labels=['expected']+[f'{namespace}:alternative:{i}' for i in range(n)]
        self.copy_banks=[]
        for slot,key in enumerate(self.copy_keys,1):
            keys=[key]+[f'{master}:content:{namespace}:alternative:{i}:nine-v1:slot:{slot}' for i in range(n)]
            self.copy_banks.append(core.Correlation(torch.cat([self.copy_carrier(k,slot) for k in keys])))

    def copy_carrier(self,key,slot):
        return core.unit(j.carrier(key,self.device)[...,4:20,4:20]*content_mask(slot,self.device))

    def scores(self,field,point,bank):
        return bank(geo.patch(field,point,bank.carriers.shape[-1]))[0]


def slots(arm):
    return {'single':[SINGLE_SLOT],'nine':list(range(1,10)),'no_content':[]}[arm]


def components(assets,assignment,arm):
    out=[dict(name='marker'+str(x['channel']),key=assets.keys[assets.identity_index(x['site'],x['channel'])],
              point=geo.SITES[x['site']],angle=-x['channel'],share=.25,side=24) for x in assignment['markers']]
    out.append(dict(name='reference',key=assets.origin_key,point=geo.ORIGIN,angle=0,share=.25,side=24))
    ss=slots(arm)
    out.extend(dict(name='copy'+str(s),key=assets.copy_keys[s-1],point=COPY_POINTS[s-1],angle=0,
                    share=.25/len(ss),side=16,slot=s) for s in ss)
    return out


def initial_parameters(assets,assignment,arm):
    values=[]
    for spec in components(assets,assignment,arm):
        value=assets.carrier(spec['key']) if spec['side']==24 else F.pad(assets.copy_carrier(spec['key'],spec['slot']),(4,4,4,4))
        values.append(value*96)
    return torch.cat(values)


def make_field(params,z,assignment,arm,assets):
    import math
    specs=components(assets,assignment,arm)
    if len(params)!=len(specs):raise ValueError('Component count mismatch')
    units=[];masks=[]
    for param,spec in zip(params,specs):
        support=geo.support(z.device) if spec['side']==24 else content_mask(spec['slot'],z.device)
        local=param[None] if spec['side']==24 else param[None,...,4:20,4:20]
        local=local*support
        if spec['angle']:local=core.rotate(local,spec['angle'])*support
        units.append(geo.insert(torch.zeros_like(z,dtype=torch.float32),core.unit(local),spec['point']))
        masks.append(geo.insert(torch.zeros_like(z[:,:1],dtype=torch.float32),(support>0).float(),spec['point']).bool())
    if any(bool((x&y).any()) for i,x in enumerate(masks) for y in masks[i+1:]):raise ValueError('Overlapping nominal component supports')
    denom=(z.float()*previous.old.union_mask(z)).norm();cap=.048*denom
    raw=sum(u*math.sqrt(s['share']) for u,s in zip(units,specs));alpha=cap
    for _ in range(12):
        field=(z.float()+alpha*raw).to(z.dtype);delta=field.float()-z.float();norm=delta.norm()
        limits=[cap*math.sqrt(s['share']) for s in specs];actual=[(delta*mask).norm() for mask in masks]
        limit=cap*math.sqrt(sum(s['share'] for s in specs))
        ratio=min([float(limit.detach())/max(float(norm.detach()),1e-20)]+[float(l.detach())/max(float(v.detach()),1e-20) for l,v in zip(limits,actual)])
        if ratio>=1-1e-6:
            return field,dict(old_host_union_norm=float(denom.detach()),old_union_pixels=int(previous.old.union_mask(z).sum()),
                absolute_cap=float(cap.detach()),actual_delta_norm=float(norm.detach()),relative_l2_old_union=float((norm/denom).detach()),
                global_relative_l2=float((norm/z.float().norm()).detach()),allocated_energy_fraction=sum(s['share'] for s in specs),
                component_norms={s['name']:float(v.detach()) for s,v in zip(specs,actual)},
                component_caps={s['name']:float(v.detach()) for s,v in zip(specs,limits)},
                content_actual_energy=sum(float(v.detach())**2 for s,v in zip(specs,actual) if s['side']==16),
                content_nominal_energy=float(cap.detach())**2*(.25 if slots(arm) else 0),
                stored_dtype=str(z.dtype),support_disjoint=True)
        alpha=alpha*min(1.,ratio*.995)
    raise ValueError('Stored dtype budget violation')


observed=previous.observed
pose_truth=previous.pose_truth


def corners(point,angle,t,half=64):
    return [geo.move((point[0]+dx,point[1]+dy),angle,t) for dx in (-half,half) for dy in (-half,half)]


def visibility(pose,width,height):
    out=[]
    for slot,point in enumerate(COPY_POINTS,1):
        pts=corners(point,pose['angle'],pose['translation'])
        clearance=min(min(x,y,width-x,height-y) for x,y in pts)
        out.append(dict(slot=slot,clearance_px=clearance,fully_visible=clearance>=-1e-9,
            readable=clearance>=-BOUNDARY_BAND_PX,category='interior' if clearance>=BOUNDARY_BAND_PX else 'boundary_uncertain' if clearance>=-BOUNDARY_BAND_PX else 'excluded'))
    return out


def visible_copies(pose,width,height):
    return [x['slot'] for x in visibility(pose,width,height) if x['fully_visible']]


def support_geometry():
    rows=[];supports={}
    for s,point in enumerate(COPY_POINTS,1):
        mask=content_mask(s)[0,0];yx=(mask>0).nonzero().tolist()
        # Latent cell corners, not just centers, form the nominal support footprint.
        supports[s]=[(point[0]+(x-8+dx)*8,point[1]+(y-8+dy)*8) for y,x in yx for dx in (0,1) for dy in (0,1)]
        if not yx:raise ValueError('Empty content support')
    for case,expected in zip(CASES,(list(range(1,10)),list(range(1,10)),[1,2,3,5,6,9],[1,2,3,5])):
        angle,t=pose_truth(case);l,top,r,b=case['crop'];w,h=r-l,b-top;pose=dict(angle=angle,translation=t)
        vv=visibility(pose,w,h);full=[x['slot'] for x in vv if x['fully_visible']]
        if full!=expected:raise ValueError(('Unexpected geometric crop',case,full))
        if case['name'].startswith('crop') and min(x['clearance_px'] for x in vv if x['fully_visible'])<16:raise ValueError('Insufficient retained-window margin')
        refs={name:min(min(x,y,w-x,h-y) for x,y in corners(pt,angle,t,96)) for name,pt in [('marker0',geo.SITES[0]),('marker1',geo.SITES[1]),('reference',geo.ORIGIN)]}
        if min(refs.values())<16:raise ValueError('Reference/marker margin insufficient')
        footprints=[]
        for s,points in supports.items():
            pp=[geo.move(p,angle,t) for p in points];inside=[0<=x<=w and 0<=y<=h for x,y in pp]
            footprints.append(dict(slot=s,nonzero_latent_pixels=int((content_mask(s)>0).sum()),
                nominal_support_state='fully_retained' if all(inside) else 'fully_removed' if not any(inside) else 'partial'))
        rows.append(dict(case=case,observed_size=[w,h],expected_visible=full,visibility=vv,
            marker_reference_readwindow_clearance_px=refs,content_support=footprints,
            scope='public geometry computed before models; VAE RGB influence not compact support'))
    return rows


def optimize(rt,cache,assets,assignment,arm,dest):
    """One optimizer,16 total committed updates; all copies share each encoded view."""
    import time
    from common import a,m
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
            field,budget=make_field(params,z,assignment,arm,assets)
            rgb=core.quantize_ste(meter.decode(meter.tail(field,cache)));leaf=rgb.detach().requires_grad_(True);details=[]
            for marker in assignment['markers']:
                angle=marker['channel'];encoded=meter.encode(previous.old.dual.observed(leaf,angle));pt=previous.old.dual.point(marker['site'],angle)
                idx=assets.identity_index(marker['site'],marker['channel']);scores=assets.scores(encoded,pt,assets.marker_bank)
                extra,info=previous.old.dual.spatial_competition(encoded,assets,pt,idx,[previous.old.dual.point(x['site'],angle) for x in assignment['markers']])
                loss=(j.rank_loss(scores,idx,.015)+extra)/5
                if not torch.isfinite(loss):raise ValueError('Nonfinite marker loss')
                loss.backward();details.append(dict(task='marker',angle=angle,loss=float(loss.detach()),**info));del encoded,scores,extra,loss
            for angle in (0,45,47):
                view=leaf if angle==0 else core.quantize_ste(geo.rectify(previous.old.dual.observed(leaf,angle),angle,(128,128)))
                encoded=meter.encode(view);ref=assets.scores(encoded,geo.ORIGIN,assets.reference_bank)
                loss=.5*j.rank_loss(ref,0,.015);ss=slots(arm);slot_losses={}
                for s in ss:
                    value=j.rank_loss(assets.scores(encoded,COPY_POINTS[s-1],assets.copy_banks[s-1]),0,.015)
                    loss=loss+.5/len(ss)*value;slot_losses[str(s)]=float(value.detach())
                loss=loss/5
                if not torch.isfinite(loss):raise ValueError('Nonfinite reference/content loss')
                loss.backward();details.append(dict(task='reference_and_copies',angle=angle,copies=ss,slot_losses=slot_losses,loss=float(loss.detach())))
                del encoded,ref,view,loss
            if leaf.grad is None or not torch.isfinite(leaf.grad).all():raise ValueError('Invalid leaf gradient')
            rgb.backward(leaf.grad)
            if params.grad is None or not torch.isfinite(params.grad).all():raise ValueError('Invalid parameter gradient')
            opt.step()
            if not torch.isfinite(params).all():raise ValueError('Nonfinite params')
            synchronize();costs.append({**{k:meter.counts[k]-before[k] for k in before},'seconds':time.perf_counter()-tick})
            logs.append(dict(step=step,tasks=details,**budget));done.append(step)
            m.save_tensor(ck,dict(parameters=params.detach().cpu(),optimizer=opt.state_dict(),completed=done,logs=logs,costs=costs))
            a.atomic_json(dest/'progress.json',dict(completed=len(done),planned=16,last_step_seconds=costs[-1]['seconds']))
            print('Write',assignment['source'],arm,len(done),'/16',flush=True);del field,rgb,leaf
    finally:
        a.atomic_json(dest/'cost.json',dict(committed=len(done),reserved=a.read(ledger)['reserved'] if ledger.exists() else 0,
            seconds=sum(x['seconds'] for x in costs),logical_calls={k:sum(x[k] for x in costs) for k in ('encode','decode','tail')},
            calls_this_attempt=meter.counts,updates=logs,peak_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0))
    return params.detach()
