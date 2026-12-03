"""Frozen route-specific scans with additional after-selection audit data."""
import spatial_bootstrap
import math, time
import numpy as np
import torch
from torch.nn import functional as F
from common import core
import geometry as geo
from readers import suppress, synchronize
from phase_reader import PHASES


class ObjectiveScanner:
    def __init__(self, runtime, assets): self.rt,self.assets=runtime,assets
    @torch.no_grad()
    def scan(self, rgb):
        synchronize(); start=time.perf_counter()
        h,w=rgb.shape[-2:];center=(w/2,h/2);padded=F.pad(rgb,(32,32,32,32),value=128/255)
        points=geo.grid(*padded.shape[-2:],padded.device);candidates=[];lattices=[];counts=[]
        angles=(0,) if self.assets.variant=='ABC' else (-10,0,10)
        for angle in angles:
            view=geo.rotate_canvas(padded,-angle)
            for dx,dy in PHASES:
                shifted=view if dx==dy==0 else geo.sample(view,points+view.new_tensor((dx,dy)))
                field=self.rt.encode(core.quantize_ste(shifted));fh,fw=field.shape[-2:];cols=fw-23
                windows=F.unfold(field,kernel_size=24).transpose(1,2).reshape(-1,16,24,24)
                scores=torch.cat([self.assets.marker_bank(windows[k:k+64]) for k in range(0,len(windows),64)])
                if not torch.isfinite(scores).all():raise ValueError('Nonfinite scan')
                values,indices=scores.topk(2,dim=1);margins=values[:,0]-values[:,1]
                offsets=((indices[:,0]<len(self.assets.identities))&(margins>0)).nonzero().flatten()
                records=torch.stack((offsets,indices[offsets,0],margins[offsets],values[offsets,0],values[offsets,1]),1).cpu().tolist()
                count=0
                for offset,index,margin,first,second in records:
                    offset,index=int(offset),int(index)
                    point=geo.move(((offset%cols+12)*8+dx-32,(offset//cols+12)*8+dy-32),angle,origin=center)
                    if not (0<=point[0]<w and 0<=point[1]<h):continue
                    identity=self.assets.identities[index];geometry_channel=identity['channel'] if self.assets.variant=='ABC' else 0;theta=angle+geometry_channel
                    if not self.assets.angle_bounds[0]<=theta<=self.assets.angle_bounds[1]:continue
                    candidates.append({'site':identity['site'],'channel':geometry_channel,'code_label':identity['channel'],'marker_index':index,
                        'observed_point':point,'coarse_angle':theta,'scan_view_angle':angle,'marker_margin':margin,
                        'sampling_phase':[dx,dy],'winner_score':first,'runner_score':second})
                    count+=1
                counts.append({'view_angle':angle,'phase':[dx,dy],'valid_candidates':count})
                lattices.append({'view_angle':angle,'phase':[dx,dy],'rows':fh-23,'cols':cols,'scores':scores.cpu().numpy()})
                del scores,windows,field
        candidates.sort(key=lambda c:-c['marker_margin'])
        # Frozen detector receives only original proposal fields; added audit scores stay outside it.
        chosen=suppress(candidates,2)
        proposals=[{k:v for k,v in c.items() if k not in ('winner_score','runner_score')} for c in chosen]
        synchronize()
        return {'proposals':proposals,'all_candidates':candidates,'raw_candidate_count':len(candidates),
            'phase_counts':counts,'cost':{'vae_encodes':len(angles)*16,'seconds':time.perf_counter()-start},
            'observed_size':[w,h],'scope':'RGB/key/public-assets only; frozen scanner arithmetic'},lattices


def audit(scan,lattices,assignment,pose,assets):
    channel=assignment['channel'] if assets.variant=='ABC' else 0
    target_index=assets.identity_index(assignment['site'],assignment['channel'])
    truth=geo.move(geo.SITES[assignment['site']],pose['angle'],(-pose['crop'][0],-pose['crop'][1]))
    def correct(c):
        return c['marker_index']==target_index and c['site']==assignment['site'] and c['channel']==channel and abs(c['coarse_angle']-pose['angle'])<=2 and math.dist(c['observed_point'],truth)<=16
    candidates=scan['all_candidates'];dedup=suppress(candidates)
    true_candidates=[c for c in candidates if correct(c)]
    false_location=[c for c in candidates if math.dist(c['observed_point'],truth)>16]
    false_pose=[c for c in candidates if not correct(c)]
    primary_view=pose['angle']-channel; local=[];w,h=scan['observed_size']
    for lattice in lattices:
        # Exact alignment view for diagnosis only. No such view -> leave diagnostic absent.
        if lattice['view_angle']!=primary_view:continue
        q=geo.move(truth,-lattice['view_angle'],origin=(w/2,h/2));dx,dy=lattice['phase']
        x=int(round((q[0]-dx+32)/8-12));y=int(round((q[1]-dy+32)/8-12))
        if not (0<=x<lattice['cols'] and 0<=y<lattice['rows']):continue
        values=lattice['scores'][y*lattice['cols']+x];other=np.delete(values,target_index)
        local.append({'phase':[dx,dy],'view_angle':lattice['view_angle'],'identity_rank':1+int((other>=values[target_index]).sum()),
            'target_score':float(values[target_index]),'target_margin':float(values[target_index]-other.max())})
    return {'primary':pose['angle']==assignment['channel'],
        'top1':bool(scan['proposals'] and correct(scan['proposals'][0])), 'top2':any(correct(c) for c in scan['proposals']),
        'first_correct_raw_rank':next((i+1 for i,c in enumerate(candidates) if correct(c)),None),
        'first_correct_nms_rank':next((i+1 for i,c in enumerate(dedup) if correct(c)),None),
        'true_candidate_margin':true_candidates[0]['marker_margin'] if true_candidates else None,
        'true_candidate_score':true_candidates[0]['winner_score'] if true_candidates else None,
        'highest_false_location_margin':false_location[0]['marker_margin'] if false_location else None,
        'highest_false_pose_margin':false_pose[0]['marker_margin'] if false_pose else None,
        'nearest_lattice_diagnostics':local, 'truth_marker':truth,
        'scope':'evaluation after blind scan; no truth used to retain or rank proposals'}
