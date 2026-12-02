"""Fixed public RGB sampling phases; no truth or source-specific phase selection."""
import phase_bootstrap
import time,math
import torch
from torch.nn import functional as F
from common import core
import geometry as geo
from readers import suppress,synchronize

PHASES=tuple((dx,dy) for dy in (0,2,4,6) for dx in (0,2,4,6))

class PhaseScanner:
    def __init__(self,runtime,assets):self.rt,self.assets=runtime,assets

    @torch.no_grad()
    def scan(self,rgb,zero_phase_candidates):
        """zero_phase_candidates are obtained from this same RGB and key's blind scan."""
        synchronize();started=time.perf_counter();encodes=0
        h,w=rgb.shape[-2:];center=(w/2,h/2)
        padded=F.pad(rgb,(32,32,32,32),value=128/255)
        points=geo.grid(*padded.shape[-2:],padded.device)
        all_candidates=[];phase_counts=[];nvalid=len(self.assets.identities)
        for angle in self.assets.scan_angles:
            view=geo.rotate_canvas(padded,-angle)
            for dx,dy in PHASES:
                if dx==dy==0:
                    candidates=[{**x,'sampling_phase':[0,0]} for x in zero_phase_candidates if x['scan_view_angle']==angle]
                else:
                    shifted=geo.sample(view,points+view.new_tensor((dx,dy)))
                    field=self.rt.encode(core.quantize_ste(shifted));encodes+=1
                    fh,fw=field.shape[-2:];cols=fw-23
                    windows=F.unfold(field,kernel_size=24).transpose(1,2).reshape(-1,16,24,24)
                    scores=torch.cat([self.assets.marker_bank(windows[start:start+64]) for start in range(0,len(windows),64)])
                    values,indices=scores.topk(2,dim=1);margins=values[:,0]-values[:,1]
                    offsets=((indices[:,0]<nvalid)&(margins>0)).nonzero().flatten()
                    records=torch.stack((offsets,indices[offsets,0],margins[offsets]),1).cpu().tolist();candidates=[]
                    for offset,index,margin in records:
                        offset,index=int(offset),int(index)
                        # Sampling input at output+(dx,dy) moves its content left/up.
                        # Add that phase back BEFORE undoing the scan-view rotation.
                        px=(offset%cols+12)*8+dx-32;py=(offset//cols+12)*8+dy-32
                        point=geo.move((px,py),angle,origin=center)
                        if not (0<=point[0]<w and 0<=point[1]<h):continue
                        identity=self.assets.identities[index];theta=angle+identity['channel']
                        if not self.assets.angle_bounds[0]<=theta<=self.assets.angle_bounds[1]:continue
                        candidates.append({'site':identity['site'],'channel':identity['channel'],'marker_index':index,
                            'observed_point':point,'coarse_angle':theta,'scan_view_angle':angle,
                            'marker_margin':margin,'sampling_phase':[dx,dy]})
                    del windows,field,scores
                all_candidates.extend(candidates)
                phase_counts.append({'view_angle':angle,'phase':[dx,dy],'valid_candidates':len(candidates)})
        all_candidates.sort(key=lambda x:-x['marker_margin']);chosen=suppress(all_candidates,2)
        synchronize()
        return {'proposals':chosen,'raw_candidate_count':len(all_candidates),'phase_counts':phase_counts,
            'incremental_cost':{'vae_encodes':encodes,'seconds':time.perf_counter()-started},
            'public_phases':[list(x) for x in PHASES],
            'scope':'fixed all-image/all-key phase search, same top2; zero phase reused from same-image blind scanner'}

def typed_replay(current,previous,atol=1e-5):
    """Never collapse pixels, degrees, counts and correlation scores into one error."""
    changes=[];scores=[];pixels=[];angles=[];discrete=[];nonfinite=[]
    def walk(x,y,path):
        if isinstance(x,dict) and isinstance(y,dict):
            if x.keys()!=y.keys():changes.append(path+':keys')
            for k in x.keys()&y.keys():walk(x[k],y[k],path+'/'+k)
        elif isinstance(x,list) and isinstance(y,list):
            if len(x)!=len(y):changes.append(path+':length')
            for i,(a,b) in enumerate(zip(x,y)):walk(a,b,path+'/'+str(i))
        elif isinstance(x,(float,int)) and not isinstance(x,bool) and isinstance(y,(float,int)) and not isinstance(y,bool):
            delta=abs(x-y)
            if not math.isfinite(delta):nonfinite.append(path);changes.append(path);return
            if '/scores/' in path or 'margin' in path:scores.append(delta)
            elif any(k in path for k in ('translation/','observed_point/','observed_marker/','observed_origin/','reference_shift/','polish_offset/')):pixels.append(delta)
            elif path.endswith('/angle') or path.endswith('coarse_angle') or path.endswith('scan_view_angle'):angles.append(delta)
            else:discrete.append(delta)
            if delta>atol:changes.append(path)
        elif x!=y:changes.append(path)
    for key in ('status','pose','reference','content','content_accept','proposals','raw_candidate_count','refinements'):
        walk(current[key],previous[key],key)
    x,y=current['pose'],previous['pose']
    if x is None or y is None:pose_equal=x is y
    else:
        pose_equal=x['site']==y['site'] and x['channel']==y['channel'] and abs(x['angle']-y['angle'])<=atol
        pose_equal=pose_equal and all(abs(a-b)<=atol for a,b in zip(x['translation'],y['translation']))
    same_pose_score_error=None
    if pose_equal and x is not None and not nonfinite:
        same_pose_score_error=max(abs(a-b) for bank in ('content','reference') for a,b in zip(current[bank]['scores'],previous[bank]['scores']))
    return {'all_fields_within_tolerance':not changes,'content_accept_equal':current['content_accept']==previous['content_accept'],
        'selection_status_equal':current['status']==previous['status'],'selected_pose_equal':pose_equal,
        'max_score_field_change':max(scores,default=0),'max_coordinate_field_change_px':max(pixels,default=0),
        'max_angle_field_change_deg':max(angles,default=0),'max_discrete_field_change':max(discrete,default=0),
        'same_pose_selected_score_max_abs_error':same_pose_score_error,'mismatched_fields':changes[:30],
        'nonfinite_fields':nonfinite,
        'score_scope':'field changes can include different views; same-pose selected score error is reported separately'}
