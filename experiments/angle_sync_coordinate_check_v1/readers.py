"""Saved-RGB acquisition tracing and a bounded reference-only refinement contrast."""
import math,time
import torch
from torch.nn import functional as F
from common import core
import geometry as geo
from assets import information
from blind import Detector

def synchronize():
    if torch.cuda.is_available():torch.cuda.synchronize()

def suppress(candidates,limit=None):
    chosen=[]
    for value in candidates:
        if any(x['site']==value['site'] and abs(x['coarse_angle']-value['coarse_angle'])<=2 and
               math.dist(x['observed_point'],value['observed_point'])<=16 for x in chosen):continue
        chosen.append(value)
        if limit is not None and len(chosen)==limit:break
    return chosen

class TracedDetector(Detector):
    """Original scanner arithmetic/order; retain image-derived data for later audit."""
    def scan(self,rgb):
        synchronize();start=time.perf_counter()
        h,w=rgb.shape[-2:];center=(w/2,h/2);candidates=[];self.lattice=[]
        padded=F.pad(rgb,(32,32,32,32),value=128/255);nvalid=len(self.assets.identities)
        for view_angle in self.assets.scan_angles:
            field=self.encode(geo.rotate_canvas(padded,-view_angle));fh,fw=field.shape[-2:];cols=fw-23
            windows=F.unfold(field,kernel_size=24).transpose(1,2).reshape(-1,16,24,24)
            scores=torch.cat([self.assets.marker_bank(windows[start:start+64]) for start in range(0,len(windows),64)])
            values,indices=scores.topk(2,dim=1);margins=values[:,0]-values[:,1]
            offsets=((indices[:,0]<nvalid)&(margins>0)).nonzero().flatten()
            records=torch.stack((offsets,indices[offsets,0],margins[offsets]),dim=1).cpu().tolist()
            for offset,idx,margin in records:
                offset,idx=int(offset),int(idx);px=(offset%cols+12)*8-32;py=(offset//cols+12)*8-32
                point=geo.move((px,py),view_angle,origin=center)
                if not (0<=point[0]<w and 0<=point[1]<h):continue
                identity=self.assets.identities[idx];angle=view_angle+identity['channel']
                if not self.assets.angle_bounds[0]<=angle<=self.assets.angle_bounds[1]:continue
                candidates.append({'site':identity['site'],'channel':identity['channel'],'marker_index':idx,
                    'observed_point':point,'coarse_angle':angle,'scan_view_angle':view_angle,'marker_margin':margin})
            self.lattice.append({'angle':view_angle,'cols':cols,'rows':fh-23,'scores':scores.cpu()})
        candidates.sort(key=lambda x:-x['marker_margin']);self.candidates=candidates
        chosen=suppress(candidates,2);synchronize();self.scan_seconds=time.perf_counter()-start
        return chosen,len(candidates)

class JointReferenceDetector(Detector):
    def __init__(self,runtime,assets,public_scan):
        super().__init__(runtime,assets);self.public_scan=public_scan

    def scan(self,rgb):
        # Same RGB-derived proposals as baseline; no source identity or truth.
        return self.public_scan

    def refine(self,rgb,proposal):
        site=geo.SITES[proposal['site']];angle_results=[];winner=None;winner_field=None;ties=0
        for da in (-2,-1.5,-1,-.5,0,.5,1,1.5,2):
            angle=proposal['coarse_angle']+da
            if not self.assets.angle_bounds[0]<=angle<=self.assets.angle_bounds[1]:continue
            t=geo.translation_from_anchor(proposal['observed_point'],site,angle)
            if not self.reference_visible(rgb,t):continue
            field=self.encode(geo.rectify(rgb,angle,t));coarse=None
            for dy in (-8,0,8):
                for dx in (-8,0,8):
                    info=information(self.assets.scores(field,(256+dx,256+dy),self.assets.reference_bank))
                    row={'angle':angle,'translation':geo.shift_translation(t,angle,dx,dy),'reference':info,
                         'angle_boundary':abs(da)==2,'coarse_reference_shift':[dx,dy]}
                    if coarse is None or info['margin']>coarse['reference']['margin']:coarse=row
            # Crucial contrast: polish xy for EVERY angle, before angle selection.
            polished=None;polished_field=None;angle_ties=0
            for dy in (-4,-2,0,2,4):
                for dx in (-4,-2,0,2,4):
                    tt=geo.shift_translation(coarse['translation'],angle,dx,dy)
                    if not self.reference_visible(rgb,tt):continue
                    ff=self.encode(geo.rectify(rgb,angle,tt))
                    info=information(self.assets.scores(ff,geo.ORIGIN,self.assets.reference_bank))
                    row={**coarse,'translation':tt,'reference':info,'polish_offset':[dx,dy],
                         'translation_boundary':abs(dx)==4 or abs(dy)==4}
                    if polished is None or info['margin']>polished['reference']['margin']:
                        polished,polished_field,angle_ties=row,ff,1
                    elif info['margin']==polished['reference']['margin']:angle_ties+=1
            if polished is None:continue
            angle_results.append({**polished,'xy_ties':angle_ties,'coarse_margin':coarse['reference']['margin']})
            if winner is None or polished['reference']['margin']>winner['reference']['margin']:
                winner,winner_field,ties=polished,polished_field,angle_ties
            elif polished['reference']['margin']==winner['reference']['margin']:ties+=angle_ties
        if winner is None:return {'status':'predicted_reference_outside_or_no_pose','proposal':proposal},None
        status='unique'
        if ties!=1:status='tied_reference_pose'
        elif winner['angle_boundary']:status='angle_search_boundary'
        elif not winner['reference']['pass']:status='reference_rejected'
        return {'status':status,'proposal':proposal,**winner,'reference_curve':angle_results},winner_field

def crop_geometry(assignment,pose):
    """Nominal support geometry only, not proof of final RGB signal retention."""
    left,top,right,bottom=pose['crop'];h,w=bottom-top,right-left;t=(-left,-top);rows={}
    for name,p in (('marker',geo.SITES[assignment['site']]),('origin',geo.ORIGIN)):
        point=geo.move(p,pose['angle'],t)
        corners=[geo.move((p[0]+dx,p[1]+dy),pose['angle'],t) for dx in (-96,96) for dy in (-96,96)]
        rows[name]={'point':point,'disk84_edge_clearance':min(point[0],w-point[0],point[1],h-point[1])-84,
            'full_192_square_inside':all(0<=x<=w and 0<=y<=h for x,y in corners),
            'square_corners':corners}
    return {'observed_size':[h,w],**rows,'origin_equals_observed_center':rows['origin']['point']==[w/2,h/2],
            'scope':'nominal support only; remaining sampling and VAE may spread changes beyond it'}

@torch.no_grad()
def acquisition_audit(detector,rgb,assignment,pose,phase_probe=False):
    """Evaluation-only truth enters AFTER both blind decisions, never their selectors."""
    theta=pose['angle'];channel=assignment['channel'] if detector.assets.variant=='ABC' else 0
    t=(-pose['crop'][0],-pose['crop'][1]);point=geo.move(geo.SITES[assignment['site']],theta,t)
    index=detector.assets.identity_index(assignment['site'],assignment['channel'])
    def matches(p):return p['site']==assignment['site'] and p['channel']==channel and abs(p['coarse_angle']-theta)<=2 and math.dist(p['observed_point'],point)<=16
    def first(items):return next((i+1 for i,p in enumerate(items) if matches(p)),None)
    nms=suppress(detector.candidates)
    row={'raw_matching_rank':first(detector.candidates),'nms_matching_rank':first(nms),'valid_candidate_count':len(detector.candidates),
        'top2_coverage':any(matches(p) for p in nms[:2]),'top8_coverage':any(matches(p) for p in nms[:8]),
        'scope':'truth-labelled diagnostic; top8 is coverage only, NOT an expanded detector'}
    view_angle=theta-channel;grid_record=next(x for x in detector.lattice if x['angle']==view_angle)
    h,w=rgb.shape[-2:];vp=geo.move(point,-view_angle,origin=(w/2,h/2));vp=[x+32 for x in vp]
    col=max(0,min(grid_record['cols']-1,round(vp[0]/8)-12));rr=max(0,min(grid_record['rows']-1,round(vp[1]/8)-12))
    center=[(col+12)*8,(rr+12)*8];scores=grid_record['scores'][rr*grid_record['cols']+col]
    row.update(nearest_grid=information(scores,index),nearest_grid_distance_px=math.dist(vp,center),
               nearest_grid_view_angle=view_angle,phase_translation=[vp[i]-center[i] for i in range(2)])
    if phase_probe:
        padded=F.pad(rgb,(32,32,32,32),value=128/255);view=geo.rotate_canvas(padded,-view_angle)
        shifted=geo.sample(view,geo.grid(*view.shape[-2:],view.device)+view.new_tensor(row['phase_translation']))
        field=detector.rt.encode(core.quantize_ste(shifted))
        row['truth_phase_aligned']=information(detector.assets.scores(field,center,detector.assets.marker_bank),index)
    return row
