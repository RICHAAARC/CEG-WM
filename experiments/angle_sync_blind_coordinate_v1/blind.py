"""Unknown-position/angle RGB-only rigid synchronization. No center assumption."""
import math,time
import torch
from torch.nn import functional as F
from common import core
import geometry as geo
from assets import information


class Detector:
    def __init__(self,runtime,assets):self.rt,self.assets=runtime,assets

    def encode(self,rgb):
        self.encodes+=1
        return self.rt.encode(core.quantize_ste(rgb))

    def scan(self,rgb):
        h,w=rgb.shape[-2:];center=(w/2,h/2);candidates=[]
        padded=F.pad(rgb,(32,32,32,32),value=128/255)
        nvalid=len(self.assets.identities)
        for view_angle in self.assets.scan_angles:
            field=self.encode(geo.rotate_canvas(padded,-view_angle))
            fh,fw=field.shape[-2:];cols=fw-23
            windows=F.unfold(field,kernel_size=24).transpose(1,2).reshape(-1,16,24,24)
            scores=torch.cat([self.assets.marker_bank(windows[start:start+64]) for start in range(0,len(windows),64)])
            values,indices=scores.topk(2,dim=1)
            margins=values[:,0]-values[:,1]
            valid=(indices[:,0]<nvalid)&(margins>0)
            # One host transfer per view, not one GPU synchronization per window.
            offsets=valid.nonzero().flatten()
            records=torch.stack((offsets,indices[offsets,0],margins[offsets]),dim=1).cpu().tolist()
            for offset,idx,margin in records:
                offset,idx=int(offset),int(idx)
                px=(offset%cols+12)*8-32;py=(offset//cols+12)*8-32
                point=geo.move((px,py),view_angle,origin=center)
                if not (0<=point[0]<w and 0<=point[1]<h):continue
                identity=self.assets.identities[idx];angle=view_angle+identity['channel']
                if not self.assets.angle_bounds[0]<=angle<=self.assets.angle_bounds[1]:continue
                candidates.append({'site':identity['site'],'channel':identity['channel'],'marker_index':idx,
                    'observed_point':point,'coarse_angle':angle,'scan_view_angle':view_angle,'marker_margin':margin})
            del windows,field
        candidates.sort(key=lambda x:-x['marker_margin'])
        chosen=[]
        for value in candidates:
            if any(x['site']==value['site'] and abs(x['coarse_angle']-value['coarse_angle'])<=2 and
                   math.dist(x['observed_point'],value['observed_point'])<=16 for x in chosen):continue
            chosen.append(value)
            if len(chosen)==2:break
        return chosen,len(candidates)

    @staticmethod
    def reference_visible(rgb,t):
        h,w=rgb.shape[-2:];x,y=geo.ORIGIN[0]+t[0],geo.ORIGIN[1]+t[1]
        return 84<=x<=w-84 and 84<=y<=h-84

    def refine(self,rgb,proposal):
        site=geo.SITES[proposal['site']];best=None;curve=[]
        # Each view is freshly sampled from the original observed RGB.
        for da in (-2,-1.5,-1,-.5,0,.5,1,1.5,2):
            angle=proposal['coarse_angle']+da
            if not self.assets.angle_bounds[0]<=angle<=self.assets.angle_bounds[1]:continue
            t=geo.translation_from_anchor(proposal['observed_point'],site,angle)
            if not self.reference_visible(rgb,t):continue
            field=self.encode(geo.rectify(rgb,angle,t))
            for dy in (-8,0,8):
                for dx in (-8,0,8):
                    scores=self.assets.scores(field,(256+dx,256+dy),self.assets.reference_bank)
                    info=information(scores)
                    row={'angle':angle,'translation':geo.shift_translation(t,angle,dx,dy),
                         'reference':info,'angle_boundary':abs(da)==2,'coarse_reference_shift':[dx,dy]}
                    curve.append({'angle':angle,'dx':dx,'dy':dy,'margin':info['margin']})
                    if best is None or info['margin']>best['reference']['margin']:best=row
        if best is None:return {'status':'predicted_reference_outside_or_no_pose','proposal':proposal},None
        # True RGB/VAE phase refinement of translation, not latent interpolation alone.
        polished=None;ties=0;best_field=None
        for dy in (-4,-2,0,2,4):
            for dx in (-4,-2,0,2,4):
                t=geo.shift_translation(best['translation'],best['angle'],dx,dy)
                if not self.reference_visible(rgb,t):continue
                field=self.encode(geo.rectify(rgb,best['angle'],t))
                info=information(self.assets.scores(field,geo.ORIGIN,self.assets.reference_bank))
                value={**best,'translation':t,'reference':info,'polish_offset':[dx,dy],
                       'translation_boundary':abs(dx)==4 or abs(dy)==4}
                if polished is None or info['margin']>polished['reference']['margin']:
                    polished,best_field,ties=value,field,1
                elif info['margin']==polished['reference']['margin']:ties+=1
        if polished is None:return {'status':'reference_outside_after_refinement','proposal':proposal},None
        status='unique'
        if ties!=1:status='tied_reference_pose'
        elif polished['angle_boundary']:status='angle_search_boundary'
        elif not polished['reference']['pass']:status='reference_rejected'
        return {'status':status,'proposal':proposal,**polished,'reference_curve':curve},best_field

    @torch.no_grad()
    def detect(self,rgb):
        """Only observed RGB. Public assets/runtime are bound at construction."""
        self.encodes=0
        if torch.cuda.is_available():torch.cuda.synchronize()
        started=time.perf_counter();proposals,count=self.scan(rgb);results=[];fields=[]
        for proposal in proposals:
            result,field=self.refine(rgb,proposal);results.append(result);fields.append(field)
        eligible=[i for i,x in enumerate(results) if x['status']=='unique']
        selected=None;status='rejected'
        if eligible:
            best=max(results[i]['reference']['margin'] for i in eligible)
            winners=[i for i in eligible if results[i]['reference']['margin']==best]
            if len(winners)==1:selected=winners[0];status='selected'
            else:status='ambiguous'
        content=None;pose=None;reference=None
        if selected is not None:
            r=results[selected];identity=r['proposal']
            reference=r['reference']
            # One content decision, after all reference-only selection is finished.
            content=information(self.assets.scores(fields[selected],geo.ORIGIN,self.assets.content_bank))
            pose={'site':identity['site'],'channel':identity['channel'],'angle':r['angle'],'translation':r['translation'],
                'coarse_observed_marker':identity['observed_point'],
                'predicted_observed_marker':geo.move(geo.SITES[identity['site']],r['angle'],r['translation']),
                'predicted_observed_origin':[geo.ORIGIN[i]+r['translation'][i] for i in range(2)]}
        if torch.cuda.is_available():torch.cuda.synchronize()
        return {'status':status,'pose':pose,'reference':reference,'content':content,'content_accept':bool(content and content['pass']),
            'proposals':proposals,'raw_candidate_count':count,'refinements':results,
            'cost':{'vae_encodes':self.encodes,'seconds':time.perf_counter()-started,'content_evaluations':int(content is not None)},
            'scope':'whole-field position scan and reference-only rigid pose search; uncalibrated ranks'}
