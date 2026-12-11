"""Frozen marker statistics and NMS; only encoding padding/phase pool varies.

The scan has no source, truth position, or attack angle argument. Audits run later.
"""
import math,copy
import numpy as np
import torch
from torch.nn import functional as F
import reader21 as old
import method21 as c
import geometry as geo
from common import core
from readers import suppress

VARIANTS=('writer_common','padded_single_common','padded_single_deployment',
          'padded16_common','padded16_deployment','archived_single_common','archived_single_deployment')

def select(scan, phase=None, common=False):
    w,h=scan['observed_size']
    # Full 12x12 latent window centers available in both phase-zero inputs.
    candidates=[p for p in scan['all_candidates']
                if (phase is None or p['sampling_phase']==list(phase))
                and (not common or (48<=p['observed_point'][0]<=w-48
                                    and 48<=p['observed_point'][1]<=h-48))]
    candidates.sort(key=lambda x:-x['marker_margin'])
    candidates.sort(key=lambda x:-x['winner_score'])
    phases=[list(phase)] if phase is not None else scan.get('sampled_phases',old.PHASES)
    pad=scan.get('encoding_padding',32)
    sampled=0
    for dx,dy in phases:
        xx=[(x+6)*8+dx-pad for x in range((w+2*pad)//8-c.SIDE+1)]
        yy=[(y+6)*8+dy-pad for y in range((h+2*pad)//8-c.SIDE+1)]
        nx=sum(48<=x<=w-48 if common else 0<=x<w for x in xx)
        ny=sum(48<=y<=h-48 if common else 0<=y<h for y in yy)
        sampled+=nx*ny
    return dict(all_candidates=candidates,proposals=suppress(candidates,2),
                observed_size=[w,h],raw_candidate_count=len(candidates),
                encoding_padding=pad,sampled_phases=phases,sampled_window_count=sampled)

@torch.no_grad()
def scan_single(rt,rgb,banks,pad):
    if pad not in (0,32):raise ValueError('Only declared padding arms')
    h,w=rgb.shape[-2:]
    view=rgb if pad==0 else geo.rotate_canvas(F.pad(rgb,(32,32,32,32),value=128/255),0)
    field=old.encode(rt,view);fh,fw=field.shape[-2:];cols=fw-c.SIDE+1
    windows=F.unfold(field,kernel_size=c.SIDE).transpose(1,2).reshape(-1,16,c.SIDE,c.SIDE)
    bank=next(iter(banks.values())).marker_bank
    features=[bank.feature(windows[k:k+64]) for k in range(0,len(windows),64)]
    scans={};lattices={}
    for key,assets in banks.items():
        scores=torch.cat([v@assets.marker_bank.template.T for v in features])
        if not torch.isfinite(scores).all():raise ValueError('Nonfinite score')
        values,indices=scores.topk(2,dim=1);margins=values[:,0]-values[:,1]
        offsets=((indices[:,0]<len(assets.identities))&(margins>0)).nonzero().flatten()
        records=torch.stack((offsets,indices[offsets,0],margins[offsets],values[offsets,0],values[offsets,1]),1).cpu().tolist()
        candidates=[]
        for offset,index,margin,first,second in records:
            offset,index=int(offset),int(index)
            point=[(offset%cols+6)*8-pad,(offset//cols+6)*8-pad]
            if not(0<=point[0]<w and 0<=point[1]<h):continue
            identity=assets.identities[index]
            candidates.append(dict(site=identity['site'],channel=identity['channel'],marker_index=index,
                observed_point=point,coarse_angle=identity['channel'],scan_view_angle=0,
                marker_margin=margin,sampling_phase=[0,0],winner_score=first,runner_score=second))
        scans[key]=select(dict(all_candidates=candidates,observed_size=[w,h],encoding_padding=pad,sampled_phases=[[0,0]]))
        lattices[key]=dict(scores=scores.cpu().numpy(),cols=cols,rows=fh-c.SIDE+1,pad=pad)
    return scans,lattices

def local_diagnostics(lattice,angle,source):
    out={}
    for idx in c.LAYOUT['assignments'][source]:
        target=c.point(c.IDENTITIES[idx]['site'],angle)
        x=round((target[0]+lattice['pad'])/8-6);y=round((target[1]+lattice['pad'])/8-6)
        near=[]
        if 0<=x<lattice['cols'] and 0<=y<lattice['rows']:
            values=lattice['scores'][y*lattice['cols']+x];other=np.delete(values,idx)
            near=[dict(phase=[0,0],target_score=float(values[idx]),target_margin=float(values[idx]-other.max()),
                       identity_rank=1+int((other>=values[idx]).sum()))]
        out[idx]=near
    return out

def archived_local(audit,phase=None):
    return {c.IDENTITIES.index({k:row[k] for k in ('site','channel')}):
            [x for x in row['nearest_phase_diagnostics'] if phase is None or x['phase']==list(phase)]
            for row in audit['channels']}

def summarize(scan,angle,has_markers,source,local,common=False,historical_audit=None):
    out=copy.deepcopy(historical_audit) if historical_audit is not None else old.audit(scan,[],angle,has_markers,source)
    for row in out['channels']:
        idx=c.IDENTITIES.index({k:row[k] for k in ('site','channel')})
        near=local.get(idx,[])
        if common:
            # Truth-nearest rows outside the public common box are unavailable,
            # never moved inward to manufacture a favorable local diagnostic.
            target=c.point(row['site'],angle);w,h=scan['observed_size'];filtered=[]
            for p in near:
                dx,dy=p['phase'];point=[round((target[0]-dx)/8)*8+dx,round((target[1]-dy)/8)*8+dy]
                if 48<=point[0]<=w-48 and 48<=point[1]<=h-48:filtered.append(p)
            near=filtered
        row.pop('nearest_phase_diagnostics',None);row.pop('best_nearest_phase_diagnostic',None)
        row.update(local_phases=len(near),local_identity_first=sum(x['identity_rank']==1 for x in near),
                   local_score_min=min((x['target_score'] for x in near),default=None),
                   local_score_max=max((x['target_score'] for x in near),default=None),
                   local_margin_min=min((x['target_margin'] for x in near),default=None),
                   local_margin_max=max((x['target_margin'] for x in near),default=None))
    compatible=[x for x in out['channels'] if x['label_compatible']]
    for kind in ('score','margin'):
        true=max((x['true_'+kind] for x in compatible if x['true_'+kind] is not None),default=None)
        false=out['highest_false_location_'+kind];off=out['highest_real_off_direction_'+kind]
        out['compatible_true_'+kind]=true
        out['compatible_false_'+kind+'_gap']=true-false if true is not None and false is not None else None
        out['compatible_off_direction_'+kind+'_gap']=true-off if true is not None and off is not None else None
    out['candidate_count']=len(scan['all_candidates']);out['top2']=scan['proposals']
    out['sampled_window_count']=scan.get('sampled_window_count')
    return out

def replay(fresh,archive,new_local,old_local):
    def index(scan):return {tuple(p['observed_point']):p for p in scan['all_candidates']}
    f,a=index(fresh),index(archive);overlap=f.keys()&a.keys()
    errors=[abs(f[p][v]-a[p][v]) for p in overlap for v in ('winner_score','runner_score','marker_margin')]
    near_errors=[abs(n[0][v]-old_local[idx][0][v]) for idx,n in new_local.items()
                 if n and old_local.get(idx) for v in ('target_score','target_margin')]
    return dict(shared_positions=len(overlap),fresh_only=len(f.keys()-a.keys()),archive_only=len(a.keys()-f.keys()),
                changed_winner=sum(f[p]['marker_index']!=a[p]['marker_index'] for p in overlap),
                max_score_error=max(errors,default=None),max_nearest_error=max(near_errors,default=None),
                top2_decisions_equal=[(p['marker_index'],p['observed_point']) for p in fresh['proposals']]==
                                     [(p['marker_index'],p['observed_point']) for p in archive['proposals']],
                scope='fresh same-hardware padding pair; archived phase pooling is conditional on replay stability')
