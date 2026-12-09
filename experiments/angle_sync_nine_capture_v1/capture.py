"""Original received-view discovery only; truth is a separate post-scan audit."""
import math,time
import numpy as np
import torch
from torch.nn import functional as F
from common import core
import geometry as geo
import nine_method as nine
from readers import suppress,synchronize
from phase_reader import PHASES

ANGLES=(44.,44.5,45.,45.25,45.5,45.75,46.,46.25,46.5,46.75,47.,47.5,48.)
CONFIG=dict(stage='saved_RGB_nine_region_original_view_fractional_capture_v1',
    sources=['test03','test04'],arms=['nine','no_content','unmarked'],keys=['main','wrong'],angles=list(ANGLES),
    scan_angles=[0],phases=[list(x) for x in PHASES],topk=2,capture_radius_px=16.,
    source_run='ed8e5de512aea702b3ab',canvas=768,padding=128,crop=None,
    sampling='same zero-angle resample, 32px scanner padding,16 spatial phases,24latent scan window, frozen four legal identities plus32 EVAL negatives',
    scope='front-end only; no reference refinement, content acceptance, geometric closure, calibration or new writing',
    boundary_rule='frozen support_reader.visibility: all corners of nonzero latent mask cells inside received bounds; not invoked in front-end-only screening',
    content_threshold=nine.THRESHOLD,content_rule='unchanged >=2 supports and no credible conflict; not executed',
    costs='main/wrong banks share16 VAE encodes per physical condition; no unused reference-bank scan',
    interval_scope='connected runs on predeclared irregular sampled grid only; not continuous guarantees or deployment spacing',automatic_expansion=False)


def observed(rgb,angle):
    return nine.observed(rgb,dict(angle=angle,crop=[0,0,768,768]))


def support_geometry():
    rows=[]
    for angle in ANGLES:
        full=[geo.move((x,y),angle,(128,128)) for x in (0,512) for y in (0,512)]
        markers={str(site):[geo.move((p[0]+dx,p[1]+dy),angle,(128,128)) for dx in (-96,96) for dy in (-96,96)] for site,p in enumerate(geo.SITES)}
        points=full+[p for v in markers.values() for p in v]
        clearance=min(min(x,y,768-x,768-y) for x,y in points)
        if clearance<0:raise ValueError('Fixed attack clips frame/marker support')
        rows.append(dict(angle=angle,entire_frame_and_markers_preserved=True,min_clearance_px=clearance))
    return rows


@torch.no_grad()
def scan(rt,rgb,assets_by_key):
    """Only RGB/key/public banks. Marker math/order copied from frozen scan_shared.

    Unused reference matching is omitted. Full score lattices stay in memory only
    for post-detection truth-nearest diagnostics; no truth enters this function.
    """
    synchronize();tick=time.perf_counter();h,w=rgb.shape[-2:]
    if h%8 or w%8:raise ValueError('This fixed no-crop experiment requires8-divisible dimensions')
    padded=F.pad(rgb,(32,32,32,32),value=128/255);points=geo.grid(*padded.shape[-2:],padded.device)
    view=geo.rotate_canvas(padded,0)
    outputs={key:dict(all_candidates=[],phase_counts=[]) for key in assets_by_key}
    lattices={key:[] for key in assets_by_key}
    for dx,dy in PHASES:
        shifted=view if dx==dy==0 else geo.sample(view,points+view.new_tensor((dx,dy)))
        field=rt.encode(core.quantize_ste(shifted));fh,fw=field.shape[-2:];cols=fw-23
        windows=F.unfold(field,kernel_size=24).transpose(1,2).reshape(-1,16,24,24)
        for key,assets in assets_by_key.items():
            scores=torch.cat([assets.marker_bank(windows[k:k+64]) for k in range(0,len(windows),64)])
            if not torch.isfinite(scores).all():raise ValueError('Nonfinite marker scan')
            values,indices=scores.topk(2,dim=1);margins=values[:,0]-values[:,1]
            offsets=((indices[:,0]<len(assets.identities))&(margins>0)).nonzero().flatten()
            records=torch.stack((offsets,indices[offsets,0],margins[offsets],values[offsets,0],values[offsets,1]),1).cpu().tolist();count=0
            for offset,index,margin,first,second in records:
                offset,index=int(offset),int(index);point=[(offset%cols+12)*8+dx-32,(offset//cols+12)*8+dy-32]
                if not(0<=point[0]<w and 0<=point[1]<h):continue
                identity=assets.identities[index];theta=identity['channel']
                if not assets.angle_bounds[0]<=theta<=assets.angle_bounds[1]:continue
                outputs[key]['all_candidates'].append(dict(site=identity['site'],channel=theta,marker_index=index,observed_point=point,
                    coarse_angle=theta,scan_view_angle=0,marker_margin=margin,sampling_phase=[dx,dy],winner_score=first,runner_score=second));count+=1
            outputs[key]['phase_counts'].append(dict(phase=[dx,dy],valid_candidates=count))
            lattices[key].append(dict(phase=[dx,dy],rows=fh-23,cols=cols,scores=scores.cpu().numpy()))
            del scores
        del field,windows
    for key,result in outputs.items():
        result['all_candidates'].sort(key=lambda x:-x['marker_margin'])
        result['proposals']=suppress(result['all_candidates'],2)
        result['raw_candidate_count']=len(result['all_candidates']);result['observed_size']=[w,h]
    synchronize()
    return outputs,lattices,dict(vae_encodes=len(PHASES),seconds=time.perf_counter()-tick,reader_rotation_angles=[0])


def audit(result,lattices,assignment,angle,assets,has_matching_markers):
    """Called after top2 is finalized. All truth-nearest phases are diagnostic."""
    nominal=assignment['markers'];targets={x['channel']:geo.move(geo.SITES[x['site']],angle,(128,128)) for x in nominal}
    indices={x['channel']:assets.identity_index(x['site'],x['channel']) for x in nominal}
    def match(v,x):return v['marker_index']==indices[x['channel']] and math.dist(v['observed_point'],targets[x['channel']])<=16
    candidates=result['all_candidates'];nms=suppress(candidates);pp=result['proposals']
    outside=[v for v in candidates if all(math.dist(v['observed_point'],targets[x['channel']])>16 for x in nominal)]
    false_pose=[v for v in candidates if not any(match(v,x) for x in nominal)]
    fake=outside[0] if outside else None;fake_score=max((v['winner_score'] for v in outside),default=None)
    rows=[]
    for marker in nominal:
        idx=indices[marker['channel']];target=targets[marker['channel']]
        good=[v for v in candidates if match(v,marker)];true=good[0] if good else None;near=[]
        for lattice in lattices:
            dx,dy=lattice['phase'];x=round((target[0]-dx+32)/8-12);y=round((target[1]-dy+32)/8-12)
            if not(0<=x<lattice['cols'] and 0<=y<lattice['rows']):continue
            scores=lattice['scores'][y*lattice['cols']+x];others=np.delete(scores,idx)
            near.append(dict(phase=[dx,dy],observed_point=[(x+12)*8+dx-32,(y+12)*8+dy-32],
                target_score=float(scores[idx]),target_margin=float(scores[idx]-others.max()),identity_rank=1+int((others>=scores[idx]).sum())))
        best=max(near,key=lambda x:x['target_margin']) if near else None
        hit=any(match(v,marker) for v in pp)
        rows.append(dict(channel=marker['channel'],site=marker['site'],signal_present=has_matching_markers,
            nominal_top1=bool(pp and match(pp[0],marker)),nominal_top2=hit,captured=bool(has_matching_markers and hit),
            top2_identity_only=any(v['marker_index']==idx for v in pp),
            first_correct_raw_rank=next((i+1 for i,v in enumerate(candidates) if match(v,marker)),None),
            first_correct_nms_rank=next((i+1 for i,v in enumerate(nms) if match(v,marker)),None),
            true_score=true['winner_score'] if true else None,true_margin=true['marker_margin'] if true else None,
            highest_false_location_score=fake_score,highest_false_location_margin=fake['marker_margin'] if fake else None,
            score_gap=true['winner_score']-fake_score if true and fake_score is not None else None,
            margin_gap=true['marker_margin']-fake['marker_margin'] if true and fake else None,
            localization_error_px=math.dist(true['observed_point'],target) if true else None,
            coarse_angle_error_deg=marker['channel']-angle,nearest_phase_diagnostics=near,
            best_nearest_phase_diagnostic=best,nominal_target=target,
            failure_stage='captured' if hit else 'candidate_not_top2' if true else 'no_eligible_correct_candidate',
            diagnostic_scope='true score only if legal candidate exists; missing remains null; best truth-nearest phase never selects detector output'))
    return dict(channels=rows,any_captured=any(x['captured'] for x in rows),both_captured=all(x['captured'] for x in rows),
        nominal_any_top2=any(x['nominal_top2'] for x in rows),
        maximum_legal_margin=candidates[0]['marker_margin'] if candidates else None,
        maximum_legal_score=max((x['winner_score'] for x in candidates),default=None),
        highest_false_identity_or_location_margin=false_pose[0]['marker_margin'] if false_pose else None,
        matching_proposals=sum(any(match(v,x) for x in nominal) for v in pp),
        signal_present=has_matching_markers,
        null_scope='unmarked/wrong-key nominal matches and candidate maxima are diagnostics, not watermark acceptance/FPR')


def sampled_runs(success):
    """Never bridge an untested/failed grid point or imply integer-step continuity."""
    runs=[];active=[]
    for angle in ANGLES:
        if success.get(angle,False):active.append(angle)
        elif active:runs.append(active);active=[]
    if active:runs.append(active)
    return [dict(points=v,start=v[0],end=v[-1],left_censored=v[0]==ANGLES[0],right_censored=v[-1]==ANGLES[-1],
        maximum_grid_gap=max((b-a for a,b in zip(v,v[1:])),default=0),continuous_guarantee=False) for v in runs]
