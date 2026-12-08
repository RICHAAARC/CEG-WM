"""Finite blind geometry; content cannot select angle, position or readable slots."""
import math
import numpy as np
import torch
import geometry as geo
import closure_reader as old
import joint_reader as joint
import copy_reader as previous
import nine_method as c
from assets import information

CONFIG={'coarse_angles':[i*.5 for i in range(-4,5)],'coarse_xy':[-2.,0.,2.],
 'fine_angles':[i*.25 for i in range(-3,4)],'fine_xy':[-1.,-.5,0.,.5,1.],
 'pair_length_tolerance_px':32.,'channel_radius_deg':2.,
 'pair_rule':'distinct sites/directions; fixed-scale fit; length mismatch<=2*16px capture radius, not a calibrated uncertainty bound; label angle consistency',
 'refine_rule':'81 coarse plus175 fine max per candidate; no4px observed-anchor rejection; angle labels still constrain range; reference margin only; stable tie break',
 'fine_translation':'received-image x/y around coarse-selected origin translation, independent of angle',
 'final_truth_diagnostic':'identity correct; angle<=.5deg, origin/marker<=4px; not a blind gate'}

scan_shared=previous.scan_shared


def pair_fit(proposals):
    fit=joint.pair_fit(proposals)
    if 'fit_pose' in fit:
        fit['eligible']=bool(abs(fit['length_mismatch_px'])<=CONFIG['pair_length_tolerance_px'] and max(map(abs,fit['channel_errors_deg']))<=CONFIG['channel_radius_deg'])
        fit['reason']='eligible_bounded_measurement_fit' if fit['eligible'] else 'inconsistent_pair'
    fit['measurement_rule']=CONFIG['pair_rule']
    return fit


@torch.no_grad()
def refine(rt,assets,rgb,proposals,fit=None):
    pp=proposals;points=[geo.SITES[p['site']] for p in pp];obs=[p['observed_point'] for p in pp]
    center=fit['fit_pose']['angle'] if fit else pp[0]['coarse_angle']
    curve=[];best=None;best_field=None;cache={};calls=0
    def evaluate(angle,t,stage,offset):
        nonlocal best,best_field,calls
        errors=joint.residuals(points,obs,angle,t);ce=[angle-p['channel'] for p in pp]
        row=dict(pose=old.pose_record(angle,t),stage=stage,offset=offset,anchor_residuals_px=errors,channel_errors_deg=ce)
        if max(map(abs,ce))>CONFIG['channel_radius_deg']+1e-9 or not old.visible(rgb,t):
            curve.append(dict(**row,status='label_or_reference_bounds'));return
        # Cache only repeated exact geometric views. This never reads content.
        token=tuple(round(v,10) for v in [angle,*t])
        if token in cache:
            curve.append(dict(**row,status='duplicate_reference_view',reference=cache[token]));return
        field=old.encode(rt,geo.rectify(rgb,angle,t));calls+=1
        scores=assets.scores(field,geo.ORIGIN,assets.reference_bank)
        if not torch.isfinite(scores).all():raise ValueError('Nonfinite reference scores')
        ref=information(scores);cache[token]=ref
        row.update(status='evaluated',reference=ref);curve.append(row)
        if best is None or ref['margin']>best['reference']['margin']:best,best_field=row,field
    for da in CONFIG['coarse_angles']:
        angle=center+da;base=joint.translation(points,obs,angle)
        for dy in CONFIG['coarse_xy']:
            for dx in CONFIG['coarse_xy']:
                evaluate(angle,geo.shift_translation(base,angle,dx,dy),'coarse',[da,dx,dy])
    coarse=best
    if coarse:
        cp=coarse['pose']
        for da in CONFIG['fine_angles']:
            for dy in CONFIG['fine_xy']:
                for dx in CONFIG['fine_xy']:
                    evaluate(cp['angle']+da,[cp['translation'][0]+dx,cp['translation'][1]+dy],'fine',[da,dx,dy])
    out=dict(status='pose_available' if best else 'no_visible_reference_pose',proposal=pp[0],pose=None,reference=None,
             reference_curve=curve,reference_encode_calls=calls,coarse_selected=coarse,
             selection='reference margin only; content absent during finite search')
    out.update(best or {})
    out['status']='pose_available' if best else 'no_visible_reference_pose'
    if len(pp)==2:out['joint_proposals']=pp
    return out,best_field


@torch.no_grad()
def geometry_candidates(rt,assets,rgb,scan):
    pp=scan['proposals']
    if len(pp)>2:raise ValueError('top2 exceeded')
    fit=pair_fit(pp)
    if fit['eligible']:
        rec,field=refine(rt,assets,rgb,pp,fit);records=[rec];fields=[field]
    else:
        pairs=[refine(rt,assets,rgb,[p]) for p in pp];records=[x[0] for x in pairs];fields=[x[1] for x in pairs]
    return records,fields,old.pose_classes(records),fit


@torch.no_grad()
def direct_geometry(rt,assets,rgb,seed):
    # Existing blind reference-only spatial search, no rotation and no true origin.
    return previous.direct_geometry(rt,assets,rgb,seed)


def visibility_before_content(records,width,height):
    for rec in records:
        rec['region_visibility']=c.visibility(rec['pose'],width,height) if rec.get('pose') else []
        rec['predicted_visible_copies']=[x['slot'] for x in rec['region_visibility'] if x['fully_visible']]
        rec['predicted_readable_copies']=[x['slot'] for x in rec['region_visibility'] if x['readable']]
        rec['visibility_rule']=c.CONFIG['visibility']


def content_information(scores,labels):
    if not torch.isfinite(scores).all():raise ValueError('Nonfinite content scores')
    info=information(scores);values=info['scores'];winner=max(range(len(values)),key=values.__getitem__)
    winner_margin=values[winner]-max(v for i,v in enumerate(values) if i!=winner)
    return {**info,'winner_index':winner,'winner_identity':labels[winner],'winner_margin':winner_margin,
            'accepted':info['rank']==1 and info['margin']>c.THRESHOLD,
            'credible_conflict':winner!=0 and winner_margin>c.THRESHOLD}


@torch.no_grad()
def score_copies(rt,assets,records,fields):
    for rec,field in zip(records,fields):
        rec['copies']={}
        if field is None:continue
        for slot in rec['predicted_readable_copies']:
            rec['copies'][str(slot)]=content_information(assets.scores(field,c.COPY_POINTS[slot-1],assets.copy_banks[slot-1]),assets.copy_labels)


def decide(records,classes,mode):
    if mode not in c.CONFIG['modes']:raise ValueError(mode)
    allowed=[c.SINGLE_SLOT] if mode=='single' else list(range(1,10));paths=[];passes=[]
    for i,rec in enumerate(records):
        active=[s for s in rec['predicted_readable_copies'] if s in allowed]
        support=[s for s in active if rec['copies'][str(s)]['accepted']]
        conflicts=[s for s in active if rec['copies'][str(s)]['credible_conflict']]
        kind='none';ok=False
        if not conflicts:
            if mode=='single' and support:ok=True;kind='single_baseline'
            elif mode=='nine' and len(support)>=2:ok=True;kind='multi_copy'
            elif mode=='nine' and len(active)==len(support)==1:ok=True;kind='single_copy'
        paths.append(dict(candidate_index=i,visible_in_mode=active,support_slots=support,conflict_slots=conflicts,
                          support_count=len(support),conflict_count=len(conflicts),readable_count=len(active),
                          accepted=ok,acceptance_type=kind,
                          reason='credible_identity_conflict' if conflicts else 'accepted' if ok else 'insufficient_support'))
    for group in classes:
        idx=group['representative']
        if paths[idx]['accepted']:passes.append(idx)
    selected=passes[0] if len(passes)==1 else None
    return dict(mode=mode,status='accepted' if selected is not None else 'ambiguous' if passes else 'rejected',accepted=selected is not None,
                selected_index=selected,passing_representatives=passes,candidate_decisions=paths,
                acceptance_type=paths[selected]['acceptance_type'] if selected is not None else 'none')


@torch.no_grad()
def detect(rt,assets,rgb,scan):
    records,fields,classes,fit=geometry_candidates(rt,assets,rgb,scan)
    direct,df=direct_geometry(rt,assets,rgb,scan['reference_seed'])
    h,w=rgb.shape[-2:];visibility_before_content(records+[direct],w,h)
    score_copies(rt,assets,records+[direct],fields+[df])
    dc=[dict(members=[0],representative=0)] if df is not None else []
    return dict(blind=dict(candidates=records,classes=classes,pair=fit,proposals=scan['proposals'],
                           decisions={mode:decide(records,classes,mode) for mode in c.CONFIG['modes']}),
                direct=dict(candidates=[direct],classes=dc,decisions={mode:decide([direct],dc,mode) for mode in c.CONFIG['modes']}))


@torch.no_grad()
def truth_read(rt,assets_by_key,rgb,case):
    angle,t=c.pose_truth(case);field=old.encode(rt,geo.rectify(rgb,angle,t));out={};h,w=rgb.shape[-2:]
    for key,assets in assets_by_key.items():
        rec=dict(pose=old.pose_record(angle,t),reference=information(assets.scores(field,geo.ORIGIN,assets.reference_bank)))
        visibility_before_content([rec],w,h);score_copies(rt,assets,[rec],[field]);classes=[dict(members=[0],representative=0)]
        out[key]=dict(candidates=[rec],classes=classes,decisions={mode:decide([rec],classes,mode) for mode in c.CONFIG['modes']})
    return out


def audit(result,scan,assignment,case,width,height,has_markers):
    angle,t=c.pose_truth(case);tv=c.visibility(dict(angle=angle,translation=t),width,height)
    full=[x['slot'] for x in tv if x['fully_visible']];readable=[x['slot'] for x in tv if x['readable']];rows=[]
    for rec in result['blind']['candidates']:
        if rec.get('pose') is None:rows.append(dict(strict_geometry=False,visible_set_correct=False));continue
        pose=rec['pose'];pp=rec.get('joint_proposals',[rec['proposal']])
        identities=[any(p['site']==m['site'] and p['channel']==m['channel'] for m in assignment['markers']) for p in pp]
        errors=[math.dist(geo.move(geo.SITES[p['site']],pose['angle'],pose['translation']),geo.move(geo.SITES[p['site']],angle,t)) for p in pp]
        origin=math.dist(pose['predicted_observed_origin'],geo.move(geo.ORIGIN,angle,t));ae=pose['angle']-angle
        rows.append(dict(identity_correct=all(identities),angle_error=ae,origin_error_px=origin,marker_error_px=max(errors),
            strict_geometry=has_markers and all(identities) and abs(ae)<=.5 and origin<=4 and max(errors)<=4,
            predicted_visible=rec['predicted_visible_copies'],true_visible=full,visible_set_correct=rec['predicted_visible_copies']==full,
            predicted_readable=rec['predicted_readable_copies'],true_readable=readable,readable_set_correct=rec['predicted_readable_copies']==readable))
    capture=[]
    for marker in assignment['markers']:
        target=geo.move(geo.SITES[marker['site']],angle,t)
        def matches(p):return p['site']==marker['site'] and p['channel']==marker['channel'] and math.dist(p['observed_point'],target)<=16
        capture.append(dict(site=marker['site'],channel=marker['channel'],top2=has_markers and any(matches(p) for p in scan['proposals']),
                            first_correct_raw_rank=next((i+1 for i,p in enumerate(scan['all_candidates']) if matches(p)),None)))
    modes={}
    for mode,decision in result['blind']['decisions'].items():
        idx=decision['selected_index'];sel=rows[idx] if idx is not None else None
        modes[mode]=dict(selected=sel,strict_full_chain=bool(sel and decision['accepted'] and sel['strict_geometry'] and sel['visible_set_correct']))
    return dict(true_visible=full,true_readable=readable,true_region_visibility=tv,candidates=rows,modes=modes,capture=capture,top2=any(x['top2'] for x in capture))
