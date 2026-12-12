"""One extra rigid pair branch; no truth, writing, scan, or content pose selection."""
import copy, math
import torch
import backend as b
from assets import information

CONFIG = dict(stage='saved_RGB_top2_coordinate_pair_backend_v1',
    public_angle_bounds=[-20.,20.], top2=2, extra_branches_at_most=1,
    pair_length_tolerance_px=32., channel_gate=False,
    reference_grid=b.r.CONFIG,
    refinement='same finite81 coarse +175 fine grid; public angle bounds and reference visibility; C diagnostic only',
    merge='old candidates first, then one pair; frozen geometry classes, maximum reference margin representative; stable ties prefer old',
    acceptance='frozen nine_reader.decide; unique passing pose class; multiple passing classes ambiguous; single-copy separately reported',
    no_reference_rank_or_boundary_gate=True, content_threshold=b.c.THRESHOLD,
    source_generation=False, optimization_updates=0, automatic_expansion=False)

def pair_fit(proposals):
    # Frozen construction checks distinct sites/directions and nondegenerate observations.
    fit=copy.deepcopy(b.r.pair_fit(proposals))
    fit['old_eligible']=fit['eligible']
    if 'fit_pose' not in fit:return fit
    lo,hi=CONFIG['public_angle_bounds'];p=fit['fit_pose']
    finite=all(math.isfinite(float(v)) for v in [p['angle'],*p['translation'],fit['length_mismatch_px']])
    valid=finite and fit['public_separation_px']>1e-9 and fit['observed_separation_px']>1e-9
    length=abs(fit['length_mismatch_px'])<=CONFIG['pair_length_tolerance_px']
    angle=lo<=p['angle']<=hi
    fit.update(eligible=bool(valid and length and angle),
        reason='eligible_coordinates_only' if valid and length and angle else 'invalid_geometry' if not valid else 'length_inconsistent' if not length else 'outside_public_angle_bounds',
        direction_label_policy='recorded, never rejects this branch')
    return fit

def refine(cache,key,proposals,fit):
    points=[b.r.geo.SITES[p['site']] for p in proposals];obs=[p['observed_point'] for p in proposals]
    center=fit['fit_pose']['angle'];curve=[];seen={};best=None;calls=0
    lo,hi=CONFIG['public_angle_bounds']
    def evaluate(angle,t,stage,offset):
        nonlocal best,calls
        row=dict(pose=b.r.old.pose_record(angle,t),stage=stage,offset=offset,
            anchor_residuals_px=b.r.joint.residuals(points,obs,angle,t),
            channel_errors_deg=[angle-p['channel'] for p in proposals])
        if not lo<=angle<=hi:
            curve.append(dict(**row,status='outside_public_angle_bounds'));return
        if not b.r.old.visible(cache.rgb,t):
            curve.append(dict(**row,status='reference_bounds'));return
        token=tuple(round(v,10) for v in [angle,*t])
        if token in seen:
            curve.append(dict(**row,status='duplicate_reference_view',reference=seen[token]));return
        ref=cache.reference(row['pose'],key);calls+=1;seen[token]=ref
        row.update(status='evaluated',reference=ref);curve.append(row)
        if best is None or ref['margin']>best['reference']['margin']:best=row
    cfg=b.r.CONFIG
    for da in cfg['coarse_angles']:
        angle=center+da;t=b.r.joint.translation(points,obs,angle)
        for dy in cfg['coarse_xy']:
            for dx in cfg['coarse_xy']:evaluate(angle,b.r.geo.shift_translation(t,angle,dx,dy),'coarse',[da,dx,dy])
    coarse=best
    if coarse:
        cp=coarse['pose']
        for da in cfg['fine_angles']:
            for dy in cfg['fine_xy']:
                for dx in cfg['fine_xy']:evaluate(cp['angle']+da,[cp['translation'][0]+dx,cp['translation'][1]+dy],'fine',[da,dx,dy])
    result=dict(proposal=proposals[0],joint_proposals=copy.deepcopy(proposals),pose=None,reference=None,
        reference_curve=curve,reference_encode_calls=calls,coarse_selected=coarse,
        selection='reference margin only, no content/truth, no direction-label gate',branch='coordinate_pair')
    result.update(best or {});result['status']='pose_available' if best else 'no_visible_reference_pose'
    return result

class CachedViews(b.ViewCache):
    """Reuse archived scalar reference/copy scores only; never source embedding tensors."""
    def seed(self,archived):
        if self.data.get('seeded'):return
        for key,det in archived.items():
            for rec in det['blind']['candidates']:
                refs=list(rec.get('reference_curve',[]))
                if rec.get('pose') and rec.get('reference'):refs.append(rec)
                for row in refs:
                    if not row.get('reference') or not row.get('pose'):continue
                    pose=row['pose'];token=b.s.pose_token(pose)
                    entry=self.data['reference'].setdefault(token,dict(pose=pose,scores={}))
                    entry['scores'].setdefault(key,copy.deepcopy(row['reference']))
                if rec.get('pose') and rec.get('copies'):
                    slots=rec['predicted_readable_copies'];pose=rec['pose']
                    token=b.s.digest(dict(pose=pose,slots=slots))
                    entry=self.data['content'].setdefault(token,dict(pose=pose,slots=slots,scores={}))
                    entry['scores'].setdefault(key,copy.deepcopy(rec['copies']))
        self.data['seeded']=True;self.dirty+=1;self.flush()
    def reference(self,pose,key):
        token=b.s.pose_token(pose);entry=self.data['reference'].get(token)
        if entry is not None and key in entry['scores']:
            self.hits+=1;return entry['scores'][key]
        field=self.field(pose)
        entry=self.data['reference'].setdefault(token,dict(pose=pose,scores={}))
        for k,assets in self.assets.items():
            if k not in entry['scores']:
                values=assets.scores(field,b.r.geo.ORIGIN,assets.reference_bank)
                if not torch.isfinite(values).all():raise ValueError('Nonfinite reference')
                entry['scores'][k]=information(values)
        self.dirty+=1
        if self.dirty>=16:self.flush()
        return entry['scores'][key]
    def content(self,pose,key,slots):
        token=b.s.digest(dict(pose=pose,slots=slots));entry=self.data['content'].get(token)
        if entry is not None and key in entry['scores']:
            self.hits+=1;return entry['scores'][key]
        field=self.field(pose)
        entry=self.data['content'].setdefault(token,dict(pose=pose,slots=slots,scores={}))
        for k,assets in self.assets.items():
            if k not in entry['scores']:entry['scores'][k]=b.s.score_field(field,assets,slots)
        self.dirty+=1;self.flush();return entry['scores'][key]

@torch.no_grad()
def detect(cache,key,proposals,archived_blind):
    if proposals!=archived_blind['proposals']:raise ValueError('Fixed top2 changed')
    fit=pair_fit(proposals)
    # Baseline replay checks frozen acceptance, before new scores are available.
    old=copy.deepcopy(archived_blind)
    old_classes=b.r.old.pose_classes(old['candidates'])
    replay={mode:b.r.decide(old['candidates'],old_classes,mode) for mode in b.c.CONFIG['modes']}
    if replay!=old['decisions'] or old_classes!=old['classes']:raise ValueError('Baseline decision replay differs')
    records=copy.deepcopy(old['candidates'])
    for rec in records:rec['branch']='archived'
    extra=None
    if fit['eligible']:
        extra=refine(cache,key,proposals,fit)
        h,w=cache.rgb.shape[-2:];b.r.visibility_before_content([extra],w,h)
        extra['support_visibility']=b.s.visibility(extra.get('pose'),w,h)
        extra['predicted_readable_copies']=[v['slot'] for v in extra['support_visibility'] if v['readable']]
        extra['visibility_rule']=b.s.CONFIG['rule'];extra['copies']={}
        records.append(extra)
    # Remove content before computing classes: representative selection is geometry/reference only.
    geometry=[{k:v for k,v in rec.items() if k!='copies'} for rec in records]
    classes=b.r.old.pose_classes(geometry)
    if extra and extra.get('pose') and extra['predicted_readable_copies']:
        extra['copies']=copy.deepcopy(cache.content(extra['pose'],key,extra['predicted_readable_copies']))
    return dict(candidates=records,classes=classes,pair=fit,proposals=copy.deepcopy(proposals),
        baseline_replay_decisions_equal=True,added_branch_count=int(extra is not None),
        decisions={mode:b.r.decide(records,classes,mode) for mode in b.c.CONFIG['modes']})
