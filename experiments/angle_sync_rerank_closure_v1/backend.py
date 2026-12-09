"""Frozen reference search, with scalar view caching; no front-end or writer."""
import copy,time
import torch
import nine_reader as r
import nine_method as c
import support_reader as s
from assets import information

CONFIG=dict(stage='saved_nine_RGB_score_ranking_closure_v1',orders=['margin','score'],
    source_capture_run='adb2289e639c3f4b631a',top2=2,phases=16,front_end_rotation_search=False,
    ranking='same legal pool; stable descending winner_score; ties retain archived margin order',
    reference=r.CONFIG,visibility=s.CONFIG,content_threshold=c.THRESHOLD,
    acceptance='frozen nine_reader.decide; >=2 supporting copies and no credible conflict; single-copy reported separately',
    cache='exact pose scalar scores shared across keys/orders; reference only during search; content only after pose selection',
    numerical_gate='content closure: all312 paths; matching-marker capture52/52; nine/main multi-copy26/26; null0/130; no old content/strict success loss; newly captured test03 angles45.5/45.75 accepted. Strict full-chain26/26 reported as a separate gate, never relabeled content success.',
    strict_geometry='unchanged identity + angle<=0.5deg + origin and marker errors<=4px; original visible-set criterion retained; support-readable agreement also reported',
    calibration='unchanged development threshold; reranked complete rule NOT independently calibrated',
    automatic_expansion=False)

def reorder(scan,order):
    # No source, actual angle, actual marker identity or truth enters ranking.
    candidates=scan['all_candidates']
    if order=='score':candidates=sorted(candidates,key=lambda x:-x['winner_score'])
    elif order!='margin':raise ValueError(order)
    return r.previous.suppress(candidates,2)

class ViewCache:
    """Persistent scores, never an embed latent; exact received-image/config identity."""
    def __init__(self,rt,assets,rgb,path,identity,read,write):
        self.rt,self.assets,self.rgb,self.path,self.write=rt,assets,rgb,path,write
        self.identity=identity;self.new_encodes=0;self.hits=0;self.dirty=0;self.seconds=0.
        self.data=read(path) if path.exists() else dict(identity=identity,reference={},content={})
        if self.data['identity']!=identity:raise ValueError('View-cache identity mismatch')
    def flush(self):
        if self.dirty:self.write(self.path,self.data);self.dirty=0
    def field(self,pose):
        tick=time.perf_counter()
        field=r.old.encode(self.rt,r.geo.rectify(self.rgb,pose['angle'],pose['translation']))
        c.synchronize();self.new_encodes+=1;self.seconds+=time.perf_counter()-tick
        return field
    def reference(self,pose,key):
        token=s.pose_token(pose)
        if token not in self.data['reference']:
            field=self.field(pose)
            scores={}
            for k,a in self.assets.items():
                values=a.scores(field,r.geo.ORIGIN,a.reference_bank)
                if not torch.isfinite(values).all():raise ValueError('Nonfinite reference')
                scores[k]=information(values)
            self.data['reference'][token]=dict(pose=pose,scores=scores)
            self.dirty+=1
            if self.dirty>=64:self.flush()
        else:self.hits+=1
        return self.data['reference'][token]['scores'][key]
    def content(self,pose,key,slots):
        token=s.digest(dict(pose=pose,slots=slots))
        if token not in self.data['content']:
            field=self.field(pose)
            self.data['content'][token]=dict(pose=pose,slots=slots,
                scores={k:s.score_field(field,a,slots) for k,a in self.assets.items()})
            self.dirty+=1;self.flush()
        else:self.hits+=1
        return self.data['content'][token]['scores'][key]

def refine(cache,key,proposals,fit=None):
    """Arithmetic/order copied from frozen r.refine; only field-to-score transport differs."""
    pp=proposals;points=[r.geo.SITES[p['site']] for p in pp];obs=[p['observed_point'] for p in pp]
    center=fit['fit_pose']['angle'] if fit else pp[0]['coarse_angle']
    curve=[];best=None;seen={};calls=0
    def evaluate(angle,t,stage,offset):
        nonlocal best,calls
        errors=r.joint.residuals(points,obs,angle,t);ce=[angle-p['channel'] for p in pp]
        row=dict(pose=r.old.pose_record(angle,t),stage=stage,offset=offset,anchor_residuals_px=errors,channel_errors_deg=ce)
        if max(map(abs,ce))>r.CONFIG['channel_radius_deg']+1e-9 or not r.old.visible(cache.rgb,t):
            curve.append(dict(**row,status='label_or_reference_bounds'));return
        token=tuple(round(v,10) for v in [angle,*t])
        if token in seen:
            curve.append(dict(**row,status='duplicate_reference_view',reference=seen[token]));return
        ref=cache.reference(row['pose'],key);calls+=1;seen[token]=ref
        row.update(status='evaluated',reference=ref);curve.append(row)
        if best is None or ref['margin']>best['reference']['margin']:best=row
    for da in r.CONFIG['coarse_angles']:
        angle=center+da;base=r.joint.translation(points,obs,angle)
        for dy in r.CONFIG['coarse_xy']:
            for dx in r.CONFIG['coarse_xy']:evaluate(angle,r.geo.shift_translation(base,angle,dx,dy),'coarse',[da,dx,dy])
    coarse=best
    if coarse:
        cp=coarse['pose']
        for da in r.CONFIG['fine_angles']:
            for dy in r.CONFIG['fine_xy']:
                for dx in r.CONFIG['fine_xy']:evaluate(cp['angle']+da,[cp['translation'][0]+dx,cp['translation'][1]+dy],'fine',[da,dx,dy])
    out=dict(status='pose_available' if best else 'no_visible_reference_pose',proposal=pp[0],pose=None,reference=None,
        reference_curve=curve,reference_encode_calls=calls,coarse_selected=coarse,
        selection='reference margin only; content absent during finite search')
    out.update(best or {});out['status']='pose_available' if best else 'no_visible_reference_pose'
    if len(pp)==2:out['joint_proposals']=pp
    return out

@torch.no_grad()
def detect(cache,key,proposals):
    # Only received RGB, key, public assets and frozen blind proposals.
    if len(proposals)>2:raise ValueError('top2 exceeded')
    fit=r.pair_fit(proposals)
    records=[refine(cache,key,proposals,fit)] if fit['eligible'] else [refine(cache,key,[p]) for p in proposals]
    classes=r.old.pose_classes(records);height,width=cache.rgb.shape[-2:]
    r.visibility_before_content(records,width,height)
    # Freeze support eligibility for ALL candidates before obtaining any content scores.
    for rec in records:
        rec['support_visibility']=s.visibility(rec.get('pose'),width,height)
        rec['predicted_readable_copies']=[v['slot'] for v in rec['support_visibility'] if v['readable']]
        rec['visibility_rule']=s.CONFIG['rule'];rec['copies']={}
    for rec in records:
        if rec.get('pose') and rec['predicted_readable_copies']:
            rec['copies']=copy.deepcopy(cache.content(rec['pose'],key,rec['predicted_readable_copies']))
    return dict(candidates=records,classes=classes,pair=fit,proposals=proposals,
        decisions={mode:r.decide(records,classes,mode) for mode in c.CONFIG['modes']})

def audit(route,scan,assignment,attack,width,height,has_markers):
    out=r.audit(dict(blind=route),scan,assignment,attack,width,height,has_markers)
    angle,t=c.pose_truth(attack);truth=s.visibility(dict(angle=angle,translation=t),width,height)
    target=[x['slot'] for x in truth if x['readable']]
    for info,rec in zip(out['candidates'],route['candidates']):
        info['support_readable_set_correct']=rec['predicted_readable_copies']==target
        info['true_support_readable']=target
    out['true_support_visibility']=truth
    return out
