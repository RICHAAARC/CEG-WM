"""Saved-pose eligibility only. No acquisition, reference search or write path."""
import copy
import hashlib
import json
import math
from functools import lru_cache
import torch
import geometry as geo
import nine_method as c
import nine_reader as reader

CONFIG = dict(stage='saved_RGB_nine_region_carrier_support_visibility_v1',
    rule='all corners of every nonzero public latent carrier-mask cell inside received bounds; tolerance 1e-9px only',
    support_scope='nominal latent support projected to pixels; not a compact VAE RGB receptive field guarantee',
    frozen='top2, reference-selected poses, geometry classes/representatives, existing scores, keys, banks, threshold and aggregation',
    reuse='existing scores immutable; encode exact saved views only for newly eligible missing slots; no search',
    threshold=c.THRESHOLD, calibration='development scalar unchanged; new complete rule uncalibrated',
    automatic_expansion=False)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


@lru_cache(None)
def support_points(slot):
    point=c.COPY_POINTS[slot-1]
    cells=(c.content_mask(slot)[0,0]>0).nonzero().tolist()
    return tuple((point[0]+(x-8+dx)*8,point[1]+(y-8+dy)*8)
                 for y,x in cells for dx in (0,1) for dy in (0,1))


def visibility(pose,width,height):
    if pose is None:return []
    result=[]
    for slot in range(1,10):
        pts=[geo.move(p,pose['angle'],pose['translation']) for p in support_points(slot)]
        clearance=min(min(x,y,width-x,height-y) for x,y in pts)
        result.append(dict(slot=slot,clearance_px=clearance,readable=clearance>=-1e-9,
                           nonzero_cells=len(support_points(slot))//4))
    return result


def geometry_identity(route):
    # Deliberately excludes eligibility and content decisions; includes ALL frozen geometry.
    return digest(dict(classes=route['classes'],proposals=route.get('proposals'),pair=route.get('pair'),
        candidates=[{k:v for k,v in rec.items() if k not in
            ('copies','region_visibility','predicted_visible_copies','predicted_readable_copies','visibility_rule')}
                    for rec in route['candidates']]))


def prepare(route,width,height):
    """Freeze all eligibility before scoring. Does not receive truth, arm or content outcome."""
    candidates=[]
    for old in route['candidates']:
        new=copy.deepcopy(old)
        new['support_visibility']=visibility(old.get('pose'),width,height)
        new['predicted_readable_copies']=[v['slot'] for v in new['support_visibility'] if v['readable']]
        new['score_origin']={str(s):'archived' for s in new['predicted_readable_copies'] if str(s) in old['copies']}
        new['additional_slots']=[s for s in new['predicted_readable_copies'] if str(s) not in old['copies']]
        new['removed_slots']=[s for s in old['predicted_readable_copies'] if s not in new['predicted_readable_copies']]
        # Keep old ineligible scores for audit; decide() only consumes the new active set.
        candidates.append(new)
    return candidates


def replay(route):
    for mode in c.CONFIG['modes']:
        if reader.decide(route['candidates'],route['classes'],mode)!=route['decisions'][mode]:
            raise ValueError('Archived acceptance replay differs: '+mode)
    for rec in route['candidates']:
        for info in rec['copies'].values():
            values=info['scores']
            if not all(math.isfinite(v) for v in values):raise ValueError('Nonfinite archived score')
            rank=1+sum(v>=values[0] for v in values[1:]);margin=values[0]-max(values[1:])
            winner=max(range(len(values)),key=values.__getitem__)
            wm=values[winner]-max(v for i,v in enumerate(values) if i!=winner)
            if rank!=info['rank'] or abs(margin-info['margin'])>1e-12:
                raise ValueError('Archived score statistic mismatch')
            if info['accepted']!=(rank==1 and margin>c.THRESHOLD) or info['credible_conflict']!=(winner!=0 and wm>c.THRESHOLD):
                raise ValueError('Archived threshold identity mismatch')


def pose_token(pose):
    # No rounding/merging of close views.
    return digest(dict(angle=pose['angle'],translation=pose['translation']))


def compact(rec):
    return {k:v for k,v in rec.items() if k not in ('reference_curve','coarse_selected')}


def finish(old_route,new_candidates):
    for old,new in zip(old_route['candidates'],new_candidates):
        if old.get('pose')!=new.get('pose') or old.get('reference')!=new.get('reference'):
            raise ValueError('Saved pose/reference changed')
        if any(new['copies'][s]!=v for s,v in old['copies'].items()):
            raise ValueError('Archived content score overwritten')
    return dict(candidates=[compact(x) for x in new_candidates],classes=copy.deepcopy(old_route['classes']),
                geometry_sha256=geometry_identity(old_route),
                decisions={mode:reader.decide(new_candidates,old_route['classes'],mode) for mode in c.CONFIG['modes']})


@torch.no_grad()
def score_field(field,assets,slots):
    return {str(s):reader.content_information(assets.scores(field,c.COPY_POINTS[s-1],assets.copy_banks[s-1]),assets.copy_labels) for s in slots}
