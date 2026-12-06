"""Two fixed blind proposals; reference-only refinement, then content verification."""
import math,time
from readers import JointReferenceDetector,synchronize
from matched_assets import annotate_selected_identity
from acceptance import accept,statistic

POLICY={
 'proposal_limit':2,'scanner':'unchanged matched-V2, 16 spatial phases',
 'refinement':'unchanged JointReferenceDetector; each view from received RGB',
 'duplicates':'upstream frozen NMS only; no post-refinement merging; two passing proposals are ambiguous',
 'decision':'exactly one reference-eligible candidate with content rank 1 and margin > shared CAL threshold',
 'calibration':'max(0, all eligible candidate content margins over all CAL nulls); strict >',
 'geometry_evaluation':'unchanged: correct identity, abs angle <=0.5 deg, marker/origin <=4px',
 'content_may_choose_angle':False,'content_may_expand_candidates':False,
}

def single_index(candidates):
    eligible=[i for i,c in enumerate(candidates) if c['status']=='selected']
    if not eligible:return None,'rejected'
    peak=max(candidates[i]['reference']['margin'] for i in eligible)
    winners=[i for i in eligible if candidates[i]['reference']['margin']==peak]
    return (winners[0],'selected') if len(winners)==1 else (None,'ambiguous')

def decide(candidates,threshold):
    if len(candidates)>2:raise ValueError('More than two fixed candidates')
    passing=[i for i,c in enumerate(candidates) if c['status']=='selected' and accept(c,threshold)]
    return {'status':'accepted' if len(passing)==1 else 'ambiguous' if passing else 'rejected',
            'selected_index':passing[0] if len(passing)==1 else None,'passing_indices':passing,
            'accepted':len(passing)==1}

def calibrate(records,expected):
    ids=[r['case_id'] for r in records]
    if len(ids)!=len(set(ids)) or set(ids)!=set(expected):raise ValueError('CAL roster mismatch')
    if any(r['status']!='completed' or r['split']!='cal' for r in records):raise ValueError('CAL incomplete')
    values=[statistic(c) for r in records for c in r['detection']['candidates'] if c['status']=='selected']
    threshold=max([0.0]+[v for v in values if v is not None])
    if not math.isfinite(threshold):raise ValueError('Nonfinite CAL')
    return {'threshold':threshold,'cal_conditions':len(ids),'eligible_content_reads':len(values),
            'policy':POLICY,'claim':'empirical maximum CAL null; no fixed-FPR guarantee',
            'cal_accepts':sum(decide(r['detection']['candidates'],threshold)['accepted'] for r in records)}

def detect(runtime,assets,rgb,scan):
    # scan is created from this received RGB/key, never from a saved truth-bearing record.
    proposals=scan['proposals']
    if len(proposals)>2:raise ValueError('Frozen scan exceeded top2')
    synchronize();start=time.perf_counter();candidates=[]
    for p in proposals:
        # Each candidate independently rectifies the ORIGINAL received RGB.
        one=JointReferenceDetector(runtime,assets,([p],scan['raw_candidate_count'])).detect(rgb)
        annotate_selected_identity(one);candidates.append(one)
    selected,status=single_index(candidates)
    baseline=candidates[selected] if selected is not None else {
        'status':status,'pose':None,'reference':None,'content':None,'content_accept':False}
    # The original single-candidate selector is reconstructed BEFORE looking at content.
    baseline={**baseline,'proposals':proposals,'raw_candidate_count':scan['raw_candidate_count']}
    synchronize()
    return {'candidates':candidates,'baseline':baseline,'baseline_index':selected,
            'proposals':proposals,'raw_candidate_count':scan['raw_candidate_count'],
            'cost':{'vae_encodes':scan['cost']['vae_encodes']+sum(c['cost']['vae_encodes'] for c in candidates),
                    'seconds':scan['cost']['seconds']+time.perf_counter()-start,
                    'content_evaluations':sum(c['cost']['content_evaluations'] for c in candidates)},
            'cost_scope':'fresh scan + all refinements + up to two content reads, shared with reconstructed baseline; baseline historical cost reported separately'}
