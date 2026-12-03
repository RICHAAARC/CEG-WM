"""Post-selection explanations only. No diagnostic enters a blind proposal."""
import math
import numpy as np
import geometry as geo


def difference(left, right):
    return None if left is None or right is None else float(left-right)


def candidate_metrics(candidates, assignment, pose, assets, local):
    index=assets.identity_index(assignment['site'],assignment['channel'])
    truth=geo.move(geo.SITES[assignment['site']],pose['angle'],(-pose['crop'][0],-pose['crop'][1]))
    def near(c): return math.dist(c['observed_point'],truth)<=16
    def identity(c): return c['marker_index']==index
    def angle(c): return abs(c['coarse_angle']-pose['angle'])<=2
    true=[c for c in candidates if near(c) and identity(c) and angle(c)]
    wrong_location=[c for c in candidates if not near(c)]
    wrong_identity=[c for c in candidates if near(c) and not identity(c)]
    wrong_angle=[c for c in candidates if near(c) and identity(c) and not angle(c)]
    def best(items):return max(items,key=lambda c:c['marker_margin']) if items else None
    t,f,wi,wa=map(best,(true,wrong_location,wrong_identity,wrong_angle))
    result={'admitted_candidates':len(candidates),'true_candidate_present':t is not None,
        'true_candidate_margin':t['marker_margin'] if t else None,
        'true_candidate_score':t.get('winner_score') if t else None,
        'highest_false_location_margin':f['marker_margin'] if f else None,
        'score_at_highest_false_location_margin':f.get('winner_score') if f else None,
        'highest_false_location_raw_score':max((c['winner_score'] for c in wrong_location),default=None),
        'highest_wrong_identity_near_true_margin':wi['marker_margin'] if wi else None,
        'highest_wrong_angle_near_true_margin':wa['marker_margin'] if wa else None,
        'highest_false_pose_margin':max((c['marker_margin'] for c in candidates if not (near(c) and identity(c) and angle(c))),default=None),
        'false_location_candidates':len(wrong_location),
        'true_candidate_missing_reason':None if t else 'target identity/pose did not enter this admitted candidate set'}
    # Best nearest-phase response survives even when target is not the winner.
    diagnostic=max(local,key=lambda r:r['target_margin']) if local else None
    result.update(diagnostic_target_margin=diagnostic['target_margin'] if diagnostic else None,
        diagnostic_target_score=diagnostic['target_score'] if diagnostic else None,
        diagnostic_target_rank=diagnostic['identity_rank'] if diagnostic else None,
        diagnostic_phase=diagnostic.get('phase') if diagnostic else None,
        diagnostic_missing_reason=None if diagnostic else 'aligned view or local window absent from this scope')
    result['candidate_margin_gap']=difference(result['true_candidate_margin'],result['highest_false_location_margin'])
    result['diagnostic_margin_gap']=difference(result['diagnostic_target_margin'],result['highest_false_location_margin'])
    result['diagnostic_raw_score_gap']=difference(result['diagnostic_target_score'],result['highest_false_location_raw_score'])
    return result


def audit_scopes(scan,lattices,assignment,pose,assets,baseline_audit):
    """Same-domain diagnostics reuse encoded fields; no extra VAE or image search."""
    channel=assignment['channel'] if assets.variant=='ABC' else 0
    index=assets.identity_index(assignment['site'],assignment['channel'])
    truth=geo.move(geo.SITES[assignment['site']],pose['angle'],(-pose['crop'][0],-pose['crop'][1]))
    width,height=scan['observed_size'];center=(width/2,height/2);radius=min(width,height)/2-16
    full=candidate_metrics(scan['all_candidates'],assignment,pose,assets,baseline_audit['nearest_lattice_diagnostics'])
    full.update(scope='deployment_full',status='completed',lattice_windows=sum(x['rows']*x['cols'] for x in lattices),
        diagnostic_only=True,search_views=sorted(set(x['view_angle'] for x in lattices)))
    output={'deployment_full':full}
    for scope,angle in (('common_original_view',0),('common_aligned_view',pose['angle']-channel)):
        selected=[x for x in lattices if x['view_angle']==angle]
        if not selected:
            output[scope]={'scope':scope,'status':'view_not_in_deployment_search','diagnostic_only':True}
            continue
        candidates=[];local=[];windows=0;wrong_windows=0
        for lattice in selected:
            dx,dy=lattice['phase'];cols=lattice['cols'];scores=lattice['scores']
            offsets=np.arange(len(scores));points=np.stack(((offsets%cols+12)*8+dx-32,(offsets//cols+12)*8+dy-32),1)
            # Public inscribed disk in view coordinates. Identical window offsets
            # for paired routes, despite differing deployed view rotations.
            mask=((points-np.asarray(center))**2).sum(1)<=radius**2
            windows+=int(mask.sum());view_truth=np.asarray(geo.move(truth,-angle,origin=center))
            distances=((points-view_truth)**2).sum(1)
            wrong_windows+=int((mask & (distances>16**2)).sum())
            order=np.argsort(-scores,axis=1,kind='stable')[:,:2]
            first=scores[np.arange(len(scores)),order[:,0]];second=scores[np.arange(len(scores)),order[:,1]]
            for off in np.flatnonzero(mask & (order[:,0]<len(assets.identities)) & (first>second)):
                identity=int(order[off,0]);item=assets.identities[identity]
                c=item['channel'] if assets.variant=='ABC' else 0
                theta=angle+c
                # Auxiliary scope uses the identical full bank/opportunity count,
                # retaining all code winners even beyond deployed angle bounds.
                candidates.append({'marker_index':identity,'observed_point':geo.move(points[off].tolist(),angle,origin=center),
                    'coarse_angle':theta,'marker_margin':float(first[off]-second[off]),'winner_score':float(first[off])})
            nearest=int(np.argmin(distances))
            if mask[nearest] and distances[nearest]<=16**2:
                values=scores[nearest];other=np.delete(values,index)
                local.append({'phase':[dx,dy],'target_margin':float(values[index]-other.max()),
                    'target_score':float(values[index]),'identity_rank':1+int((other>=values[index]).sum())})
        stats=candidate_metrics(candidates,assignment,pose,assets,local)
        stats.update(scope=scope,status='completed',view_angle=angle,lattice_windows=windows,
            wrong_location_windows=wrong_windows,legal_identities=len(assets.identities),
            scores_per_window=assets.marker_bank.carriers.shape[0],domain_radius_px=radius,
            diagnostic_only=True,truth_used_for_aligned_view=(scope=='common_aligned_view'),
            scope_note='fixed inscribed disk; same total window opportunities, accepted/false-window counts may differ; no deployment angle-bound filter')
        output[scope]=stats
    return output


METRICS=('true_candidate_score','true_candidate_margin','highest_false_location_margin',
    'score_at_highest_false_location_margin','highest_false_location_raw_score',
    'highest_wrong_identity_near_true_margin','highest_wrong_angle_near_true_margin','highest_false_pose_margin',
    'candidate_margin_gap','diagnostic_target_score','diagnostic_target_margin','diagnostic_margin_gap','diagnostic_raw_score_gap')


def pair_values(left,right,prefix):
    out={}
    for metric in METRICS:
        out[prefix+'_'+metric]=difference(right.get(metric),left.get(metric))
    out[prefix+'_gap_decomposition_residual']=None
    parts=[out[prefix+'_'+m] for m in ('diagnostic_margin_gap','diagnostic_target_margin','highest_false_location_margin')]
    if all(v is not None for v in parts):out[prefix+'_gap_decomposition_residual']=parts[0]-(parts[1]-parts[2])
    return out


def build_pairs(rows):
    """New-old, ABC-upright and marked-null. Missing is never imputed to zero."""
    pairs=[]
    keys=('source','arm','pose_id','detector_key','response_scope','primary')
    for row in rows:
        kind=None;left=None
        if row['objective']=='spatial':
            left=next((x for x in rows if x['variant']==row['variant'] and x['objective']=='local' and all(x[k]==row[k] for k in keys)),None)
            kind='spatial_minus_local'
            if left:pairs.append({**{k:row[k] for k in keys},'pair_kind':kind,'left_config':left['config'],'right_config':row['config'],**pair_values(left,row,'delta')})
        if row['variant']=='ABC':
            left=next((x for x in rows if x['variant']=='AB_reference' and x['objective']==row['objective'] and all(x[k]==row[k] for k in keys)),None)
            if left:pairs.append({**{k:row[k] for k in keys},'pair_kind':'ABC_minus_matched_upright','left_config':left['config'],'right_config':row['config'],**pair_values(left,row,'delta')})
        if row['arm']!='unmarked':
            left=next((x for x in rows if x['config']==row['config'] and x['arm']=='unmarked' and all(x[k]==row[k] for k in keys if k!='arm')),None)
            if left:pairs.append({**{k:row[k] for k in keys},'pair_kind':'marked_minus_unmarked_diagnostic','left_config':left['config'],'right_config':row['config'],**pair_values(left,row,'delta')})
    return pairs


def comparison_table(rows,kind):
    """Available paired differences with explicit denominators; no zero imputation."""
    selected=[r for r in rows if r['pair_kind']==kind and r.get('primary') in (True,'True')
        and r['detector_key']=='main' and r['arm'] in ('marker_only','combined')]
    groups=sorted({(r['left_config'],r['right_config'],r['arm'],r['response_scope']) for r in selected})
    lines=['|新−旧/右−左|臂|范围|Δ真分差|Δ假分差|Δgap|Δ真原始分数|Δ假原始分数|',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for group in groups:
        rr=[r for r in selected if (r['left_config'],r['right_config'],r['arm'],r['response_scope'])==group]
        def value(metric):
            vv=[float(r['delta_'+metric]) for r in rr if r.get('delta_'+metric) not in (None,'')]
            return (f'{sum(vv)/len(vv):+.4f}' if vv else '缺失')+f' ({len(vv)}/{len(rr)})'
        values=[group[1]+' − '+group[0],group[2],group[3]]+[value(m) for m in
            ('diagnostic_target_margin','highest_false_location_margin','diagnostic_margin_gap','diagnostic_target_score','highest_false_location_raw_score')]
        lines.append('|'+ '|'.join(values)+'|')
    return '\n'.join(lines)
