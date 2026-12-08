"""Fixed top2, fixed-scale two-anchor geometry. No truth or content pose selection."""
import copy, math
import numpy as np
import torch
import geometry as geo
import closure_reader as old
from assets import information
from joint_closure import THRESHOLD

CONFIG = {
    'stage': 'saved_RGB_two_anchor_joint_geometry_v1',
    'source_run_id': 'bee93951310360e03cd7',
    'topk': 2, 'anchor_radius_px': 4., 'channel_radius_deg': 2., 'floating_boundary_atol': 1e-9,
    'angle_offsets': [-2., -1.5, -1., -.5, 0., .5, 1., 1.5, 2.],
    'translation_offsets_px': [-2., 0., 2.],
    'pair_rule': 'two distinct public sites AND direction identities; unit-scale rigid least squares; both residuals <=4px and both channel deviations <=2deg',
    'refinement': 'centroid translation refit at each angle, then9 fixed offsets; both anchor/channel constraints retained; maximum zero-reference margin only',
    'fallback': 'ineligible pair reuses frozen archived independent-candidate decision; eligible pair replaces it, no content-based fallback',
    'reference_gate': 'visibility only; reference rank and grid boundary are diagnostics, not content prerequisites',
    'content_threshold': THRESHOLD,
    'threshold_status': 'unchanged diagnostic scalar; new complete rule is not FPR calibrated',
    'automatic_expansion': False,
}

def translation(points, observations, angle):
    return (np.mean(observations, axis=0) - np.mean([geo.move(p, angle) for p in points], axis=0)).tolist()

def residuals(points, observations, angle, t):
    return [math.dist(geo.move(p, angle, t), q) for p, q in zip(points, observations)]

def pair_fit(proposals):
    if len(proposals) > 2: raise ValueError('Frozen top2 exceeded')
    out = {'eligible': False, 'proposals': copy.deepcopy(proposals)}
    if len(proposals) != 2: return {**out, 'reason': 'not_two_proposals'}
    if proposals[0]['site'] == proposals[1]['site']: return {**out, 'reason': 'same_original_site'}
    if proposals[0]['channel'] == proposals[1]['channel']: return {**out, 'reason': 'same_direction_identity'}
    points = [geo.SITES[p['site']] for p in proposals]
    observations = [p['observed_point'] for p in proposals]
    u, v = np.subtract(points[1], points[0]), np.subtract(observations[1], observations[0])
    if np.linalg.norm(v) < 1e-9: return {**out, 'reason': 'coincident_observations'}
    # Image coordinates use R=[[cos,sin],[-sin,cos]]. No scale fitting.
    angle = math.degrees(math.atan2(u[1]*v[0]-u[0]*v[1], float(np.dot(u, v))))
    t = translation(points, observations, angle)
    errors = residuals(points, observations, angle, t)
    channel_errors = [angle-p['channel'] for p in proposals]
    ok = max(errors) <= CONFIG['anchor_radius_px']+CONFIG['floating_boundary_atol'] and max(map(abs, channel_errors)) <= CONFIG['channel_radius_deg']+CONFIG['floating_boundary_atol']
    return {**out, 'eligible': bool(ok), 'reason': 'eligible' if ok else 'inconsistent_pair',
            'fit_pose': old.pose_record(angle, t), 'anchor_residuals_px': errors,
            'channel_errors_deg': channel_errors, 'observed_separation_px': float(np.linalg.norm(v)),
            'public_separation_px': float(np.linalg.norm(u)),
            'length_mismatch_px': float(np.linalg.norm(v)-np.linalg.norm(u))}

@torch.no_grad()
def detect(rt, assets, rgb, proposals, archived_blind):
    """Inputs are RGB and frozen RGB-derived top2/baseline records, never truth."""
    fit = pair_fit(proposals)
    if not fit['eligible']:
        return {'mode': 'archived_fallback', 'pair': fit, 'blind': copy.deepcopy(archived_blind)}
    points = [geo.SITES[p['site']] for p in proposals]
    observations = [p['observed_point'] for p in proposals]
    best, field_best, curve = None, None, []
    for da in CONFIG['angle_offsets']:
        angle = fit['fit_pose']['angle'] + da
        base = translation(points, observations, angle)
        for dy in CONFIG['translation_offsets_px']:
            for dx in CONFIG['translation_offsets_px']:
                t = geo.shift_translation(base, angle, dx, dy)
                errors = residuals(points, observations, angle, t)
                channels = [angle-p['channel'] for p in proposals]
                row = {'pose': old.pose_record(angle, t), 'anchor_residuals_px': errors,
                       'channel_errors_deg': channels, 'angle_offset': da, 'translation_offset': [dx, dy]}
                legal = max(errors) <= CONFIG['anchor_radius_px']+CONFIG['floating_boundary_atol'] and max(map(abs, channels)) <= CONFIG['channel_radius_deg']+CONFIG['floating_boundary_atol']
                if not legal or not old.visible(rgb, t):
                    curve.append({**row, 'status': 'outside_joint_constraints' if not legal else 'reference_outside'}); continue
                field = old.encode(rt, geo.rectify(rgb, angle, t))
                ref = information(assets.scores(field, geo.ORIGIN, assets.reference_bank))
                row.update(status='evaluated', reference=ref); curve.append(row)
                if best is None or ref['margin'] > best['reference']['margin']: best, field_best = row, field
    candidate = {'status': 'no_visible_joint_pose', 'proposal': copy.deepcopy(proposals[0]),
                 'joint_proposals': copy.deepcopy(proposals), 'pose': None, 'reference': None,
                 'reference_curve': curve, 'content': None, 'accepted': False}
    if best is not None:
        candidate.update(best, status='pose_available')
        # Content is first evaluated here, AFTER reference fixes the entire transform.
        candidate['content'] = information(assets.scores(field_best, geo.ORIGIN, assets.content_bank))
        candidate['accepted'] = old.accept(candidate, THRESHOLD)
    classes = [{'members': [0], 'representative': 0}] if best else []
    blind = {**old.decide([candidate], classes), 'candidates': [candidate],
             'proposals': copy.deepcopy(proposals), 'selected': candidate if candidate['accepted'] else None}
    return {'mode': 'joint_pair', 'pair': fit, 'blind': blind}

def assess(result, assignment, true_angle):
    """Evaluator only, called after all blind decisions. Includes BOTH identities."""
    if result['mode'] == 'archived_fallback': return old.assess(result['blind'], assignment, true_angle)
    c = result['blind']['candidates'][0]; pose = c.get('pose')
    if pose is None: return {'candidates': [{'strict_geometry': False}], 'selected': None, 'strict_full_chain': False}
    identities = [any(p['site'] == m['site'] and p['channel'] == m['channel'] for m in assignment['markers']) for p in c['joint_proposals']]
    errors = [math.dist(geo.move(geo.SITES[p['site']], pose['angle'], pose['translation']),
                        geo.move(geo.SITES[p['site']], true_angle, (128,128))) for p in c['joint_proposals']]
    origin = math.dist(pose['predicted_observed_origin'], geo.move(geo.ORIGIN, true_angle, (128,128)))
    row = {'identity_correct': all(identities), 'identities_correct': identities, 'marker_errors_px': errors,
           'marker_error_px': max(errors), 'origin_error_px': origin, 'angle_error': pose['angle']-true_angle}
    row['strict_geometry'] = all(identities) and max(errors) <= 4 and origin <= 4 and abs(row['angle_error']) <= .5
    accepted = result['blind']['accepted']
    return {'candidates': [row], 'selected': row if accepted else None, 'strict_full_chain': accepted and row['strict_geometry']}
