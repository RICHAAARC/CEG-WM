"""Saved-RGB direction-reader ablation and isolated residual-angle diagnostic.

Selectors receive observed RGB and frozen public readers only. No generation.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('frozen_fine', HERE / 'run_fine.py')
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)
a, b, m, loop = f.a, f.b, f.m, f.loop
ROUTES = ('direction_then_reference', 'reference_only_search')


def synchronize():
    if f.torch.cuda.is_available():
        f.torch.cuda.synchronize()


class CountedReader:
    def __init__(self, reader):
        self.reader = reader
        self.geometry_calls = self.content_calls = 0

    def geometry(self, image):
        self.geometry_calls += 1
        return self.reader.geometry(image)

    def content(self, image):
        self.content_calls += 1
        return self.reader.content(image)


def reference_coarse(image, read_geometry, angles, rotate=None):
    """Exhaust the SAME three public coarse angles using three encoder calls."""
    rotate = rotate or b.attack
    candidates = [{'angle': angle, 'reference': read_geometry(rotate(image, -angle))}
                  for angle in angles]
    eligible = [x['angle'] for x in candidates if x['reference']['reference_pass']]
    selected = eligible[0] if len(eligible) == 1 else None
    return {'candidates': candidates, 'eligible_angles': eligible, 'selected_angle': selected,
            'selection_status': 'unique' if selected is not None else ('ambiguous' if eligible else 'rejected')}


def blind_route(image, reader, route, policy):
    """No attack angle, source ID, original RGB, content-based ranking or truth."""
    counted = CountedReader(reader)
    synchronize()
    start = time.perf_counter()
    if route == ROUTES[0]:
        # Original geometry selector unchanged; suppress the unused coarse content read.
        coarse, _ = loop.blind_read(image, counted.geometry, lambda image: {'rank_pass': False})
        coarse.pop('content', None)
        coarse.pop('content_rank_accept', None)
    elif route == ROUTES[1]:
        coarse = reference_coarse(image, counted.geometry, policy['coarse_angles'])
    else:
        raise ValueError(route)
    geometry_only = {key: coarse[key] for key in ('selection_status', 'selected_angle', 'candidates')}
    fine, corrected = f.select_fine(image, geometry_only, counted.geometry, policy['offsets'], policy['tie_atol'])
    # Exactly one content read, only after the final blind geometry decision.
    content = counted.content(corrected) if corrected is not None else None
    synchronize()
    return {'coarse': coarse, 'fine': fine, 'content': content,
            'content_accept': bool(content and content['rank_pass']),
            'cost': {'geometry_encodes': counted.geometry_calls, 'content_encodes': counted.content_calls,
                     'total_encodes': counted.geometry_calls + counted.content_calls,
                     'seconds': time.perf_counter() - start}}


def tolerance_cases():
    return [(sid, arm, theta) for sid in f.design()['source_ids'] for arm in loop.ARMS
            for theta in f.design()['tolerance_attack_angles']]


def tolerance_path(root, sid, arm, theta):
    return root / 'tolerance' / sid / arm / f'attack_{theta:+.1f}' / 'result.json'


def evaluate(root, source, synthetic, stage):
    inputs = a.read(root / 'inputs.json')['conditions']
    ready = {(x['source'], x['arm'], x['angle']): x for x in inputs}
    cases = f.cases() if stage == 'compare' else tolerance_cases()
    path_fn = f.result_path if stage == 'compare' else tolerance_path
    pending = [(sid, arm, theta) for sid, arm, theta in cases if not path_fn(root, sid, arm, theta).exists()]
    if not pending:
        return
    rt = None
    try:
        for sid, arm, theta in pending:
            dest = path_fn(root, sid, arm, theta)
            base = {'source': sid, 'arm': arm, 'attack_angle': theta}
            try:
                if ready[(sid, arm, theta)]['status'] != 'ready':
                    raise ValueError('Input condition failed inspection: ' + ready[(sid, arm, theta)].get('message', ''))
                if rt is None:
                    rt = (m.ToyRuntime if synthetic else m.Runtime)(f.configuration(), transformer=False)
                    reader = loop.Readers(rt, f.configuration())
                if theta in f.design()['legacy_angles']:
                    image_path = loop.case_path(source, sid, arm, theta) / 'attacked.png'
                    with f.Image.open(image_path) as image:
                        observed = image.convert('RGB')
                else:
                    with f.Image.open(loop.image_path(source, sid, arm)) as image:
                        observed = b.attack(image.convert('RGB'), theta)
                    image_path = dest.parent / 'attacked.png'
                    m.write_image(image_path, observed)
                start = time.perf_counter()
                if stage == 'compare':
                    # All blind decisions finish BEFORE any truth-conditioned evaluation.
                    routes = {name: blind_route(observed, reader, name, f.design()) for name in ROUTES}
                    for value in routes.values():
                        selected = value['fine']['selected_angle']
                        value['angle_error'] = None if selected is None else selected - theta
                    oracle = reader.both(b.attack(observed, -theta))
                    result = {**base, 'status': 'completed', 'routes': routes, 'oracle': oracle}
                else:
                    probes = []
                    direction_probes = []
                    if theta == 10:
                        with f.Image.open(loop.image_path(source, sid, arm)) as image:
                            clean_for_direction_diagnostic = image.convert('RGB')
                    for residual in f.design()['residual_angles']:
                        # Independent resampling from observed RGB, NOT a chain of rotations.
                        # theta is known ONLY in this separate diagnostic branch.
                        view = b.attack(observed, -theta + residual)
                        scores = reader.both(view)
                        probes.append({'residual': residual, 'applied_correction': -theta + residual, **scores})
                        if theta == 10:
                            # Separately measure the existing +10 identity's capture curve.
                            # This is direct attacked RGB, not the rectified tolerance view.
                            geometry = reader.geometry(b.attack(clean_for_direction_diagnostic, 10 + residual))
                            direction_probes.append({'offset_from_label': residual, 'attack_angle': 10 + residual,
                                                     'geometry': geometry})
                    result = {**base, 'status': 'completed', 'probes': probes,
                              'direction_probes': direction_probes,
                              'scope': 'truth-conditioned tolerance diagnostic; never used by blind selectors'}
                result.update(input_sha=a.sha(image_path), seconds=time.perf_counter() - start)
            except Exception as exc:
                result = {**base, 'status': 'failed', 'error_type': type(exc).__name__, 'message': str(exc)[:800]}
                m.clear()
            a.atomic_json(dest, result)
            print(stage, sid, arm, theta, result['status'], flush=True)
    finally:
        if rt is not None:
            rt.close()


def sampled_interval(probes):
    """Contiguous sampled passes from zero; never use the furthest isolated pass."""
    table = {p['residual']: p['content']['rank_pass'] for p in probes}
    if not table.get(0, False):
        return {'zero_pass': False, 'negative_sampled_radius': None, 'positive_sampled_radius': None,
                'negative_first_fail': 0, 'positive_first_fail': 0, 'symmetric_sampled_radius': None}
    result = {'zero_pass': True}
    for label, sign in (('negative', -1), ('positive', 1)):
        radius, failure = 0, None
        for residual in sorted((x for x in table if x * sign > 0), key=abs):
            if not table[residual]:
                failure = abs(residual)
                break
            radius = abs(residual)
        result[label + '_sampled_radius'] = radius
        result[label + '_first_fail'] = failure
    result['symmetric_sampled_radius'] = min(result['negative_sampled_radius'], result['positive_sampled_radius'])
    return result


def csv(root, name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    b.write_csv(root / name, [{k: row.get(k) for k in fields} for row in rows])


def average(values):
    return sum(values) / len(values) if values else None


def report(root, source, identity):
    paired, curves, tolerance, intervals, missing = [], [], [], [], []
    direction_rows, direction_intervals = [], []
    for sid, arm, theta in f.cases():
        path = f.result_path(root, sid, arm, theta)
        record = a.read(path) if path.exists() else {'status': 'missing'}
        row = {'source': sid, 'arm': arm, 'attack_angle': theta, 'status': record['status']}
        if record['status'] != 'completed':
            missing.append({'stage': 'compare', **row, 'message': record.get('message')})
        else:
            for name in ROUTES:
                route = record['routes'][name]
                content = route['content'] or {}
                row.update({name + '_' + k: v for k, v in {
                    'pass': route['content_accept'], 'selected_angle': route['fine']['selected_angle'],
                    'angle_error': route['angle_error'], 'status': route['fine']['selection_status'],
                    'coarse_status': route['coarse']['selection_status'], 'rank33': content.get('rank33'),
                    'margin': content.get('margin'), **route['cost']}.items()})
                for phase in ('coarse', 'fine'):
                    for candidate in route[phase]['candidates']:
                        curves.append({'source': sid, 'arm': arm, 'attack_angle': theta, 'route': name,
                                       'phase': phase, 'candidate_angle': candidate['angle'],
                                       'reference_margin': f.ref_margin(candidate['reference']),
                                       'reference_rank35': candidate['reference']['reference_rank35']})
            row['oracle_content_pass'] = record['oracle']['content']['rank_pass']
        paired.append(row)
    for sid, arm, theta in tolerance_cases():
        path = tolerance_path(root, sid, arm, theta)
        record = a.read(path) if path.exists() else {'status': 'missing'}
        base = {'source': sid, 'arm': arm, 'attack_angle': theta, 'status': record['status']}
        if record['status'] != 'completed':
            missing.append({'stage': 'tolerance', **base, 'message': record.get('message')})
            tolerance.extend([{**base, 'residual': residual} for residual in f.design()['residual_angles']])
            intervals.append(base)
            if theta == 10:
                direction_rows.extend([{**base, 'offset_from_label': residual} for residual in f.design()['residual_angles']])
            continue
        intervals.append({**base, **sampled_interval(record['probes'])})
        for probe in record['probes']:
            c, g = probe['content'], probe['geometry']
            tolerance.append({**base, 'residual': probe['residual'], 'content_pass': c['rank_pass'],
                              'content_rank33': c['rank33'], 'content_margin': c['margin'],
                              'reference_pass': g['reference_pass'], 'reference_rank35': g['reference_rank35'],
                              'reference_margin': f.ref_margin(g)})
        if theta == 10:
            direction = record['direction_probes']
            for probe in direction:
                g = probe['geometry']
                direction_rows.append({**base, 'offset_from_label': probe['offset_from_label'],
                    'actual_attack_angle': probe['attack_angle'], 'identity_rank3': g['sync_rank3'],
                    'identity_rank35': g['sync_rank35'], 'label_in_top2': 10 in g['candidate_angles'],
                    'identity_margin_vs_other2': g['scores'][2] - max(g['scores'][:2]),
                    'identity_margin_vs_other34': g['scores'][2] - max(v for i, v in enumerate(g['scores']) if i != 2)})
            for criterion in ('rank3_first', 'rank35_first', 'top2_coverage'):
                points = []
                for probe in direction:
                    g = probe['geometry']
                    passed = (g['sync_rank3'] == 1 if criterion == 'rank3_first' else
                              g['sync_rank35'] == 1 if criterion == 'rank35_first' else 10 in g['candidate_angles'])
                    points.append({'residual': probe['offset_from_label'], 'content': {'rank_pass': passed}})
                direction_intervals.append({**base, 'criterion': criterion, **sampled_interval(points)})
    comparison = []
    for arm in loop.ARMS:
        for theta in f.design()['attack_angles']:
            group = [r for r in paired if r['arm'] == arm and r['attack_angle'] == theta and r['status'] == 'completed']
            row = {'arm': arm, 'attack_angle': theta, 'planned': 12, 'completed': len(group)}
            for name in ROUTES:
                row[name + '_pass'] = sum(r[name + '_pass'] for r in group)
                row[name + '_selected'] = sum(r[name + '_selected_angle'] is not None for r in group)
                row[name + '_mae_selected_only'] = average([abs(r[name + '_angle_error']) for r in group if r[name + '_angle_error'] is not None])
                row[name + '_mean_encodes'] = average([r[name + '_total_encodes'] for r in group])
                row[name + '_mean_seconds'] = average([r[name + '_seconds'] for r in group])
            row['reference_search_gains'] = sum(r[ROUTES[1] + '_pass'] and not r[ROUTES[0] + '_pass'] for r in group)
            row['reference_search_losses'] = sum(r[ROUTES[0] + '_pass'] and not r[ROUTES[1] + '_pass'] for r in group)
            comparison.append(row)
    tolerance_summary = []
    for arm in loop.ARMS:
        for theta in f.design()['tolerance_attack_angles']:
            for residual in f.design()['residual_angles']:
                group = [r for r in tolerance if r['arm'] == arm and r['attack_angle'] == theta and r['residual'] == residual and r['status'] == 'completed']
                tolerance_summary.append({'arm': arm, 'attack_angle': theta, 'residual': residual, 'planned': 12,
                    'completed': len(group), 'content_pass': sum(r['content_pass'] for r in group),
                    'reference_pass': sum(r['reference_pass'] for r in group),
                    'content_mean_margin': average([r['content_margin'] for r in group])})
    changed = [p for p, sha in identity['input_manifest'].items() if (a.sha(source / p) if (source / p).is_file() else None) != sha]
    completed = sum(r['status'] == 'completed' for r in paired)
    completed_tol = sum(r['status'] == 'completed' for r in intervals)
    summary = {'stage': f.design()['stage'], 'mode': identity['mode'],
        'status': 'completed' if completed == 480 and completed_tol == 120 and not changed else 'incomplete',
        'planned_comparison_conditions': 480, 'completed_comparison_conditions': completed,
        'planned_tolerance_units': 120, 'completed_tolerance_units': completed_tol,
        'planned_tolerance_readouts': 2040, 'completed_tolerance_readouts': sum(r['status'] == 'completed' for r in tolerance),
        'planned_direction_capture_readouts': 1020,
        'completed_direction_capture_readouts': sum(r['status'] == 'completed' for r in direction_rows),
        'source_integrity': {'unchanged': not changed, 'changed_paths': changed}, 'missing_or_failed': missing,
        'comparison': comparison, 'newly_generated_images': 0, 'optimization_updates': 0,
        'scope': 'reader-use ablation on unchanged combined signals; NOT removal of embedded direction signal',
        'cost_scope': 'each route independently evaluated; max 11 geometry + 1 final content VAE encodes; oracle extra excluded',
        'tolerance_scope': 'signed sampled residual curves; truth used only here; no automatic spacing selection',
        'direction_capture_scope': 'existing +10 identity at actual attacks 10+offset; does not validate a -10 embedded channel or other channel spacings',
        'threshold_status': 'strict ranks only; uncalibrated detection and FPR',
        'scientific_status': 'development_diagnostic_only', 'automatic_expansion': False}
    a.atomic_json(root / 'summary.json', summary)
    for name, rows in [('paired_routes.csv', paired), ('reference_curves.csv', curves), ('comparison.csv', comparison),
                       ('tolerance_readout.csv', tolerance), ('tolerance_summary.csv', tolerance_summary), ('tolerance_intervals.csv', intervals),
                       ('direction_capture.csv', direction_rows), ('direction_capture_intervals.csv', direction_intervals)]:
        csv(root, name, rows)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('inspect', 'compare', 'tolerance', 'report'))
    parser.add_argument('--source', type=Path, default=Path(f.design()['source_run']))
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--synthetic', action='store_true')
    args = parser.parse_args()
    # The design records this worker hash; changing code cannot silently reuse results.
    if f.design()['probe_worker_sha'] != a.sha(__file__):
        raise ValueError('Worker identity mismatch; rebuild the independent notebook')
    root, identity = f.initialize(args.base, args.source, args.synthetic)
    start, error = time.perf_counter(), None
    try:
        if args.stage == 'inspect':
            f.inspect_inputs(root, args.source, identity, args.synthetic)
        elif args.stage in ('compare', 'tolerance'):
            evaluate(root, args.source, args.synthetic, args.stage)
    except Exception as exc:
        error = {'type': type(exc).__name__, 'message': str(exc)[:800]}
        traceback.print_exc()
    finally:
        with (root / 'execution.jsonl').open('a') as log:
            log.write(json.dumps({'stage': args.stage, 'seconds': time.perf_counter() - start, 'error': error}) + '\n')
        summary = report(root, args.source, identity)
        print(json.dumps({k: v for k, v in summary.items() if k not in ('comparison', 'missing_or_failed')}, indent=2))
    if error:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
