"""Saved RGB only: original coarse selector, zero-reference refinement, then content.

No generation/optimization entry point. Truth is used only after both blind decisions.
"""
from __future__ import annotations
import argparse, importlib.util, importlib.metadata, json, os, platform, sys, time, traceback
from pathlib import Path
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
FROZEN = HERE / 'frozen_strength'
if not FROZEN.exists():
    FROZEN = HERE.parent / 'angle_sync_strength_v1'
spec = importlib.util.spec_from_file_location('fine_frozen_strength', FROZEN / 'run_strength.py')
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
loop, m, a, b, core = s.loop, s.m, s.a, s.b, s.core


def design():
    return a.read(HERE / 'config.json')


def configuration():
    return a.read(HERE/'source_method.json')['config']


def cases():
    d = design()
    return [(sid, arm, angle) for sid in d['source_ids'] for arm in loop.ARMS for angle in d['attack_angles']]


def ref_margin(geometry):
    scores = geometry['scores']
    return scores[1] - max(v for i, v in enumerate(scores) if i != 1)


def select_fine(image, coarse, read_geometry, offsets, tie_atol=0, rotate=None):
    """No content callback, truth, arm, prompt, original image or source metadata.

    The original unique coarse decision is a prerequisite, never reopened.
    Every candidate is sampled from the observed image, including the zero offset.
    """
    rotate = rotate or b.attack
    result = {'selected_angle': None, 'selection_status': 'coarse_' + coarse['selection_status'],
              'candidates': [], 'reference_peak_angle': None, 'reference_peak_margin': None}
    if coarse['selection_status'] != 'unique':
        return result, None
    center = coarse['selected_angle']
    cached = next(x['reference'] for x in coarse['candidates'] if x['angle'] == center)
    for offset in offsets:
        angle = center + offset
        geometry = cached if offset == 0 else read_geometry(rotate(image, -angle))
        result['candidates'].append({'angle': angle, 'offset': offset, 'reference': geometry,
                                     'reference_margin': ref_margin(geometry), 'reused_coarse': offset == 0})
    scores = [x['reference_margin'] for x in result['candidates']]
    maximum = max(scores)
    winners = [i for i, value in enumerate(scores) if maximum - value <= tie_atol]
    result.update(reference_peak_margin=maximum, peak_count=len(winners))
    if len(winners) != 1:
        result['selection_status'] = 'fine_tied_peak'
        return result, None
    index = winners[0]
    winner = result['candidates'][index]
    result['reference_peak_angle'] = winner['angle']
    if index in (0, len(offsets) - 1):
        result['selection_status'] = 'fine_boundary_peak'
    elif not winner['reference']['reference_pass']:
        result['selection_status'] = 'fine_reference_rejected'
    else:
        result.update(selection_status='unique', selected_angle=winner['angle'])
        return result, rotate(image, -winner['angle'])
    return result, None


def blind_pair(image, reader, policy):
    # Original function reused exactly; its content result never enters select_fine.
    start = time.perf_counter()
    coarse, _ = loop.blind_read(image, reader.geometry, reader.content)
    coarse_seconds = time.perf_counter() - start
    start = time.perf_counter()
    geometry_only = {key: coarse[key] for key in ('selection_status', 'selected_angle', 'candidates')}
    fine, corrected = select_fine(image, geometry_only, reader.geometry, policy['offsets'], policy['tie_atol'])
    fine['content'] = reader.content(corrected) if corrected is not None else None
    fine['content_rank_accept'] = bool(fine['content'] and fine['content']['rank_pass'])
    timings = {'coarse_seconds': coarse_seconds, 'fine_incremental_seconds': time.perf_counter() - start,
               'coarse_vae_encodes': 3 + int(coarse['selected_angle'] is not None),
               'fine_additional_vae_encodes': (len(policy['offsets']) - 1 if coarse['selected_angle'] is not None else 0)
                   + int(corrected is not None)}
    return coarse, fine, corrected, timings


def source_paths(source):
    paths=[source/'run.json',source/'summary.json']
    for sid in design()['source_ids']:
        for arm in loop.ARMS:
            p=loop.image_path(source,sid,arm)
            paths.extend([p,p.parent/'embedding.json'])
            for angle in design()['legacy_angles']:
                pp=loop.case_path(source,sid,arm,angle)
                paths.extend([pp/'attacked.png',pp/'readout.json',source/'blind'/sid/arm/f'angle_{angle:+03d}'/'result.json'])
    return paths


def source_manifest(source):
    return {str(p.relative_to(source)): a.sha(p) if p.is_file() else None for p in source_paths(source)}


def initialize(base, source, synthetic):
    # Check before creating anything, even latest_run.json. Input tree is read-only.
    if base.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(base.resolve()):
        raise ValueError('Output base overlaps source')
    versions = {}
    for name in ('torch', 'numpy', 'Pillow', 'diffusers', 'transformers', 'accelerate'):
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name] = 'absent'
    identity = {'stage': design()['stage'], 'mode': 'synthetic_engineering_only' if synthetic else 'sd35_saved_RGB',
                'design': design(), 'source': str(source), 'input_manifest': source_manifest(source),
                'versions': versions, 'python': platform.python_version(),
                'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none',
                'worker_sha': a.sha(__file__), 'source_method_sha': a.sha(HERE/'source_method.json'), 'frozen_manifest': a.read(HERE / 'frozen_manifest.json'),
                'config': configuration(), 'geometry_keys': list(b.READER_KEYS), 'content_keys': loop.content_keys(configuration())}
    root = base / 'runs' / a.digest(identity)[:20]
    root.mkdir(parents=True, exist_ok=True)
    a.atomic_json(root / 'run.json', identity)
    a.atomic_json(base / 'latest_run.json', {'root': str(root)})
    torch.set_num_threads(2 if synthetic else min(4, os.cpu_count() or 2))
    torch.manual_seed(configuration()['seed'])
    return root, identity


def inspect_inputs(root,source,identity,synthetic):
    old=a.read(source/'run.json');expected=a.read(HERE/'source_method.json')
    if old['mode']!=('synthetic_engineering_only' if synthetic else 'sd35_real'):
        raise ValueError('Source mode mismatch')
    for key in ('stage','config','geometry_keys','content_keys'):
        if old[key]!=expected[key]:raise ValueError('Frozen 12-source method mismatch: '+key)
    summary=a.read(source/'summary.json')
    if not synthetic and (summary['status']!='completed' or not summary['precheck']['gate_pass'] or summary['blind']['status']!='completed'):
        raise ValueError('Source confirmation is incomplete or did not pass C0')
    rows=[]
    for sid,arm,angle in cases():
        record={'source':sid,'arm':arm,'angle':angle,'stratum':'legacy' if angle in design()['legacy_angles'] else 'off_grid'}
        try:
            clean=loop.image_path(source,sid,arm);emb=a.read(clean.parent/'embedding.json')
            if emb['source']!=sid or emb['arm']!=arm:raise ValueError('Image identity mismatch')
            paths=[clean]
            if record['stratum']=='legacy':
                pp=loop.case_path(source,sid,arm,angle);paths.append(pp/'attacked.png')
                prior=a.read(pp/'readout.json');blind=a.read(source/'blind'/sid/arm/f'angle_{angle:+03d}'/'result.json')
                for value in (prior,blind):
                    if value['status']!='completed' or value['source']!=sid or value['arm']!=arm or value['attack_angle']!=angle:
                        raise ValueError('Historical condition mismatch')
                    if value['input_sha']!=a.sha(pp/'attacked.png'):raise ValueError('Historical input hash mismatch')
            for path in paths:
                with Image.open(path) as im:
                    if im.mode!='RGB' or im.size!=(512,512):raise ValueError('Saved RGB shape/mode mismatch')
                    im.verify()
            record['status']='ready'
        except Exception as exc:record.update(status='failed',message=str(exc)[:800])
        rows.append(record)
    a.atomic_json(root/'inputs.json',{'conditions':rows,'source_files':len(identity['input_manifest']),
                                   'ready':sum(x['status']=='ready' for x in rows)})


def result_path(root,sid,arm,angle):
    return root/'conditions'/sid/arm/('angle_'+format(angle,'+.1f'))/'result.json'


def replay(old, new, previous_pre, direct, oracle):
    pairs = [(old['initial']['scores'], new['initial']['scores'])]
    for prior, current in zip(old['candidates'], new['candidates']):
        if prior['angle'] == current['angle']: pairs.append((prior['reference']['scores'], current['reference']['scores']))
    for key, current in (('direct', direct), ('oracle', oracle)):
        for bank in ('geometry', 'content'): pairs.append((previous_pre[key][bank]['scores'], current[bank]['scores']))
    if old.get('content') and new.get('content') and old['selected_angle'] == new['selected_angle']:
        pairs.append((old['content']['scores'], new['content']['scores']))
    error = max(abs(x - y) for xs, ys in pairs for x, y in zip(xs, ys))
    decisions_equal = all(old[k] == new[k] for k in ('selected_angle', 'selection_status', 'content_rank_accept'))
    decisions_equal &= old['initial']['candidate_angles'] == new['initial']['candidate_angles']
    decisions_equal &= old['eligible_angles'] == new['eligible_angles']
    if old.get('content') and new.get('content'):
        decisions_equal &= old['content']['rank33'] == new['content']['rank33']
    for key, current in (('direct', direct), ('oracle', oracle)):
        decisions_equal &= previous_pre[key]['geometry']['reference_rank35'] == current['geometry']['reference_rank35']
        decisions_equal &= previous_pre[key]['content']['rank33'] == current['content']['rank33']
    return {'max_abs_error': error, 'score_atol_pass': error <= design()['baseline_replay_atol'],
            'decisions_equal': bool(decisions_equal), 'historical_coarse_selected_angle': old['selected_angle'],
            'historical_coarse_content_rank_accept': old['content_rank_accept']}


def evaluate(root, source, synthetic):
    rows = a.read(root / 'inputs.json')['conditions']
    pending = [row for row in rows if not result_path(root, row['source'], row['arm'], row['angle']).exists()]
    if not pending: return
    if not any(x['status'] == 'ready' for x in pending):
        for row in pending: a.atomic_json(result_path(root, row['source'], row['arm'], row['angle']), row)
        return
    rt = (m.ToyRuntime if synthetic else m.Runtime)(configuration(), transformer=False)
    reader = loop.Readers(rt, configuration())
    route = source / design()['route']
    try:
        for row in pending:
            sid, arm, angle = row['source'], row['arm'], row['angle']
            dest = result_path(root, sid, arm, angle)
            if row['status'] != 'ready': a.atomic_json(dest, row); continue
            started = time.perf_counter()
            try:
                legacy=angle in design()['legacy_angles']
                if legacy:
                    pp=loop.case_path(source,sid,arm,angle);input_path=pp/'attacked.png'
                    with Image.open(input_path) as im:observed=im.convert('RGB')
                else:
                    # Evaluation creates a fixed attack from saved clean RGB, never from a previous rotated view.
                    clean_path=loop.image_path(source,sid,arm)
                    with Image.open(clean_path) as im:observed=b.attack(im.convert('RGB'),angle)
                    input_path=dest.parent/'attacked.png';m.write_image(input_path,observed)
                coarse, fine, corrected, timings = blind_pair(observed, reader, design())
                # Truth and source records enter only AFTER the two blind decisions.
                direct = reader.both(observed)
                oracle = direct if angle == 0 else reader.both(b.attack(observed, -angle))
                if legacy:
                    old=a.read(source/'blind'/sid/arm/f'angle_{angle:+03d}'/'result.json')
                    audit=replay(old,coarse,a.read(pp/'readout.json'),direct,oracle)
                else:
                    audit={'max_abs_error':None,'decisions_equal':None,'score_atol_pass':None,
                           'historical_coarse_content_rank_accept':None,'scope':'new off-grid attack, no historical counterpart'}
                record = {**row, 'status': 'completed', 'coarse': coarse, 'fine': fine, 'direct': direct, 'oracle': oracle,
                          'replay': audit, 'input_sha': a.sha(input_path), 'timing': timings,
                          'diagnostic_vae_encodes': 1 + int(angle != 0), 'total_seconds': time.perf_counter() - started}
                for key in ('coarse', 'fine'):
                    selected = record[key]['selected_angle']
                    record[key]['angle_error'] = None if selected is None else selected - angle
                if corrected is not None: m.write_image(dest.parent / 'fine_selected.png', corrected)
            except Exception as exc:
                record = {**row, 'status': 'failed', 'type': type(exc).__name__, 'message': str(exc)[:800]}
                m.clear()
            a.atomic_json(dest, record)
            print('Saved-RGB read', sid, arm, angle, record['status'], flush=True)
    finally:
        rt.close()


def report(root, source, identity):
    rows, curves, missing = [], [], []
    for sid, arm, angle in cases():
        path = result_path(root, sid, arm, angle)
        result = a.read(path) if path.exists() else {'status': 'missing'}
        row = {'source': sid, 'arm': arm, 'angle': angle, 'stratum': 'legacy' if angle in design()['legacy_angles'] else 'off_grid', 'status': result['status']}
        if result['status'] != 'completed':
            missing.append({**row, 'message': result.get('message')}); rows.append(row); continue
        row.update(replay_score_error=result['replay']['max_abs_error'], replay_decisions_equal=result['replay']['decisions_equal'],
                   historical_coarse_pass=result['replay']['historical_coarse_content_rank_accept'],
                   coarse_seconds=result['timing']['coarse_seconds'], fine_incremental_seconds=result['timing']['fine_incremental_seconds'],
                   vae_encodes=result['timing']['coarse_vae_encodes'] + result['timing']['fine_additional_vae_encodes'] + result['diagnostic_vae_encodes'])
        for name in ('coarse', 'fine'):
            value = result[name]; content = value.get('content') or {}
            row.update({name + '_pass': value['content_rank_accept'], name + '_selected_angle': value['selected_angle'],
                        name + '_angle_error': value['angle_error'], name + '_selection_status': value['selection_status'],
                        name + '_content_margin': content.get('margin'), name + '_content_rank33': content.get('rank33'),
                        name + '_wrong_keys_beating_target': content.get('wrong_keys_beating_target')})
        for name in ('direct', 'oracle'):
            content = result[name]['content']
            row.update({name + '_pass': content['rank_pass'], name + '_content_margin': content['margin'],
                        name + '_content_rank33': content['rank33'], name + '_reference_pass': result[name]['geometry']['reference_pass']})
        row['fine_reference_peak_angle'] = result['fine']['reference_peak_angle']
        row['fine_reference_peak_margin'] = result['fine']['reference_peak_margin']
        for candidate in result['fine']['candidates']:
            curves.append({'source': sid, 'arm': arm, 'attack_angle': angle, 'candidate_angle': candidate['angle'],
                           'offset': candidate['offset'], 'reference_margin': candidate['reference_margin'],
                           'reference_rank35': candidate['reference']['reference_rank35'], 'reused_coarse': candidate['reused_coarse']})
        rows.append(row)
    comparisons = []
    for arm in loop.ARMS:
        for angle in design()['attack_angles']:
            group = [x for x in rows if x['arm'] == arm and x['angle'] == angle and x['status'] == 'completed']
            comp = {'arm': arm, 'angle': angle, 'planned': len(design()['source_ids']), 'completed': len(group), 'stratum': 'legacy' if angle in design()['legacy_angles'] else 'off_grid'}
            for name in ('direct', 'oracle', 'coarse', 'fine'):
                comp[name + '_content_pass'] = sum(x[name + '_pass'] for x in group)
            comp.update(gains=sum(x['fine_pass'] and not x['coarse_pass'] for x in group),
                        losses=sum(x['coarse_pass'] and not x['fine_pass'] for x in group))
            for name in ('coarse', 'fine'):
                errors = [abs(x[name + '_angle_error']) for x in group if x[name + '_angle_error'] is not None]
                comp[name + '_selected'] = len(errors)
                comp[name + '_mean_abs_angle_error_selected_only'] = sum(errors) / len(errors) if errors else None
                comp[name + '_reject_or_ambiguous'] = len(group) - len(errors)
                comp[name + '_joint_content_and_angle_within_half_degree'] = sum(x[name + '_pass'] and x[name + '_angle_error'] is not None and abs(x[name + '_angle_error']) <= .5 for x in group)
            for name in ('coarse','fine','oracle'):
                margins=[x[name+'_content_margin'] for x in group if x[name+'_content_margin'] is not None]
                comp[name+'_mean_content_margin_selected_only']=sum(margins)/len(margins) if margins else None
            paired=[x for x in group if x['coarse_content_margin'] is not None and x['fine_content_margin'] is not None]
            comp['paired_margin_count']=len(paired)
            comp['paired_mean_content_margin_gain']=sum(x['fine_content_margin']-x['coarse_content_margin'] for x in paired)/len(paired) if paired else None
            comp['paired_margin_improved']=sum(x['fine_content_margin']>x['coarse_content_margin'] for x in paired)
            comparisons.append(comp)
    changed = [path for path, sha in identity['input_manifest'].items()
               if (a.sha(source / path) if (source / path).is_file() else None) != sha]
    complete = [x for x in rows if x['status'] == 'completed']
    legacy=[x for x in complete if x['stratum']=='legacy']
    nominal=[x for x in complete if x['arm']=='combined' and x['angle'] in (0,10)]
    offsets=[x for x in complete if x['arm']=='combined' and x['angle'] not in (0,10)]
    controls=[x for x in complete if x['arm'] in ('unmarked','sync_only','reference_only')]
    paired=[x for x in offsets if x['coarse_angle_error'] is not None and x['fine_angle_error'] is not None]
    checks={'all_480_completed':len(complete)==480,'source_unchanged':not changed,
        'historical_replay_decisions_equal':len(legacy)==240 and all(x['replay_decisions_equal'] for x in legacy),
        'nominal_no_content_loss':len(nominal)==24 and not any(x['coarse_pass'] and not x['fine_pass'] for x in nominal),
        'nominal_no_angle_degradation':len(nominal)==24 and all(x['fine_angle_error'] is not None and x['coarse_angle_error'] is not None and abs(x['fine_angle_error'])<=abs(x['coarse_angle_error']) for x in nominal),
        'offset_no_content_loss':len(offsets)==72 and not any(x['coarse_pass'] and not x['fine_pass'] for x in offsets),
        'offset_all_selected_and_mean_angle_error_improved':len(paired)==72 and sum(abs(x['fine_angle_error']) for x in paired)<sum(abs(x['coarse_angle_error']) for x in paired),
        'offset_all_selected_and_mean_content_margin_improved':len(paired)==72 and sum(x['fine_content_margin'] for x in paired)>sum(x['coarse_content_margin'] for x in paired),
        'no_new_no_content_control_accept':len(controls)==288 and not any(x['fine_pass'] and not x['coarse_pass'] for x in controls)}
    summary = {'stage': design()['stage'], 'mode': identity['mode'], 'status': 'completed' if len(complete) == 480 and not changed else 'incomplete',
               'source_run': str(source), 'source_route': design()['route'], 'planned_sources': 12, 'planned_conditions': 480, 'planned_legacy_conditions':240, 'planned_off_grid_conditions':240,
               'completed_conditions': len(complete), 'missing_or_failed': missing, 'comparison': comparisons,
               'source_integrity': {'unchanged': not changed, 'changed_paths': changed}, 'decision_checks': checks,
               'development_candidate_checks_pass': all(checks.values()),
               'baseline_replay_atol': design()['baseline_replay_atol'],
               'baseline_max_abs_error': max((x['replay_score_error'] for x in legacy), default=None),
               'baseline_score_replay_pass': len(legacy) == 240 and all(x['replay_score_error'] <= design()['baseline_replay_atol'] for x in legacy),
               'baseline_decision_mismatch_conditions': [x for x in legacy if not x['replay_decisions_equal']],
               'newly_generated_images': 0, 'optimization_updates': 0, 'loaded_models': ['frozen VAE, encode only'],
               'quality_scope': 'source images unchanged; fine_selected.png are resampled detection views, not new generated images; no new naturalness claim',
               'threshold_status': 'strict ranks only, no calibrated detection/FPR; rejected views have no content decision',
               'scientific_status': 'independent_source_readback_diagnostic_not_calibrated', 'quality_review': 'pending_human_review_of_existing_60_images', 'automatic_expansion': False}
    a.atomic_json(root / 'summary.json', summary)
    # Normalize columns so failed rows remain valid CSV rows with explicit missing fields.
    for filename, data in (('paired_readout.csv', rows), ('reference_curves.csv', curves), ('comparison.csv', comparisons)):
        fields = list(dict.fromkeys(key for row in data for key in row))
        b.write_csv(root / filename, [{key: row.get(key) for key in fields} for row in data])
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('inspect', 'read', 'report'))
    parser.add_argument('--source', type=Path, default=Path(design()['source_run']))
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--synthetic', action='store_true')
    args = parser.parse_args()
    root, identity = initialize(args.base, args.source, args.synthetic)
    started = time.perf_counter(); error = None
    try:
        if args.stage == 'inspect': inspect_inputs(root, args.source, identity, args.synthetic)
        elif args.stage == 'read': evaluate(root, args.source, args.synthetic)
    except Exception as exc:
        error = {'type': type(exc).__name__, 'message': str(exc)[:800]}; traceback.print_exc()
    finally:
        p = root / 'execution.jsonl'
        with p.open('a', encoding='utf-8') as f:
            f.write(json.dumps({'stage': args.stage, 'seconds': time.perf_counter() - started, 'error': error,
                                'peak_gpu_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0}) + '\n')
        output = report(root, args.source, identity)
        print(json.dumps({'root': str(root), 'status': output['status'], 'completed_conditions': output['completed_conditions'],
                          'decision_checks': output['decision_checks']}, indent=2))
    if error: raise SystemExit(1)


if __name__ == '__main__': main()
