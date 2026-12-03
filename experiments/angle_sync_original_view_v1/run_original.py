"""Two-stage saved-RGB diagnostic; gate evaluation is outside the blind detector."""
import argparse, importlib.metadata, json, platform, time, traceback
from pathlib import Path
import original_bootstrap
import numpy as np
import torch
from common import a, b, m, f, core, loop
import geometry as geo
import run_coordinate as old
from assets import Assets, MASTER, WRONG_MASTER
from readers import JointReferenceDetector
from original_reader import OriginalViewScanner, audit_acquisition, PHASES

HERE = Path(__file__).resolve().parent
STAGE = 'saved_RGB_original_view_blind_acquisition_v1'
SOURCE = '/content/drive/MyDrive/CEG-WM/angle-sync-blind-coordinate-v1/runs/26ab62de3183517a44f6'
PREVIOUS = '/content/drive/MyDrive/CEG-WM/angle-sync-phase-search-v1/runs/b065e881a08187c0c06e'

def cases():
    return [c for c in old.cases() if c[0] == 'ABC']

def path_for(root, stage, case):
    v, x, arm, p, key = case
    return root / stage / v / x['source'] / arm / p['id'] / key / 'result.json'

def metadata(case):
    v, x, arm, p, key = case
    return dict(variant=v, source=x['source'], arm=arm, pose_id=p['id'], detector_key=key)

def manifests(source, previous):
    images = {old.image_path(source, v, x['source'], arm) for v, x, arm, p, key in cases()}
    prior = {path_for(previous, 'readout', c) for c in cases()}
    return {label: {str(p.relative_to(parent)): a.sha(p) if p.exists() else None
        for p in sorted(paths | {parent/'run.json', parent/'summary.json'})}
        for label, parent, paths in (('images', source, images), ('previous', previous, prior))}

def initialize(base, source, previous, synthetic):
    for parent in (source, previous):
        if base.resolve().is_relative_to(parent.resolve()) or parent.resolve().is_relative_to(base.resolve()):
            raise ValueError('Output overlaps an input directory')
    identity = {'stage': STAGE, 'mode': 'synthetic_engineering_only' if synthetic else 'sd35_saved_RGB',
        'source': str(source), 'previous': str(previous), 'input_manifest': manifests(source, previous),
        'frozen': a.read(HERE/'original_frozen_identity.json'), 'model_config': f.configuration(),
        'code': {n: a.sha(HERE/n) for n in ('original_bootstrap.py', 'original_reader.py', 'run_original.py')},
        'scan_angles': [0], 'phases': PHASES, 'top_k': 2, 'planned_conditions': 120,
        'gate': {'combined_exact_cancellation': 4, 'marker_only_exact_cancellation': 4,
                 'correct_identity_and_position_top2': True, 'position_tolerance_px': 16},
        'refinement': 'frozen JointReferenceDetector, only after global acquisition gate',
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none',
        'python': platform.python_version(),
        'versions': {n: importlib.metadata.version(n) for n in ('torch', 'diffusers', 'numpy', 'Pillow')}}
    root = base/'runs'/a.digest(identity)[:20]; root.mkdir(parents=True, exist_ok=True)
    a.atomic_json(root/'run.json', identity); a.atomic_json(base/'latest_run.json', {'root': str(root)})
    torch.set_num_threads(2 if synthetic else 4)
    return root, identity

def integrity(source, previous, identity):
    changed = []
    for label, parent in (('images', source), ('previous', previous)):
        for name, digest in identity['input_manifest'][label].items():
            p = parent/name
            if digest is None or not p.exists() or a.sha(p) != digest:
                changed.append(label+'/'+name)
    return {'unchanged': not changed, 'changed_paths': changed}

def inspect_inputs(root, source, previous, identity, synthetic):
    src, prev, summary = [a.read(p) for p in (source/'run.json', previous/'run.json', previous/'summary.json')]
    if src['mode'] != ('synthetic_engineering_only' if synthetic else 'sd35_real'):
        raise ValueError('Source image mode mismatch')
    if prev['mode'] != identity['mode']:
        raise ValueError('Previous read mode mismatch')
    if src['stage'] != 'blind_coordinate_ABC_vs_AB_reference_v1' or prev['stage'] != 'saved_RGB_fixed_2px_phase_blind_acquisition_v1':
        raise ValueError('Source stage mismatch')
    if src['design'] != old.design() or src['model_config'] != f.configuration():
        raise ValueError('Frozen source configuration mismatch')
    if src['code'] != a.read(HERE/'frozen_payload_identity.json')['python_sha256']:
        raise ValueError('Original writer identity mismatch')
    if prev['code'] != identity['frozen']['previous_reader_code'] or prev['model_config'] != f.configuration():
        raise ValueError('Previous phase reader identity mismatch')
    if summary['status'] != 'completed' or summary['completed_conditions'] != 240:
        raise ValueError('Previous phase run incomplete')
    for name, digest in identity['input_manifest']['images'].items():
        if digest is None or prev['input_manifest']['images'].get(name) != digest:
            raise ValueError('Source image changed since phase run: '+name)
    if not integrity(source, previous, identity)['unchanged']:
        raise ValueError('Missing or changed input')
    for c in cases():
        value = a.read(path_for(previous, 'readout', c))
        if value['status'] != 'completed': raise ValueError('Previous condition incomplete')
    a.atomic_json(root/'inputs.json', {'ready': True, 'images': 20, 'previous_conditions': 120,
        'private_latent_cache_used': False, 'baseline_scope': 'archived phase decisions, not recomputed or timed in this run'})

def observed_image(source, case, device):
    v, x, arm, pose, key = case
    with loop.Image.open(old.image_path(source, v, x['source'], arm)) as im:
        rgb = core.from_image(im, device)
    return core.quantize_ste(geo.attack(rgb, pose['angle'], pose['crop']))

def read_record(root, stage, case):
    p = path_for(root, stage, case)
    return a.read(p) if p.exists() else {**metadata(case), 'status': 'missing'}

def verify_scan(record, path):
    if record['status'] != 'completed': return False
    artifact = path.parent/record['score_lattice_file']
    if not artifact.exists() or a.sha(artifact) != record['score_lattice_sha256']:
        raise ValueError('Saved score lattice changed or missing: '+str(artifact))
    return True

@torch.no_grad()
def acquire(root, source, synthetic):
    pending = [c for c in cases() if not path_for(root, 'acquisition', c).exists()]
    if not pending: return
    rt = (m.ToyRuntime if synthetic else m.Runtime)(f.configuration(), transformer=False)
    banks = {k: Assets(rt.device, 'ABC', MASTER if k == 'main' else WRONG_MASTER) for k in ('main', 'wrong')}
    try:
        for c in pending:
            record = metadata(c); dest = path_for(root, 'acquisition', c); started = time.perf_counter()
            # An interrupted unit remains visible; restarting never silently retries it.
            a.atomic_json(dest, {**record, 'status': 'started_unresolved', 'started_unix': time.time()})
            try:
                rgb = observed_image(source, c, rt.device); assets = banks[c[4]]
                scan, lattices = OriginalViewScanner(rt, assets).scan(rgb)
                # Blind scan has finished before any source assignment reaches evaluation.
                audit = audit_acquisition(scan, lattices, c[1], c[3], assets.identities)
                dest.parent.mkdir(parents=True, exist_ok=True)
                artifact = dest.parent/'score_lattices.npz'; temp = dest.parent/'score_lattices.tmp.npz'
                np.savez_compressed(temp, **lattices); temp.replace(artifact)
                record.update(status='completed', scan=scan, audit=audit,
                    score_lattice_file=artifact.name, score_lattice_sha256=a.sha(artifact))
                del lattices, rgb
            except Exception as exc:
                record.update(status='failed', message=str(exc)[:1000]); traceback.print_exc(); m.clear()
            record['attempt_seconds'] = time.perf_counter()-started
            a.atomic_json(dest, record)
            print('Acquire', c[1]['source'], c[2], c[3]['id'], c[4], record['status'], flush=True)
    finally: rt.close()

def localization_gate(records, source_ok=True):
    primary = {arm: [r for r in records if r.get('arm') == arm and r.get('detector_key') == 'main'
                   and r.get('audit', {}).get('exact_cancellation')]
               for arm in ('marker_only', 'combined')}
    counts = {arm: sum(r['status'] == 'completed' and r['audit']['top2_pose_coverage'] for r in rr)
              for arm, rr in primary.items()}
    completed = sum(r['status'] == 'completed' for r in records)
    passed = len(records) == 120 and completed == 120 and source_ok and all(
        len(primary[arm]) == 4 and counts[arm] == 4 for arm in primary)
    return {'pass': passed, 'completed_conditions': completed, 'planned_conditions': 120,
        'exact_cancellation_top2': counts, 'required_per_arm': 4,
        'scope': 'external experiment gate, never a per-image truth-assisted detector'}

@torch.no_grad()
def refine(root, source, identity, synthetic):
    records = [read_record(root, 'acquisition', c) for c in cases()]
    for c, r in zip(cases(), records):
        verify_scan(r, path_for(root, 'acquisition', c))
    gate = localization_gate(records)
    if not gate['pass']:
        print('Localization gate not passed. Zero-reference refinement and content reads NOT EXECUTED.', flush=True)
        return
    pending = [c for c in cases() if not path_for(root, 'readout', c).exists()]
    if not pending: return
    rt = (m.ToyRuntime if synthetic else m.Runtime)(f.configuration(), transformer=False)
    banks = {k: Assets(rt.device, 'ABC', MASTER if k == 'main' else WRONG_MASTER) for k in ('main', 'wrong')}
    try:
        for c in pending:
            record = metadata(c); started = time.perf_counter()
            a.atomic_json(path_for(root, 'readout', c), {**record, 'status': 'started_unresolved', 'started_unix': time.time()})
            try:
                acquisition_path = path_for(root, 'acquisition', c)
                ar = a.read(acquisition_path); scan = ar['scan']
                rgb = observed_image(source, c, rt.device)
                result = JointReferenceDetector(rt, banks[c[4]], (scan['proposals'], scan['raw_candidate_count'])).detect(rgb)
                result['standalone_cost'] = {k: result['cost'][k]+scan['cost'][k] for k in ('seconds', 'vae_encodes')}
                record.update(status='completed', result=result, assessment=old.assess(result, c[1], c[3], 'ABC'),
                    acquisition_sha256=a.sha(acquisition_path))
            except Exception as exc:
                record.update(status='failed', message=str(exc)[:1000]); traceback.print_exc(); m.clear()
            record['attempt_seconds'] = time.perf_counter()-started
            a.atomic_json(path_for(root, 'readout', c), record)
            print('Refine', c[1]['source'], c[2], c[3]['id'], c[4], record['status'], flush=True)
    finally: rt.close()

def report(root, source, previous, identity):
    rows, scans, groups = [], [], []
    input_state = integrity(source, previous, identity)
    for c in cases():
        ar = read_record(root, 'acquisition', c); rr = read_record(root, 'readout', c); scans.append(ar)
        row = {**metadata(c), 'exact_cancellation': c[3]['angle'] == c[1]['channel'],
               'acquisition_status': ar['status'], 'refinement_status': rr['status']}
        if ar['status'] == 'completed':
            verify_scan(ar, path_for(root, 'acquisition', c))
            row.update({k: ar['audit'][k] for k in ('top1_pose_coverage', 'top2_pose_coverage', 'first_correct_raw_rank', 'first_correct_nms_rank')})
            row.update(acquisition_encodes=ar['scan']['cost']['vae_encodes'], acquisition_seconds=ar['scan']['cost']['seconds'])
        if rr['status'] == 'completed':
            if rr['acquisition_sha256'] != a.sha(path_for(root, 'acquisition', c)):
                raise ValueError('Acquisition record changed after refinement')
            result, assess = rr['result'], rr['assessment']; content = result['content'] or {}
            row.update(content_accept=result['content_accept'], joint_pass=assess['joint_chain_success'],
                content_rank=content.get('rank'), content_margin=content.get('margin'),
                selection_status=result['status'], total_encodes=result['standalone_cost']['vae_encodes'],
                total_seconds=result['standalone_cost']['seconds'])
            row.update({k: assess.get(k) for k in ('site_correct', 'channel_correct', 'angle_error', 'origin_error_px', 'marker_error_px')})
        prior_path = path_for(previous, 'readout', c)
        if prior_path.exists():
            prior = a.read(prior_path)
            if prior.get('status') == 'completed':
                value, assess = prior['phase'], prior['phase_assessment']
                row.update(baseline_top2_pose_coverage=assess['proposal_pose_coverage'],
                    baseline_content_accept=value['content_accept'], baseline_joint_pass=assess['joint_chain_success'],
                    baseline_total_encodes=value['standalone_cost']['vae_encodes'], baseline_total_seconds=value['standalone_cost']['seconds'])
        rows.append(row)
    gate = localization_gate(scans, input_state['unchanged'])
    if not gate['pass']:
        for r in rows:
            if r['refinement_status'] == 'missing': r['refinement_status'] = 'not_executed_localization_gate'
    for arm in old.ARMS:
        for key in ('main', 'wrong'):
            for scope in ('all_poses', 'exact_cancellation'):
                rr = [r for r in rows if r['arm'] == arm and r['detector_key'] == key and (scope == 'all_poses' or r['exact_cancellation'])]
                nref = sum(r['refinement_status'] == 'completed' for r in rr)
                groups.append({'arm': arm, 'detector_key': key, 'scope': scope, 'planned': len(rr),
                    'acquired': sum(r['acquisition_status'] == 'completed' for r in rr), 'refined': nref,
                    **{metric: sum(bool(r.get(metric)) for r in rr) for metric in
                        ('top1_pose_coverage', 'top2_pose_coverage', 'baseline_top2_pose_coverage', 'baseline_content_accept', 'baseline_joint_pass')},
                    'content_accept': sum(r.get('content_accept', False) for r in rr) if nref else None,
                    'joint_pass': sum(r.get('joint_pass', False) for r in rr) if nref else None,
                    'new_accepts': sum(r.get('content_accept', False) and not r.get('baseline_content_accept', False) for r in rr) if nref else None,
                    'lost_accepts': sum(r.get('baseline_content_accept', False) and not r['content_accept'] for r in rr if 'content_accept' in r) if nref else None})
    completed_acq = sum(r['acquisition_status'] == 'completed' for r in rows)
    completed_ref = sum(r['refinement_status'] == 'completed' for r in rows)
    stopped = completed_acq == 120 and not gate['pass'] and input_state['unchanged']
    controls = [r for r in rows if r['detector_key'] == 'wrong' or r['arm'] in ('marker_only', 'reference_only', 'unmarked')]
    core_rows = [r for r in rows if r['arm'] == 'combined' and r['detector_key'] == 'main' and r['exact_cancellation']]
    closure = None if completed_ref != 120 else (gate['pass'] and input_state['unchanged']
        and len(core_rows) == 4 and all(r.get('joint_pass') for r in core_rows)
        and not any(r.get('content_accept') and not r.get('baseline_content_accept') for r in controls))
    status = 'completed_localization_gate_not_met' if stopped else ('completed' if completed_ref == 120 and input_state['unchanged'] else 'incomplete')
    summary = {'stage': STAGE, 'mode': identity['mode'], 'status': status,
        'planned_conditions': 120, 'completed_acquisition': completed_acq, 'completed_refinement': completed_ref,
        'localization_gate': gate, 'closure_gate_pass': closure,
        'refinement_execution': 'not_executed_localization_gate' if stopped else ('completed' if completed_ref == 120 else 'pending_or_incomplete'),
        'source_integrity': input_state, 'comparison': groups,
        'missing_or_failed_acquisition': [r for r in rows if r['acquisition_status'] != 'completed'],
        'missing_or_failed_refinement': [r for r in rows if r['refinement_status'] != 'completed'],
        'baseline_scope': 'archived five-view phase results; no fresh replay or cross-hardware timing equivalence claimed',
        'scan_angles': [0], 'fixed_public_sampling_phases': PHASES, 'coarse_candidates_kept': 2,
        'newly_generated_images': 0, 'optimization_updates': 0, 'loaded_models': ['VAE encoder only'],
        'quality_scope': 'source RGB unchanged; no new naturalness claim',
        'threshold_status': 'strict ranks only; controls are not calibrated FPR',
        'scientific_status': 'development_diagnostic_only', 'automatic_expansion': False}
    a.atomic_json(root/'localization_gate.json', gate); a.atomic_json(root/'summary.json', summary)
    for name, data in (('paired_readout.csv', rows), ('comparison.csv', groups)):
        fields = list(dict.fromkeys(k for r in data for k in r))
        b.write_csv(root/name, [{k: r.get(k) for k in fields} for r in data])
    return summary

def main():
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=('inspect', 'acquire', 'refine', 'report'))
    parser.add_argument('--base', type=Path, required=True); parser.add_argument('--source', type=Path, default=Path(SOURCE))
    parser.add_argument('--previous', type=Path, default=Path(PREVIOUS)); parser.add_argument('--synthetic', action='store_true')
    args = parser.parse_args(); root, identity = initialize(args.base, args.source, args.previous, args.synthetic)
    started = time.perf_counter(); error = None
    try:
        if args.stage == 'inspect': inspect_inputs(root, args.source, args.previous, identity, args.synthetic)
        elif args.stage in ('acquire', 'refine'):
            inspect_inputs(root, args.source, args.previous, identity, args.synthetic)
            if args.stage == 'acquire': acquire(root, args.source, args.synthetic)
            else: refine(root, args.source, identity, args.synthetic)
    except Exception as exc:
        error = {'type': type(exc).__name__, 'message': str(exc)[:1000]}; traceback.print_exc()
    finally:
        with (root/'execution.jsonl').open('a') as log:
            log.write(json.dumps({'stage': args.stage, 'seconds': time.perf_counter()-started, 'error': error})+'\n')
        summary = report(root, args.source, args.previous, identity)
        print(json.dumps({k: summary[k] for k in ('stage', 'status', 'completed_acquisition', 'completed_refinement', 'localization_gate', 'closure_gate_pass')}, indent=2))
    if error: raise SystemExit(1)

if __name__ == '__main__': main()
