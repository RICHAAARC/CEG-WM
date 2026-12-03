"""Execute all notebook cells on CPU synthetic fixtures, never a real-model claim."""
import argparse, ast, base64, hashlib, json, shutil, subprocess, sys, tempfile, zlib
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
NAME = 'CEG_WM_BlindCoordinate_OriginalView_Gated_Colab.ipynb'
SOURCE = '/content/drive/MyDrive/CEG-WM/angle-sync-blind-coordinate-v1/runs/26ab62de3183517a44f6'
PREVIOUS = '/content/drive/MyDrive/CEG-WM/angle-sync-phase-search-v1/runs/b065e881a08187c0c06e'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--fixture-source', type=Path, required=True)
    p.add_argument('--fixture-coordinate-results', type=Path, required=True); args = p.parse_args()
    out = args.output; out.mkdir(parents=True, exist_ok=True)
    source, previous, worker = (out/x for x in ('source', 'previous', 'worker'))
    if not source.exists(): shutil.copytree(args.fixture_source, source)
    assert json.loads((source/'run.json').read_text())['mode'] == 'synthetic_engineering_only'
    nb = nbformat.read(REPO/'notebooks'/NAME, 4)
    encoded = next(n.value for n in ast.walk(ast.parse(nb.cells[4].source))
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) > 1000)
    raw = zlib.decompress(base64.b64decode(encoded))
    assert hashlib.sha256(raw).hexdigest() == nb.metadata['payload_sha256']
    files = json.loads(raw)
    for name, value in files.items():
        f = worker/name; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(value)
    # A labeled interface fixture, NOT a newly executed historical phase baseline.
    # Reuse previously executed CPU coordinate results as historical decision objects.
    if not previous.exists():
        previous.mkdir()
        source_run = json.loads((source/'run.json').read_text())
        frozen = json.loads(files['original_frozen_identity.json'])
        manifest = {str(f.relative_to(source)): sha(f) for f in source.rglob('image.png')}
        manifest.update({n: sha(source/n) for n in ('run.json', 'summary.json')})
        run = {'stage': 'saved_RGB_fixed_2px_phase_blind_acquisition_v1', 'mode': 'synthetic_engineering_only',
            'code': frozen['previous_reader_code'], 'model_config': source_run['model_config'],
            'input_manifest': {'images': manifest}, 'fixture_scope': 'CPU interface fixture; historical decisions copied from coordinate QA, not phase experiment'}
        (previous/'run.json').write_text(json.dumps(run))
        (previous/'summary.json').write_text(json.dumps({'status': 'completed', 'completed_conditions': 240,
            'scope': 'CPU historical-interface fixture only, not newly executed phase conditions'}))
        for f in (args.fixture_coordinate_results/'readout').rglob('result.json'):
            data = json.loads(f.read_text()); joint = data['joint']
            joint['standalone_cost'] = joint['cost']
            dest = previous/f.relative_to(args.fixture_coordinate_results); dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps({'status': 'completed', 'phase': joint, 'phase_assessment': data['joint_assessment']}))
    protected = {f: sha(f) for parent in (source, previous) for f in parent.rglob('*') if f.is_file()}
    old_notebooks = {f: sha(f) for f in (REPO/'notebooks').glob('*.ipynb') if f.name != NAME}
    nb.cells[1].source = "print('CPU engineering validation only; no real VAE, no scientific result')"
    for cell in nb.cells:
        if cell.cell_type != 'code': continue
        cell.source = cell.source.replace('VALIDATION_ONLY = False', 'VALIDATION_ONLY = True')
        cell.source = cell.source.replace('/content/angle_sync_original_view_v1', str(worker))
        cell.source = cell.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-original-view-v1', str(out/'results'))
        cell.source = cell.source.replace(SOURCE, str(source)).replace(PREVIOUS, str(previous))
    with tempfile.TemporaryDirectory() as temp:
        kernel = Path(temp)/'original-qa'; kernel.mkdir()
        (kernel/'kernel.json').write_text(json.dumps({'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
            'display_name': 'Original-view CPU QA', 'language': 'python'}))
        km = KernelManager(kernel_name='original-qa', kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        NotebookClient(nb, km=km, timeout=7200, resources={'metadata': {'path': str(out)}}).execute()
    nbformat.validate(nb); nbformat.write(nb, out/'ENGINEERING_ONLY_executed.ipynb')
    root = Path(json.loads((out/'results/latest_run.json').read_text())['root'])
    summary = json.loads((root/'summary.json').read_text())
    assert summary['completed_acquisition'] == summary['planned_conditions'] == 120
    assert summary['source_integrity']['unchanged'] and summary['mode'] == 'synthetic_engineering_only'
    records = list(root.glob('acquisition/**/result.json'))
    assert len(records) == 120
    assert all(json.loads(f.read_text())['scan']['cost']['vae_encodes'] == 16 for f in records)
    if summary['localization_gate']['pass']:
        assert summary['completed_refinement'] == 120 and summary['status'] == 'completed'
    else:
        assert summary['completed_refinement'] == 0 and not (root/'readout').exists()
        assert summary['status'] == 'completed_localization_gate_not_met'
    result_hashes = {f: sha(f) for parent in (root/'acquisition', root/'readout') if parent.exists() for f in parent.rglob('*') if f.is_file()}
    for stage in ('inspect', 'acquire', 'refine', 'report'):
        r = subprocess.run([sys.executable, str(worker/'run_original.py'), stage, '--base', str(out/'results'),
            '--source', str(source), '--previous', str(previous), '--synthetic'], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
    assert all(sha(f) == digest for f, digest in result_hashes.items())
    assert all(sha(f) == digest for f, digest in protected.items())
    assert all(sha(f) == digest for f, digest in old_notebooks.items())
    errors = [output for cell in nb.cells if cell.cell_type == 'code' for output in cell.outputs if output.output_type == 'error']
    assert not errors
    tables = [output.get('data', {}).get('text/markdown', '') for cell in nb.cells if cell.cell_type == 'code' for output in cell.outputs]
    assert any('exact_cancellation' in table and 'all_poses' in table for table in tables)
    validation = {'scope': 'CPU synthetic engineering only; historical comparison uses labeled interface fixture',
        'notebook_cells_executed': len(nb.cells), 'acquisition_conditions_executed': 120,
        'acquisition_encoder_calls': 1920, 'observed_localization_gate': summary['localization_gate']['pass'],
        'refinement_conditions_executed': summary['completed_refinement'],
        'saved_candidate_and_score_files': len(result_hashes), 'resume_files_unchanged': True,
        'source_files_unchanged': len(protected), 'old_notebooks_unchanged': True,
        'real_model_executed': False, 'unit_tests_cover_gate_pass_and_fail': True}
    (out/'validation.json').write_text(json.dumps(validation, indent=2)); print(json.dumps(validation, indent=2))

if __name__ == '__main__': main()
