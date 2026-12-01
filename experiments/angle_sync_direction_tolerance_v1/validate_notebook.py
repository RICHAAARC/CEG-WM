"""Explicit CPU fixture Run-all and resume; never scientific watermark evidence."""
import argparse
import ast
import base64
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAME = 'CEG_WM_AngleSync_Direction_Tolerance_Colab.ipynb'


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fixture-source', type=Path, required=True)
    args = parser.parse_args()
    out = args.output; out.mkdir(parents=True, exist_ok=True)
    worker, source = out / 'worker', out / 'source'
    if not source.exists():
        shutil.copytree(args.fixture_source, source)
    assert json.loads((source / 'run.json').read_text())['mode'] == 'synthetic_engineering_only'
    protected = {p: sha(p) for p in source.rglob('*') if p.is_file()}
    old = {p: sha(p) for p in (REPO / 'notebooks').glob('*AngleSync*.ipynb') if p.name != NAME}
    nb = nbformat.read(REPO / 'notebooks' / NAME, 4)
    packed = nb.cells[4].source
    encoded = next(n.value for n in ast.walk(ast.parse(packed)) if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) > 1000)
    raw = zlib.decompress(base64.b64decode(encoded))
    assert hashlib.sha256(raw).hexdigest() == nb.metadata['payload_sha256']
    for name, value in json.loads(raw).items():
        p = worker / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(value)
    manifest = json.loads((worker / 'frozen_manifest.json').read_text())
    assert all(sha(worker / 'frozen_strength' / name) == value for name, value in manifest['files'].items())
    nb.cells[1].source = "print('CPU fixture only; no Drive or model weights')"
    for cell in nb.cells:
        if cell.cell_type != 'code': continue
        cell.source = cell.source.replace('VALIDATION_ONLY = False', 'VALIDATION_ONLY = True')
        cell.source = cell.source.replace('/content/angle_sync_direction_tolerance_v1', str(worker))
        cell.source = cell.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-direction-tolerance-v1', str(out / 'results'))
        cell.source = cell.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-strength-confirm-v1/runs/e83a4c494a1696d0831a', str(source))
    with tempfile.TemporaryDirectory() as temp:
        kernel = Path(temp) / 'probe-qa'; kernel.mkdir()
        (kernel / 'kernel.json').write_text(json.dumps({'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'], 'display_name': 'CPU probe QA', 'language': 'python'}))
        km = KernelManager(kernel_name='probe-qa', kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        NotebookClient(nb, km=km, timeout=1200, resources={'metadata': {'path': str(out)}}).execute()
    nbformat.validate(nb); nbformat.write(nb, out / 'ENGINEERING_ONLY_executed.ipynb')
    assert not any(o.output_type == 'error' for c in nb.cells if c.cell_type == 'code' for o in c.outputs)
    root = Path(json.loads((out / 'results/latest_run.json').read_text())['root'])
    summary = json.loads((root / 'summary.json').read_text())
    assert summary['status'] == 'completed' and summary['mode'] == 'synthetic_engineering_only'
    assert summary['completed_comparison_conditions'] == 480
    assert summary['completed_tolerance_readouts'] == 2040 and summary['completed_tolerance_units'] == 120
    assert summary['completed_direction_capture_readouts'] == 1020
    assert summary['newly_generated_images'] == summary['optimization_updates'] == 0
    result_hashes = {p: sha(p) for folder in ('conditions', 'tolerance') for p in (root / folder).rglob('*') if p.is_file()}
    for stage in ('inspect', 'compare', 'tolerance', 'report'):
        r = subprocess.run([sys.executable, str(worker / 'run_probe.py'), stage, '--source', str(source), '--base', str(out / 'results'), '--synthetic'], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-3000:]
    assert all(sha(p) == value for p, value in result_hashes.items())
    assert all(sha(p) == value for p, value in protected.items())
    assert all(sha(p) == value for p, value in old.items())
    # Every successful blind route obeys the declared max 11+1 calls.
    for path in (root / 'conditions').rglob('result.json'):
        r = json.loads(path.read_text())
        for route in r['routes'].values():
            assert route['cost']['geometry_encodes'] <= 11
            assert route['cost']['content_encodes'] == int(route['fine']['selected_angle'] is not None)
    validation = {'scope': 'CPU fixture engineering only', 'notebook_cells': len(nb.cells),
                  'completed_comparison_conditions': 480, 'completed_tolerance_readouts': 2040,
                  'completed_direction_capture_readouts': 1020,
                  'source_files_unchanged': len(protected), 'resume_files_unchanged': len(result_hashes),
                  'old_notebooks_unchanged': True, 'frozen_payload_verified': True, 'real_model_executed': False}
    (out / 'validation.json').write_text(json.dumps(validation, indent=2) + '\n')
    print(json.dumps(validation, indent=2))


if __name__ == '__main__': main()
