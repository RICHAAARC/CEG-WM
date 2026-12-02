"""Explicit CPU-only full notebook QA and resume; never scientific evidence."""
import argparse,ast,base64,hashlib,json,shutil,subprocess,sys,tempfile,zlib
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_BlindCoordinate_Crop_Search_Check_Colab.ipynb'
SOURCE='/content/drive/MyDrive/CEG-WM/angle-sync-blind-coordinate-v1/runs/26ab62de3183517a44f6'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--fixture-source',type=Path,required=True);args=parser.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True);worker=out/'worker';source=out/'source'
    if not source.exists():shutil.copytree(args.fixture_source,source)
    assert json.loads((source/'run.json').read_text())['mode']=='synthetic_engineering_only'
    protected={p:sha(p) for p in source.rglob('*') if p.is_file()}
    old={p:sha(p) for p in (REPO/'notebooks').glob('*.ipynb') if p.name!=NAME}
    nb=nbformat.read(REPO/'notebooks'/NAME,4)
    encoded=next(n.value for n in ast.walk(ast.parse(nb.cells[4].source)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    raw=zlib.decompress(base64.b64decode(encoded));assert hashlib.sha256(raw).hexdigest()==nb.metadata['payload_sha256']
    for name,value in json.loads(raw).items():
        p=worker/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value)
    nb.cells[1].source="print('CPU surrogate only; no Drive, no pretrained model, no scientific claims')"
    for cell in nb.cells:
        if cell.cell_type!='code':continue
        cell.source=cell.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True').replace('/content/angle_sync_coordinate_check_v1',str(worker))
        cell.source=cell.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-coordinate-check-v1',str(out/'results')).replace(SOURCE,str(source))
    with tempfile.TemporaryDirectory() as temp:
        kernel=Path(temp)/'check-qa';kernel.mkdir()
        (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Check CPU QA','language':'python'}))
        km=KernelManager(kernel_name='check-qa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        NotebookClient(nb,km=km,timeout=7200,resources={'metadata':{'path':str(out)}}).execute()
    nbformat.validate(nb);nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
    root=Path(json.loads((out/'results/latest_run.json').read_text())['root']);s=json.loads((root/'summary.json').read_text())
    assert s['mode']=='synthetic_engineering_only' and s['status']=='completed',s
    assert s['completed_conditions']==240 and s['completed_crop_and_phase_probes']==24
    assert s['baseline_replay_pass'] and s['baseline_decisions_equal'] and s['baseline_max_abs_error']==0
    assert s['source_integrity']['unchanged'] and s['newly_generated_images']==s['optimization_updates']==0
    hashes={p:sha(p) for p in root.rglob('result.json')}
    for stage in ('inspect','read','report'):
        r=subprocess.run([sys.executable,str(worker/'run_check.py'),stage,'--source',str(source),'--base',str(out/'results'),'--synthetic'],capture_output=True,text=True)
        assert r.returncode==0,r.stderr[-3000:]
    assert all(sha(p)==v for p,v in hashes.items())
    assert all(sha(p)==v for p,v in protected.items()) and all(sha(p)==v for p,v in old.items())
    result={'scope':'CPU surrogate only, no real VAE results','notebook_cells':len(nb.cells),'paired_conditions':240,
        'blind_decisions':480,'crop_and_phase_probe_conditions':24,'baseline_max_abs_error':0,
        'source_files_unchanged':len(protected),'resume_results_unchanged':len(hashes),'old_notebooks_unchanged':True,'real_model_executed':False}
    (out/'validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
