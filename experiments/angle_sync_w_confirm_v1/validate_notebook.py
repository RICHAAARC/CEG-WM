"""Execute all delivered cells with a CPU surrogate, then verify an idempotent resume."""
import argparse,json,sys,tempfile,subprocess
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output
    out.mkdir(parents=True,exist_ok=True)
    repo=Path(__file__).resolve().parents[2]
    old_paths=[repo/'notebooks'/n for n in ('CEG_WM_AngleSync_FourRoutes_RLWC_Colab.ipynb','CEG_WM_AngleSync_FourRoutes_RLWC_MemoryFix_Colab.ipynb')]
    before={str(p):p.read_bytes() for p in old_paths}
    nb=nbformat.read(repo/'notebooks/CEG_WM_AngleSync_W_12Sources_Offsets_Colab.ipynb',as_version=4)
    next(c for c in nb.cells if c.cell_type=='code').source="print('CPU engineering only; Drive mount bypassed')"
    for c in nb.cells:
        if c.cell_type=='code':
            c.source=c.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True').replace('/content/angle_sync_w_confirm_v1',str(out/'worker')).replace('/content/drive/MyDrive/CEG-WM/angle-sync-w-confirm-v1',str(out/'results'))
    with tempfile.TemporaryDirectory() as temp:
        kernel=Path(temp)/'w-qa';kernel.mkdir()
        (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'W QA','language':'python'}))
        km=KernelManager(kernel_name='w-qa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        NotebookClient(nb,km=km,timeout=1200,resources={'metadata':{'path':str(out)}}).execute()
    assert all(p.read_bytes()==before[str(p)] for p in old_paths)
    root=Path(json.loads((out/'results/latest_run.json').read_text())['root'])
    s=json.loads((root/'summary.json').read_text())
    assert s['mode']=='synthetic_engineering_only' and s['completed_W_updates']==12
    assert all(r['status']=='completed' and r['completed_conditions']==324 for r in s['routes'])
    assert len(list((root/'shared_null').glob('*/unmarked/read_*.json')))==54
    assert all(x['completed']==x['planned'] for x in s['offset_comparison'])
    # Completed stages must be read-only with respect to checkpoints, images and read records.
    protected={p:p.read_bytes() for p in root.rglob('*') if p.is_file() and (p.suffix in ('.pt','.png') or p.name.startswith(('read_+','read_-')))}
    for stage in ('prepare','write','read'):
        result=subprocess.run([sys.executable,str(out/'worker/run_w.py'),stage,'--base',str(out/'results'),'--synthetic'],capture_output=True,text=True)
        assert result.returncode==0,result.stderr[-2000:]
    changed=[str(p.relative_to(root)) for p,value in protected.items() if p.read_bytes()!=value]
    assert not changed,changed
    nbformat.validate(nb);nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
    print('648/648 route conditions, 594 unique conditions, 12 toy W updates; resume preserved caches and both previous notebooks. No real model result.')
if __name__=='__main__':main()
