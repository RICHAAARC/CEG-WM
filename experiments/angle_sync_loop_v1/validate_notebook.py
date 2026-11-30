"""Run all notebook cells on CPU fixtures, including the expected C0 stop and resume."""
import argparse,json,sys,tempfile,subprocess
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
import run_loop as x

def fixture(source):
    cfg=x.configuration();x.a.atomic_json(source/'run.json',{'mode':'synthetic_engineering_only','stage':cfg['loop']['source_stage'],
        'config':cfg,'fixture_only':'Artificial cache and completion metadata; no actual optimization or diffusion performed'})
    x.m.prepare_sources(cfg,[{'id':sid,'seed':193+i} for i,sid in enumerate(cfg['loop']['source_ids'])],source,x.a.atomic_json,True)
    for sid in cfg['loop']['source_ids']:
        p=x.input_paths(source,sid)
        x.m.save_tensor(p['checkpoint'],{'parameter':x.torch.randn(1,16,24,24),'completed':list(range(16))})
        x.a.atomic_json(p['optimization'],{'completed_updates':16,'missing_update_indices':[],'fixture_only':True})

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output
    out.mkdir(parents=True,exist_ok=True);fixture(out/'source_fixture')
    repo=Path(__file__).resolve().parents[2]
    protected_old={p:p.read_bytes() for p in (repo/'notebooks').glob('*AngleSync*.ipynb') if 'C0_C1' not in p.name}
    nb=nbformat.read(repo/'notebooks/CEG_WM_AngleSync_C0_C1_LimitedLoop_Colab.ipynb',as_version=4)
    next(c for c in nb.cells if c.cell_type=='code').source="print('CPU engineering fixture only; no Drive or GPU')"
    for c in nb.cells:
        if c.cell_type=='code':
            c.source=c.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True').replace('/content/angle_sync_loop_v1',str(out/'worker'))
            c.source=c.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-limited-loop-v1',str(out/'results'))
            c.source=c.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-w-confirm-v1/runs/5ca70e5954cbfb467115',str(out/'source_fixture'))
    with tempfile.TemporaryDirectory() as temp:
        kernel=Path(temp)/'loop-qa';kernel.mkdir()
        (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Loop QA','language':'python'}))
        km=KernelManager(kernel_name='loop-qa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        NotebookClient(nb,km=km,timeout=1200,resources={'metadata':{'path':str(out)}}).execute()
    assert all(p.read_bytes()==value for p,value in protected_old.items())
    root=Path(json.loads((out/'results/latest_run.json').read_text())['root']);s=json.loads((root/'summary.json').read_text())
    assert s['mode']=='synthetic_engineering_only' and s['completed_output_images']==20
    assert s['precheck']['completed_cases']==80 and not s['precheck']['gate_pass']
    assert s['blind']['status']=='skipped_by_precheck' and s['blind']['completed_cases']==0
    assert all(v is None for v in s['blind']['decision_checks'].values())
    assert s['source_integrity']['unchanged'] and s['quality_pairs']==16
    protected={p:p.read_bytes() for p in root.rglob('*') if p.is_file() and (p.suffix in ('.pt','.png') or p.name in ('readout.json','embedding.json','allocation.json'))}
    for stage in ('inspect','write','precheck','blind','report'):
        result=subprocess.run([sys.executable,str(out/'worker/run_loop.py'),stage,'--base',str(out/'results'),'--source',str(out/'source_fixture'),'--synthetic'],capture_output=True,text=True)
        assert result.returncode==0,result.stderr[-2000:]
    assert all(p.read_bytes()==value for p,value in protected.items())
    nbformat.validate(nb);nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
    x.a.atomic_json(out/'validation.json',{'scope':'CPU fixture engineering only','output_images':20,'C0_conditions':80,
        'expected_C0_stop':True,'source_unchanged':True,'resume_preserved_outputs':True,'previous_notebooks_unchanged':True})
    print('20 images / 80 C0 conditions; expected C1 skip; source and old notebooks unchanged; resume passed. No real-model evidence.')
if __name__=='__main__':main()
