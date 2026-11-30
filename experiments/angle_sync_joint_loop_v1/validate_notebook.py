"""Run-all CPU fixture, 64 actual surrogate optimizer steps, immutable input and resume checks."""
import argparse,json,subprocess,sys,tempfile
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
import run_joint as x

def fixtures(out):
    source=out/'source_fixture';cfg=x.loop.configuration()
    x.a.atomic_json(source/'run.json',{'mode':'synthetic_engineering_only','stage':cfg['loop']['source_stage'],'config':cfg,
        'fixture_scope':'Artificial prior W completion metadata; not real W optimization evidence'})
    x.m.prepare_sources(cfg,[{'id':sid,'seed':193+i} for i,sid in enumerate(cfg['loop']['source_ids'])],source,x.a.atomic_json,True)
    for sid in cfg['loop']['source_ids']:
        paths=x.loop.input_paths(source,sid)
        x.m.save_tensor(paths['checkpoint'],{'parameter':x.carrier(x.b.KEYS[10],'cpu')*96,'completed':list(range(16))})
        x.a.atomic_json(paths['optimization'],{'completed_updates':16,'missing_update_indices':[],'fixture_only':True})
    previous,_,_=x.loop.initialize(out/'previous_fixture',source,True)
    x.loop.inspect_source(previous,source,cfg,True);x.loop.write_images(previous,source,cfg,True)
    return source,previous

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output
    out.mkdir(parents=True,exist_ok=True);source,previous=fixtures(out)
    protected_inputs={p:p.read_bytes() for folder in (source,previous) for p in folder.rglob('*') if p.is_file()}
    repo=Path(__file__).resolve().parents[2]
    old={p:p.read_bytes() for p in (repo/'notebooks').glob('*AngleSync*.ipynb') if 'Joint16' not in p.name}
    nb=nbformat.read(repo/'notebooks/CEG_WM_AngleSync_Joint16_C0_C1_Colab.ipynb',as_version=4)
    next(c for c in nb.cells if c.cell_type=='code').source="print('CPU fixture only; no Drive or GPU execution')"
    for cell in nb.cells:
        if cell.cell_type=='code':
            cell.source=cell.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True').replace('/content/angle_sync_joint_loop_v1',str(out/'worker'))
            cell.source=cell.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-joint-loop-v1',str(out/'results'))
            cell.source=cell.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-w-confirm-v1/runs/5ca70e5954cbfb467115',str(source))
            cell.source=cell.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-limited-loop-v1/runs/213593b3350ebe7b2756',str(previous))
    with tempfile.TemporaryDirectory() as temp:
        kernel=Path(temp)/'joint-qa';kernel.mkdir()
        (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Joint QA','language':'python'}))
        km=KernelManager(kernel_name='joint-qa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        NotebookClient(nb,km=km,timeout=1800,resources={'metadata':{'path':str(out)}}).execute()
    root=Path(json.loads((out/'results/latest_run.json').read_text())['root']);s=json.loads((root/'summary.json').read_text())
    assert s['mode']=='synthetic_engineering_only' and s['completed_joint_updates']==64 and not s['update_gaps']
    assert all(r['completed_output_images']==20 and r['precheck']['completed_cases']==80 for r in s['routes'])
    assert all(r['blind']['status']=='skipped_by_precheck' for r in s['routes'])
    assert s['source_integrity']['unchanged'] and all(p.read_bytes()==v for p,v in protected_inputs.items())
    assert all(p.read_bytes()==v for p,v in old.items())
    protected={p:p.read_bytes() for p in root.rglob('*') if p.is_file() and (p.suffix in ('.pt','.png') or p.name in ('readout.json','embedding.json','allocation.json'))}
    for stage in ('write','precheck','blind','report'):
        result=subprocess.run([sys.executable,str(out/'worker/run_joint.py'),stage,'--base',str(out/'results'),'--source',str(source),'--previous',str(previous),'--synthetic'],capture_output=True,text=True)
        assert result.returncode==0,result.stderr[-3000:]
    assert all(p.read_bytes()==v for p,v in protected.items())
    nbformat.validate(nb);nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
    x.a.atomic_json(out/'validation.json',{'scope':'CPU surrogate only, not scientific evidence','optimizer_updates':64,
        'output_image_files':40,'C0_conditions':160,'C1_expected_skip':True,'old_inputs_and_notebooks_unchanged':True,'resume_preserved_results':True})
    print('Run-all passed: 64 toy updates, 40 image files, 160 C0 conditions; C1 skip, source protection and resume passed.')
if __name__=='__main__':main()
