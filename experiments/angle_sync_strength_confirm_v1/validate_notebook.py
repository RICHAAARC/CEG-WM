"""Full 12-source / 192-update CPU notebook execution. No model, GPU or Drive access."""
import argparse,json,subprocess,sys,tempfile,hashlib
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output
    out.mkdir(parents=True,exist_ok=True)
    name='CEG_WM_AngleSync_048_Confirm12_Colab.ipynb'
    old={p:sha(p) for p in (REPO/'notebooks').glob('*AngleSync*.ipynb') if p.name!=name}
    nb=nbformat.read(REPO/'notebooks'/name,4)
    next(c for c in nb.cells if c.cell_type=='code').source="print('CPU substitute; no Google Drive or GPU accessed')"
    for c in nb.cells:
        if c.cell_type=='code':
            c.source=c.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
            c.source=c.source.replace('/content/angle_sync_strength_confirm_v1',str(out/'worker'))
            c.source=c.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-strength-confirm-v1',str(out/'results'))
    with tempfile.TemporaryDirectory() as temp:
        kernel=Path(temp)/'confirm-qa';kernel.mkdir()
        (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Confirmation CPU QA','language':'python'}))
        km=KernelManager(kernel_name='confirm-qa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        NotebookClient(nb,km=km,timeout=2400,resources={'metadata':{'path':str(out)}}).execute()
    nbformat.validate(nb);nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
    root=Path(json.loads((out/'results/latest_run.json').read_text())['root']);s=json.loads((root/'summary.json').read_text())
    assert s['mode']=='synthetic_engineering_only' and s['completed_source_caches']==12
    assert s['completed_new_updates']==192 and not s['update_gaps'] and s['completed_output_images']==60
    assert s['precheck']['completed_cases']==240 and s['precheck']['planned_cases']==240
    assert s['blind']['status'] in ('skipped_by_precheck','completed') and s['blind']['planned_cases']==240
    assert s['quality_review']['planned']==s['quality_review']['available']==60
    assert s['fine_angle_refinement_enabled'] is False and not s['automatic_expansion']
    assert all(sha(p)==value for p,value in old.items())
    protected={p:sha(p) for p in root.rglob('*') if p.is_file() and (p.suffix in ('.pt','.png') or p.name in ('readout.json','allocation.json','embedding.json','ratings.csv','private_review_mapping.json'))}
    for stage in ('prepare','write','precheck','blind','report'):
        result=subprocess.run([sys.executable,str(out/'worker/run_confirm.py'),stage,'--base',str(out/'results'),'--synthetic'],capture_output=True,text=True)
        assert result.returncode==0,result.stderr[-3000:]
    assert all(sha(p)==value for p,value in protected.items())
    result={'scope':'CPU engineering substitute only','new_source_caches':12,'optimizer_updates':192,'C0_conditions':240,
        'output_images':60,'review_items':60,'C1_status':s['blind']['status'],'resume_hashes_unchanged':True,
        'old_notebooks_unchanged':True,'fine_angle_refinement_enabled':False,'real_model_executed':False}
    (out/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
