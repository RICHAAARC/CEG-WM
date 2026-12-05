"""CPU-only bounded disconnect/resume execution of every notebook cell."""
import argparse,ast,base64,hashlib,json,shutil,subprocess,sys,tempfile,zlib
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_MatchedSpatial_Calibrated12_Resume_V1_Colab.ipynb'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--fixture',type=Path,required=True);args=ap.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True);worker=out/'worker';source=out/'interrupted_source';source.mkdir(exist_ok=True)
    cal=out/'cal';cal.mkdir(exist_ok=True)
    old={p:sha(p) for p in (REPO/'notebooks').glob('*.ipynb') if p.name!=NAME}
    nb=nbformat.read(REPO/'notebooks'/NAME,4)
    encoded=next(n.value for n in ast.walk(ast.parse(nb.cells[4].source)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    for name,value in json.loads(zlib.decompress(base64.b64decode(encoded))).items():
        p=worker/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value)
    sys.path.insert(0,str(worker));import run_resume as r
    import torch
    torch.set_num_threads(2)
    fixture=Path(json.loads((args.fixture/'results/latest_run.json').read_text())['root'])
    shutil.copyfile(fixture/'run.json',source/'run.json')
    for name in ('sources','AB_local'):
        shutil.copytree(fixture/name,source/name,dirs_exist_ok=True)
    shutil.copytree(fixture/'optimization/AB_local',source/'optimization/AB_local',dirs_exist_ok=True)
    dest=source/'optimization/ABC_spatial/test01';dest.mkdir(parents=True,exist_ok=True)
    rt=r.m.ToyRuntime(r.w.f.configuration(),transformer=True)
    reserve=r.sw.m.reserve
    def interrupted_reserve(path,limit):
        step=reserve(path,limit)
        if step==3:raise RuntimeError('ENGINEERING simulated hard disconnect at fourth reservation')
        return step
    try:
        r.sw.m.reserve=interrupted_reserve
        try:r.ORIGINAL_OPTIMIZE(rt,r.m.load_tensor(source/'sources/test01/cache.pt'),r.w.Assets(rt.device,'ABC',training=True),r.w.assignments()[0],'spatial',r.w.prior.design(),dest)
        except RuntimeError as e:assert 'ENGINEERING simulated' in str(e)
    finally:r.sw.m.reserve=reserve;rt.close()
    # Hard termination does not execute finally; remove only this disposable fixture summary.
    (dest/'optimization.json').unlink()
    checkpoint=r.m.load_tensor(dest/'checkpoint.pt')
    assert checkpoint['completed']==[0,1,2] and r.a.read(dest/'attempts.json')['reserved']==4
    protected={p:sha(p) for p in source.rglob('*') if p.is_file()}
    harness=out/'ENGINEERING_BOUNDED.py'
    harness.write_text('import sys\nsys.path.insert(0,'+repr(str(worker))+')\n'+'''
import run_resume as r
original_write,original_read=r.w.write,r.w.read
def bounded_write(*args):
    old=r.w.assignments
    try:
        r.w.assignments=lambda:old()[:1]
        return original_write(*args)
    finally:r.w.assignments=old
def bounded_read(*args):
    old=r.w.cases
    selected=[c for c in old() if c[1]['source']=='test01' and c[3]['angle']==10]
    try:
        r.w.cases=lambda:selected
        return original_read(*args)
    finally:r.w.cases=old
r.w.write,r.w.read=bounded_write,bounded_read
r.main()
''')
    nb.cells[1].source="print('CPU simulated disconnect: restore 3 commits, one lost reservation; no model/GPU')"
    for c in nb.cells:
        if c.cell_type!='code':continue
        c.source=c.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
        c.source=c.source.replace('/content/angle_sync_confirm_resume_v1',str(worker))
        c.source=c.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-confirm-resume-v1',str(out/'results'))
        c.source=c.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-calibrated-confirm-v1/runs/36525b7a5b461ec1a827',str(source))
        c.source=c.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-acceptance-cal-v1/runs/f29f630dc2d397b57f5f',str(cal))
    nb.cells[3].source+='\nproduction_command=run_command\ndef run_command(command,log=None,env=None):\n    command=list(command)\n    if len(command)>2 and str(command[1]).endswith("run_resume.py") and command[2] in ("write","read"):command[1]='+repr(str(harness))+'\n    return production_command(command,log,env)\n'
    # Deliberate bounded QA: permit twenty reads despite the retained 720 denominator.
    nb.cells[7].source=nb.cells[7].source.replace("if stage=='read' and STAGE_RESULTS.get('write')!='completed':","if False:")
    with tempfile.TemporaryDirectory() as temp:
        k=Path(temp)/'resume-qa';k.mkdir();(k/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'CPU resume QA','language':'python'}))
        km=KernelManager(kernel_name='resume-qa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        NotebookClient(nb,km=km,timeout=3600,resources={'metadata':{'path':str(out)}}).execute()
    nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
    root=Path(json.loads((out/'results/latest_run.json').read_text())['root']);s=r.a.read(root/'summary.json')
    assert s['completed_updates']==32 and s['completed_conditions']==20 and s['abandoned_attempts']==1
    assert s['source_unchanged'] and s['frozen_threshold']==r.w.design()['threshold']
    resumed=r.a.read(root/'optimization/ABC_spatial/test01/optimization.json')
    assert resumed['completed_updates']==16 and resumed['total_attempts_including_abandoned']==17
    assert r.m.load_tensor(root/'optimization/ABC_spatial/test01/checkpoint.pt')['completed']==list(range(16))
    assert not s['route_gates']['ABC_spatial']['equal_original_total_compute_budget']
    immutable={p:sha(p) for d in ('sources','AB_local','ABC_spatial','optimization','readout') for p in (root/d).rglob('*') if p.is_file()}
    for stage in ('restore','write','read','report'):
        script=harness if stage in ('write','read') else worker/'run_resume.py'
        done=subprocess.run([sys.executable,str(script),stage,'--base',str(out/'results'),'--source',str(source),'--calibration',str(cal),'--synthetic'],capture_output=True,text=True)
        assert done.returncode==0,done.stderr[-3000:]
    assert all(sha(p)==h for p,h in protected.items()) and all(sha(p)==h for p,h in old.items())
    assert all(sha(p)==h for p,h in immutable.items())
    assert not [o for c in nb.cells if c.cell_type=='code' for o in c.outputs if o.output_type=='error']
    result={'scope':'CPU ToyRuntime only; no real model/GPU','notebook_cells_executed':len(nb.cells),
        'copied_committed_steps':3,'copied_reserved_steps':4,'new_updates_in_resumed_unit':13,
        'final_committed_steps':16,'total_attempts_with_interruption':17,'bounded_reads':20,
        'full_read_denominator':720,'all_original_files_unchanged':True,'repeat_resume_files_unchanged':len(immutable),
        'old_notebooks_unchanged':True,'no_generation_invoked':True}
    (out/'validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
