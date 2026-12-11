"""Explicit CPU-only validation; synthetic pixels/encoder, no model weights."""
import json,gzip,sys,hashlib,tempfile,subprocess
from pathlib import Path
import nbformat
from build_notebook import REPO,NAME,HERE

def main():
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    worker,frozen,driver=(out/n for n in ('worker','frozen','driver'))
    for path in (worker,frozen,driver):path.mkdir(exist_ok=True)
    nb=nbformat.read(REPO/'notebooks'/NAME,4);nbformat.validate(nb)
    for i,cell in enumerate(nb.cells):
        if cell.cell_type=='code':compile(cell.source,str(i),'exec')
    exec('import base64,zlib,json,hashlib\n'+nb.cells[4].source,dict(ROOT=worker,FROZEN_DRIVER=frozen,DRIVER_ROOT=driver,SOURCE=out/'source',BASE=out/'results'))
    sys.path.insert(0,str(driver));import run_path as run
    run.setup(worker,frozen);a,c,r,p,w,m=run.a,run.c,run.r,run.p,run.w,run.m
    assert len(run.cases())==630 and len(p.VARIANTS)==7
    expected=json.loads((REPO/'experiments/angle_sync_objective_ablation_v1/baseline_expected.json').read_text())['run']
    assert a.sha(driver/'reader21.py')==expected['code']['reader21.py']
    # Exercise exact real scanning/statistics on a deterministic synthetic encoder.
    class Encoder:
        device='cpu';dtype=w.torch.float32
        def encode(self,x):
            base=w.torch.nn.functional.avg_pool2d(x,8)
            return w.torch.cat([base,base,base,base,base,base[:,:1]],1)
        def close(self):pass
    rt=Encoder();banks=run.base.bank_for_case(rt,dict(arm='D'))
    w.torch.manual_seed(101);rgb=w.torch.rand(1,3,512,512)
    received=c.observed(rgb,0);scans,lattices,cost=r.scan_shared(rt,received,banks)
    single,sl=p.scan_single(rt,received,banks,32);plain,ul=p.scan_single(rt,received,banks,0)
    for key in banks:
        archived=p.select(scans[key],phase=(0,0))
        assert single[key]['all_candidates']==archived['all_candidates']
        assert single[key]['proposals']==archived['proposals']
        # Exact common lattice positions, despite input padding difference.
        assert sl[key]['cols']==ul[key]['cols']+8
        oldaudit=r.audit(scans[key],lattices[key],0,True,'test03')
        local=p.local_diagnostics(sl[key],0,'test03');oldlocal=p.archived_local(oldaudit,(0,0))
        assert local==oldlocal
        assert p.replay(single[key],archived,local,oldlocal)['max_score_error']==0
    # Truth is absent from the scanner; adding audit calls must not change proposals.
    before=json.dumps(scans)
    p.summarize(scans['main'],0,True,'test03',p.archived_local(oldaudit))
    assert before==json.dumps(scans)
    # All-cell fixture uses actual scan records but only two declared QA conditions.
    source=out/'source';source.mkdir(exist_ok=True)
    a.atomic_json(source/'run.json',dict(source=str(out/'unused_cache')))
    qa_cases=[dict(source=s,arm='D',angle=0.,case_id=f'{s}/D/0') for s in c.SOURCES]
    for case in qa_cases:
        image=source/'images'/case['source']/'D'/'image.png';m.write_image(image,w.core.to_image(rgb))
        cap=source/'capture'/case['case_id']/'result.json';cap.parent.mkdir(parents=True,exist_ok=True)
        cp=cap.with_name('candidates.json.gz');cp.write_bytes(gzip.compress(json.dumps(scans).encode()))
        a.atomic_json(cap,dict(status='completed',image_sha256=a.sha(image),candidates_sha256=a.sha(cp),
            scans={key:{k:v for k,v in scan.items() if k!='all_candidates'} for key,scan in scans.items()},
            audits={key:r.audit(scans[key],lattices[key],0,key=='main',case['source']) for key in banks}))
    protected={str(path):a.sha(path) for path in source.rglob('*') if path.is_file()}
    harness=out/'harness.py'
    harness.write_text('import sys\nsys.path.insert(0,'+repr(str(driver))+')\nimport run_path as run\noriginal=run.setup\n'+'''
def setup(worker,frozen):
 original(worker,frozen)
 class Encoder:
  device='cpu';dtype=run.w.torch.float32
  def encode(self,x):
   base=run.w.torch.nn.functional.avg_pool2d(x,8)
   return run.w.torch.cat([base,base,base,base,base,base[:,:1]],1)
  def close(self):pass
 run.m.ToyRuntime=lambda *a,**k:Encoder()
run.setup=setup
run.cases=lambda: '''+repr(qa_cases)+'''\nrun.main()\n''')
    # Execute every Notebook cell through a notebook kernel; only environment/model/data are QA substitutes.
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    nb.cells[1].source="print('CPU ENGINEERING ONLY; two-case synthetic encoder fixture, not scientific results')"
    replacements={'/content/angle_sync_read_path_worker':str(worker),'/content/angle_sync_read_path_frozen':str(frozen),
        '/content/angle_sync_read_path_v1':str(driver),'/content/drive/MyDrive/CEG-WM/angle-sync-read-path-v1':str(out/'results'),
        '/content/drive/MyDrive/CEG-WM/angle-sync-objective-ablation-v1/runs/5a3e84a207681d29a358':str(source)}
    for cell in nb.cells:
        if cell.cell_type=='code':
            for before,after in replacements.items():cell.source=cell.source.replace(before,after)
            cell.source=cell.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
    nb.cells[7].source=nb.cells[7].source.replace("DRIVER_ROOT/'run_path.py'",repr(str(harness)))
    with tempfile.TemporaryDirectory() as tmp:
        k=Path(tmp)/'pathqa';k.mkdir();(k/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Path CPU QA',language='python')))
        km=KernelManager(kernel_name='pathqa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp]))
        try:NotebookClient(nb,km=km,timeout=600,resources={'metadata':{'path':str(out)}}).execute()
        finally:nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
    root=Path(a.read(out/'results/latest_run.json')['root']);summary=a.read(root/'summary.json')
    assert summary['status']=='completed' and summary['completed_physical']==2 and summary['new_encodes']==4,summary
    assert summary['reported_variant_rows']==28 and summary['replay_top2_equal']==4
    # Completed rerun performs no new model work and repeated inspect preserves inputs.
    cmd=[sys.executable,str(harness),'run','--worker',str(worker),'--frozen',str(frozen),'--input',str(source),'--base',str(out/'results'),'--synthetic']
    saved=(root/'cost_history.jsonl').read_bytes();subprocess.run(cmd,check=True,capture_output=True)
    assert (root/'cost_history.jsonl').read_bytes()==saved
    assert all(a.sha(Path(path))==sha for path,sha in protected.items())
    # Missing and terminal failures remain in every variant/channel denominator.
    run.cases=lambda:qa_cases
    failed=root/'readout'/qa_cases[0]['case_id']/'result.json';backup=failed.read_bytes()
    a.atomic_json(failed,dict(status='failed',message='ENGINEERING injected failure'))
    run.report(root,None);failed_summary=a.read(root/'summary.json')
    assert failed_summary['completed_physical']==1 and failed_summary['reported_variant_rows']==28
    failed.write_bytes(backup);run.report(root,None)
    result=dict(status='passed',scope='CPU engineering only; synthetic encoder/images, two-case all-cell execution',
        actual_planned_physical=630,actual_planned_encodes=1260,notebook_cells=len(nb.cells),
        exact_pad_phase0_scanner_replay=True,exact_coordinate_nearest_phase_replay=True,
        fixed_denominator_failure=True,completed_resume_no_model_calls=True,source_unchanged=True)
    a.atomic_json(out/'checks.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
