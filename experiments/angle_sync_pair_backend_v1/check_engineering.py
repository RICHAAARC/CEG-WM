"""Opt-in CPU synthetic-encoder validation; never scientific watermark evidence."""
import copy,json,sys,tempfile,subprocess,inspect
from pathlib import Path
import nbformat
from build_notebook import REPO,HERE,NAME

def main():
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    worker,frozen,driver=(out/name for name in ('worker','frozen','driver'))
    for path in (worker,frozen,driver):path.mkdir(exist_ok=True)
    nb=nbformat.read(REPO/'notebooks'/NAME,4);nbformat.validate(nb)
    for i,cell in enumerate(nb.cells):
        if cell.cell_type=='code':compile(cell.source,str(i),'exec')
    exec('import base64,zlib,json,hashlib\n'+nb.cells[4].source,dict(ROOT=worker,FROZEN_DRIVER=frozen,DRIVER_ROOT=driver,SOURCE=out/'unused',BASE=out/'results'))
    sys.path.insert(0,str(driver));import run_pair as run
    run.setup(worker,frozen);a,c,b,p,w=run.a,run.c,run.b,run.p,run.w
    assert len(run.cases())==70 and 2*len(run.cases())==140
    assert list(inspect.signature(p.detect).parameters)==['cache','key','proposals','archived_blind']
    # Real archived failures verify frozen decision replay and pair eligibility only (no model).
    archive=Path('/mnt/d/CodexData/artifacts/angle-sync-backend-path-review-20261212/records')
    real=[];newly_eligible=[]
    for file in sorted(archive.glob('*.json')):
        rec=a.read(file);real.append(rec)
        for key,det in rec['detections'].items():
            old=det['blind'];classes=b.r.old.pose_classes(old['candidates'])
            assert classes==old['classes']
            assert {mode:b.r.decide(old['candidates'],classes,mode) for mode in b.c.CONFIG['modes']}==old['decisions']
            fit=p.pair_fit(old['proposals'])
            if key=='main' and fit['eligible'] and not fit['old_eligible']:newly_eligible.append(rec['case_id'])
    assert len(real)==20
    expected={'test04/D/-9','test04/D/9','test04/score/-9','test04/score/9','test04/direction/-9'}
    assert expected.issubset(set(newly_eligible))
    sample=next(x for x in real if x['case_id']=='test04/D/-9')
    pp=sample['detections']['main']['blind']['proposals'];fit=p.pair_fit(pp)
    assert max(map(abs,fit['channel_errors_deg']))>2 and fit['eligible']
    class ReferenceOnly:
        rgb=w.torch.zeros(1,3,768,768)
        def __init__(self):self.calls=0
        def reference(self,pose,key):
            self.calls+=1
            return dict(margin=-abs(pose['angle']-fit['fit_pose']['angle']),rank=1)
        def content(self,*args):raise AssertionError('Content used to select pose')
    cache=ReferenceOnly();selected=p.refine(cache,'main',pp,fit)
    assert selected['pose'] and cache.calls>0
    assert max(map(abs,selected['channel_errors_deg']))>2
    assert len(selected['reference_curve'])==256
    assert all(-20<=row['pose']['angle']<=20 for row in selected['reference_curve'] if row['status']=='evaluated')
    bad=copy.deepcopy(pp);bad[1]['site']=bad[0]['site'];assert not p.pair_fit(bad)['eligible']
    bad=copy.deepcopy(pp);bad[1]['observed_point']=[10000,10000];assert not p.pair_fit(bad)['eligible']
    bad=copy.deepcopy(pp)
    for q in bad:q['observed_point']=b.r.geo.move(b.r.geo.SITES[q['site']],45,[128,128])
    assert p.pair_fit(bad)['reason']=='outside_public_angle_bounds'
    # Geometry/reference representative cannot be chosen using accepted content.
    pose=b.r.old.pose_record(0,[128,128]);cr=[dict(pose=pose,reference=dict(margin=.1)),dict(pose=copy.deepcopy(pose),reference=dict(margin=.2))]
    assert b.r.old.pose_classes(cr)==[dict(members=[0,1],representative=1)]
    def content_record(x,accepted):
        return dict(pose=b.r.old.pose_record(x,[128,128]),reference=dict(margin=.1),predicted_readable_copies=[1,2],
            copies={str(i):dict(accepted=accepted,credible_conflict=False) for i in (1,2)})
    cr=[content_record(0,True),content_record(10,True)]
    decision=b.r.decide(cr,b.r.old.pose_classes(cr),'nine')
    assert decision['status']=='ambiguous' and not decision['accepted']
    # All-cell real algorithm fixture; replace only environment, data and encoder.
    source=out/'source';source.mkdir(exist_ok=True);a.atomic_json(source/'run.json',dict(source=str(out/'unused')))
    qa_cases=[]
    for case_id in ('test04/D/-9','test04/score/9'):
        rec=next(x for x in real if x['case_id']==case_id)
        case={k:rec[k] for k in ('source','arm','angle','case_id')};qa_cases.append(case)
        image=source/'images'/case['source']/case['arm']/'image.png'
        w.torch.manual_seed(5);run.m.write_image(image,w.core.to_image(w.torch.rand(1,3,512,512)))
        a.atomic_json(source/'closure'/case_id/'result.json',rec)
        a.atomic_json(source/'capture'/case_id/'result.json',dict(status='completed',image_sha256=a.sha(image),
            scans={key:dict(proposals=det['blind']['proposals']) for key,det in rec['detections'].items()}))
    protected={str(path):a.sha(path) for path in source.rglob('*') if path.is_file()}
    harness=out/'harness.py'
    harness.write_text('import sys\nsys.path.insert(0,'+repr(str(driver))+')\nimport run_pair as run\noriginal=run.setup\n'+'''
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
    nb.cells[1].source="print('CPU synthetic encoder engineering only; two physical fixtures, not model results')"
    replacements={'/content/angle_sync_pair_backend_worker':str(worker),'/content/angle_sync_pair_backend_frozen':str(frozen),
        '/content/angle_sync_pair_backend_v1':str(driver),'/content/drive/MyDrive/CEG-WM/angle-sync-pair-backend-v1':str(out/'results'),
        '/content/drive/MyDrive/CEG-WM/angle-sync-objective-ablation-v1/runs/5a3e84a207681d29a358':str(source)}
    for cell in nb.cells:
        if cell.cell_type=='code':
            for before,after in replacements.items():cell.source=cell.source.replace(before,after)
            cell.source=cell.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
    nb.cells[7].source=nb.cells[7].source.replace("DRIVER_ROOT/'run_pair.py'",repr(str(harness)))
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager
    with tempfile.TemporaryDirectory() as temp:
        kernel=Path(temp)/'pairqa';kernel.mkdir();(kernel/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Pair CPU QA',language='python')))
        km=KernelManager(kernel_name='pairqa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        try:NotebookClient(nb,km=km,timeout=900,resources={'metadata':{'path':str(out)}}).execute()
        finally:nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
    root=Path(a.read(out/'results/latest_run.json')['root']);summary=a.read(root/'summary.json')
    assert summary['status']=='completed' and summary['completed_key_conditions']==4,summary
    assert summary['baseline_replay_decisions_equal'] and summary['fixed_top2_unchanged']
    cost=(root/'cost_history.jsonl').read_bytes()
    command=[sys.executable,str(harness),'run','--worker',str(worker),'--frozen',str(frozen),'--input',str(source),'--base',str(out/'results'),'--synthetic']
    subprocess.run(command,check=True,capture_output=True);assert (root/'cost_history.jsonl').read_bytes()==cost
    assert all(a.sha(Path(path))==sha for path,sha in protected.items())
    run.cases=lambda:qa_cases
    dest=root/'readout'/qa_cases[0]['case_id']/'result.json';saved=dest.read_bytes()
    a.atomic_json(dest,dict(status='failed',message='injected engineering failure'))
    run.report(root,None);failure=a.read(root/'summary.json')
    assert failure['planned_key_conditions']==4 and failure['completed_key_conditions']==2 and len(failure['missing_or_failed'])==2
    assert run.terminal(dest);dest.write_bytes(saved);run.report(root,None)
    evidence=dict(status='engineering_checks_passed',notebook_cells=len(nb.cells),all_cells_executed=True,
        synthetic_encoder=True,real_models_loaded=False,archived_failed_physical_records=20,archived_decisions_replayed=40,
        expected_five_pair_entries_now_eligible=True,label_gate_removed_at_entry_and_refinement=True,
        geometry_bounds_and_length_checks=True,reference_only_selection=True,multiple_passing_poses_ambiguous=True,
        complete_rerun_no_new_work=True,source_bytes_unchanged=True,failure_denominator_retained=True,
        scope='Engineering only. Real VAE/140-condition experiment not run.')
    a.atomic_json(out/'engineering_validation.json',evidence);print(json.dumps(evidence,indent=2))

if __name__=='__main__':main()
