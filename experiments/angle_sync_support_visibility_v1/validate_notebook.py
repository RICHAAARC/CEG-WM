"""Execute all notebook cells against existing synthetic RGB; no new images/models."""
import copy
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from build_notebook import HERE,REPO,NAME


def main():
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    worker,frozen,driver=(out/x for x in ('worker','frozen','driver'))
    for p in (worker,frozen,driver):p.mkdir(exist_ok=True)
    nb=nbformat.read(REPO/'notebooks'/NAME,4)
    exec('import base64,zlib,json,hashlib\n'+nb.cells[4].source,dict(ROOT=worker,FROZEN_DRIVER=frozen,DRIVER_ROOT=driver,SOURCE=out/'unused',BASE=out/'results'))
    sys.path.insert(0,str(driver));import run_support as run
    run.setup(worker,frozen);s,c,r=run.s,run.c,run.r
    torch=run.w.torch;torch.set_num_threads(2)
    evidence=Path('/mnt/d/CodexData/artifacts/angle-sync-nine-region-review-20261209/ed8e5de512aea702b3ab')
    real=json.loads((evidence/'test03_nine_crop_strong.json').read_text())
    origin=json.loads((evidence/'run.json').read_text())
    for name,sha in origin['code'].items():assert run.a.sha(frozen/name)==sha,name
    for key in ('main','wrong'):
        for route in ('direct','blind','oracle'):s.replay(real['detections'][key][route])
    old=real['detections']['main']['blind'];before=copy.deepcopy(old);new=s.prepare(old,*real['observed_size'])
    assert old==before and 6 not in old['candidates'][0]['predicted_readable_copies']
    assert 6 in new[0]['additional_slots']
    diagnostic=new[0]['support_visibility'][5]
    assert diagnostic['readable'] and diagnostic['clearance_px']>0
    # A VAE call must still supply the missing score; oracle scores are never copied.
    assert '6' not in new[0]['copies']
    assets=c.Assets('cpu')
    # All new slots filled with synthetic low evidence; slot6 toggles support/conflict.
    low=r.content_information(torch.tensor([0.]+[.001]*32),assets.copy_labels)
    high=r.content_information(torch.tensor([.1]+[0.]*32),assets.copy_labels)
    conflict=r.content_information(torch.tensor([0.,.1]+[0.]*31),assets.copy_labels)
    for rec in new:
        for slot in rec['additional_slots']:rec['copies'][str(slot)]=copy.deepcopy(low)
    new[0]['copies']['6']=high
    result=s.finish(old,new);assert result['decisions']['nine']['accepted']
    new[0]['copies']['6']=conflict
    result=s.finish(old,new);assert not result['decisions']['nine']['accepted']
    assert old==before
    # Exact whole-cell boundary, independent of content; no adjustable -8px band.
    pts=s.support_points(1);minx=min(x for x,y in pts)
    assert s.visibility(dict(angle=0,translation=[-minx,0]),768,768)[0]['readable']
    assert not s.visibility(dict(angle=0,translation=[-minx-.01,0]),768,768)[0]['readable']
    archived=Path('/home/richar/.cache/angle-sync-nine-region-qa-final/results/runs/26507fe7d7e4e8e94034')
    source=out/'synthetic_input'
    source.mkdir(exist_ok=True)
    for name in ('images','readout'):shutil.copytree(archived/name,source/name,dirs_exist_ok=True)
    fixture=json.loads((archived/'run.json').read_text())
    # Archived toy fixture predates the report-only run_nine fix. RGB/scores unchanged.
    fixture['code']={name:run.a.sha(frozen/name) for name in fixture['code']}
    (source/'run.json').write_text(json.dumps(fixture))
    # Synthetic boundary fixture exercises the new-encoding branch; no real RGB is used here.
    boundary_path=source/'readout/test03/nine/crop_strong/result.json'
    boundary=run.a.read(boundary_path);bd=boundary['detections']['main']['blind']
    bd['candidates'][0]['pose']=copy.deepcopy(real['detections']['main']['blind']['candidates'][0]['pose'])
    toy=run.m.ToyRuntime(run.w.f.configuration(),transformer=False)
    with run.w.loop.Image.open(source/'images/test03/nine/image.png') as im:rgb=run.w.core.from_image(im,toy.device)
    received=c.observed(rgb,boundary['attack']);pose=bd['candidates'][0]['pose']
    field=r.old.encode(toy,r.geo.rectify(received,pose['angle'],pose['translation']))
    r.visibility_before_content([bd['candidates'][0]],*boundary['observed_size'])
    bd['candidates'][0]['copies']=s.score_field(field,assets,bd['candidates'][0]['predicted_readable_copies'])
    bd['decisions']={mode:r.decide(bd['candidates'],bd['classes'],mode) for mode in c.CONFIG['modes']}
    toy.close();run.a.atomic_json(boundary_path,boundary)
    args=SimpleNamespace(worker=worker,frozen=frozen,source=source,base=out/'results',synthetic=True)
    protected=run.snapshot(args)
    nb.cells[1].source="print('CPU saved-RGB engineering only: ToyRuntime, no real model')"
    replacements={'/content/angle_sync_support_visibility_worker':str(worker),'/content/angle_sync_support_visibility_frozen':str(frozen),
        '/content/angle_sync_support_visibility_v1':str(driver),'/content/drive/MyDrive/CEG-WM/angle-sync-support-visibility-v1':str(out/'results'),
        '/content/drive/MyDrive/CEG-WM/angle-sync-nine-region-v1/runs/ed8e5de512aea702b3ab':str(source)}
    for cell in nb.cells:
        if cell.cell_type!='code':continue
        for before,after in replacements.items():cell.source=cell.source.replace(before,after)
        cell.source=cell.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
    with tempfile.TemporaryDirectory() as tmp:
        k=Path(tmp)/'supportqa';k.mkdir();(k/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Saved RGB CPU QA',language='python')))
        km=KernelManager(kernel_name='supportqa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp]))
        NotebookClient(nb,km=km,timeout=900,resources={'metadata':{'path':str(out)}}).execute()
    nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
    root=Path(json.loads((out/'results/latest_run.json').read_text())['root'])
    summary=run.a.read(root/'summary.json')
    assert summary['completed_paths']==384 and summary['completed_physical_conditions']==32
    assert all(v['planned']==v['completed']==96 for v in summary['null_comparison'].values())
    assert summary['newly_generated_images']==summary['optimization_updates']==0
    assert summary['new_view_encodes_recorded']>0
    assert protected==run.snapshot(args)
    # Full resume must not load a model. Partial read resumes use cached scores too.
    def forbidden(*args,**kwargs):raise AssertionError('Forbidden generation/search/model-on-resume')
    run.m.ToyRuntime=forbidden;run.r.scan_shared=forbidden;run.r.refine=forbidden;run.c.optimize=forbidden
    run.execute(root,args)
    target=next(run.output(root,x) for x in run.cases() if run.a.read(run.output(root,x))['view_cost'])
    original=target.read_bytes();rec=json.loads(original)
    run.a.atomic_json(target,{**rec,'status':'started_unresolved'})
    run.execute(root,args)
    assert run.a.read(target)['status']=='completed' and run.a.read(target)['this_attempt_vae_encodes']==0
    run.a.atomic_json(target,{**rec,'status':'failed','message':'injected engineering failure'})
    run.report(root,args);failed=run.a.read(root/'summary.json')
    assert failed['completed_paths']==372 and failed['planned_paths']==384 and len(failed['missing_or_failed'])==1
    run.execute(root,args);assert run.a.read(target)['status']=='failed'
    target.write_bytes(original);run.report(root,args)
    assert protected==run.snapshot(args)
    summary=run.a.read(root/'summary.json')
    result=dict(scope='CPU engineering and real archived-score replay only; no real VAE/model/GPU run',
        notebook_cells_executed=len(nb.cells),physical_conditions=32,key_mode_conditions=128,paths=384,null_per_path=96,
        completed_view_encodes_toy=summary['new_view_encodes_recorded'],source_unchanged=True,
        real_failure_slot6_support_clearance=diagnostic['clearance_px'],real_old_decisions_replayed=True,
        support_or_conflict_changes_decision_checked=True,pose_classes_scores_frozen=True,
        missing_failure_denominators_retained=True,resume_no_model_or_generation=True,
        newly_generated_images=0,optimization_updates=0,substitutions=['Previously saved synthetic RGB; one synthetic pose/score boundary fixture','ToyRuntime encoder','Copied toy input code manifest updated for report-only source fix; real source hashes checked separately'])
    (HERE/'engineering_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
