"""CPU-only reader engineering, real saved proposals for geometry arithmetic only."""
import copy, hashlib, inspect, json, shutil, sys, tempfile
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from build_notebook import HERE,REPO,NAME

def main():
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    worker=out/'worker';frozen=out/'frozen';driver=out/'driver'
    for p in (worker,frozen,driver):p.mkdir(exist_ok=True)
    nb=nbformat.read(REPO/'notebooks'/NAME,4)
    namespace={'ROOT':worker,'FROZEN_DRIVER':frozen,'DRIVER_ROOT':driver,'SOURCE':out/'source','BASE':out/'results'}
    exec('from pathlib import Path\nimport base64,zlib,json,hashlib\n'+nb.cells[4].source,namespace)
    sys.path.insert(0,str(driver));import run_joint as run
    run.setup(worker,frozen);j,c,w=run.j,run.c,run.w;w.torch.set_num_threads(2)
    assert len(run.run.cases())==30 and j.THRESHOLD==.027525536715984344
    assert list(inspect.signature(j.detect).parameters)==['rt','assets','rgb','proposals','archived_blind']
    def proposals(angle=46.,t=(137.,111.)):
        return [{'site':s,'channel':ch,'coarse_angle':ch,'observed_point':j.geo.move(j.geo.SITES[s],angle,t)} for s,ch in ((0,45),(1,47))]
    for angle in (45.,45.5,46.,47.):
        pp=proposals(angle);fit=j.pair_fit(pp);reverse=j.pair_fit(pp[::-1])
        assert fit['eligible'] and reverse['eligible']
        assert abs(fit['fit_pose']['angle']-angle)<1e-10 and abs(reverse['fit_pose']['angle']-angle)<1e-10
        assert max(abs(x-y) for x,y in zip(fit['fit_pose']['translation'],(137.,111.)))<1e-10
    same=proposals();same[1]['site']=0;assert j.pair_fit(same)['reason']=='same_original_site'
    wrong=proposals();wrong[1]['observed_point'][0]+=80;assert not j.pair_fit(wrong)['eligible']
    assert not j.pair_fit([])['eligible'] and not j.pair_fit(proposals(0))['eligible']
    try:j.pair_fit(proposals()+proposals()[:1])
    except ValueError:pass
    else:raise AssertionError('top2 exceeded')
    class FakeRuntime:
        calls=0
        def encode(self,rgb):self.calls+=1;return w.torch.zeros(1,16,64,64)
    class FakeAssets:
        reference_bank='ref';content_bank='content'
        def __init__(self):self.events=[]
        def scores(self,field,point,bank):
            self.events.append(bank)
            return w.torch.tensor([-.1,0.]) if bank=='ref' else w.torch.tensor([.2,0.])
    rt=FakeRuntime();assets=FakeAssets();rgb=w.torch.zeros(1,3,768,768)
    result=j.detect(rt,assets,rgb,proposals(),{'sentinel':'unused'})
    assert result['mode']=='joint_pair' and result['blind']['accepted']
    candidate=result['blind']['selected'];assert candidate['reference']['rank']==2
    assert len(candidate['reference_curve'])==81 and rt.calls==len([x for x in candidate['reference_curve'] if x['status']=='evaluated'])
    assert assets.events[-1]=='content' and assets.events.count('content')==1 and assets.events[:-1]==['ref']*rt.calls
    assert all(max(x['anchor_residuals_px'])<=4 and max(map(abs,x['channel_errors_deg']))<=2 for x in candidate['reference_curve'] if x['status']=='evaluated')
    audit=j.assess(result,{'markers':[{'site':0,'channel':45},{'site':1,'channel':47}]},46)
    # The deliberately different translation is detectable only by the evaluator.
    assert not audit['strict_full_chain']
    archived={'status':'ambiguous','accepted':False,'sentinel':'unchanged'}
    fallback=j.detect(None,None,None,same,archived);assert fallback['blind']==archived and fallback['blind'] is not archived
    # Real retained candidates: arithmetic only, no RGB/model and no tuning from scores.
    review=Path('/mnt/d/CodexData/artifacts/angle-sync-dual-closure-review-20261208/bee93951310360e03cd7')
    actual=[]
    for name in ('test03_45.5_result.json','test04_46_result.json','test04_47_result.json'):
        rec=json.loads((review/name).read_text());pp=rec['scan']['main']['proposals'];f=j.pair_fit(pp)
        actual.append({'case':rec['case_id'],'eligible':f['eligible'],'reason':f['reason'],'fit_angle':f.get('fit_pose',{}).get('angle')})
    assert [x['eligible'] for x in actual]==[False,True,True]
    # Reuse earlier CPU toy saved RGB/records; do not rerun its writer.
    previous=Path('/home/richar/.cache/angle-sync-dual-closure-qa-v2/results/runs/a029fd540ea3ab11e745')
    source=out/'source';source.mkdir(exist_ok=True)
    for name in ('run.json','summary.json','paired_readout.csv'):shutil.copyfile(previous/name,source/name)
    for name in ('images','readout'):shutil.copytree(previous/name,source/name,dirs_exist_ok=True)
    protected={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
    harness=out/'ENGINEERING_ONLY_harness.py'
    harness.write_text('import sys\nsys.path.insert(0,'+repr(str(driver))+')\nimport run_joint as run\noriginal=run.setup\n'+'''
def setup(worker,frozen):
    original(worker,frozen)
    run.j.CONFIG['angle_offsets']=[0.]
    run.j.CONFIG['translation_offsets_px']=[0.]
run.setup=setup
run.main()
''')
    nb.cells[1].source="print('CPU toy-only execution; no scientific result')"
    replacements={'/content/angle_sync_joint_geometry_frozen_worker':str(worker),'/content/angle_sync_joint_geometry_frozen_closure':str(frozen),
      '/content/angle_sync_joint_geometry_v1':str(driver),'/content/drive/MyDrive/CEG-WM/angle-sync-joint-geometry-v1':str(out/'results'),
      '/content/drive/MyDrive/CEG-WM/angle-sync-dual-closure-v1/runs/bee93951310360e03cd7':str(source)}
    for cell in nb.cells:
        if cell.cell_type!='code':continue
        for before,after in replacements.items():cell.source=cell.source.replace(before,after)
        cell.source=cell.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
    nb.cells[7].source=nb.cells[7].source.replace("DRIVER_ROOT/'run_joint.py'",repr(str(harness)))
    with tempfile.TemporaryDirectory() as tmp:
        k=Path(tmp)/'jointqa';k.mkdir();(k/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Joint CPU QA','language':'python'}))
        km=KernelManager(kernel_name='jointqa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp]))
        NotebookClient(nb,km=km,timeout=900,resources={'metadata':{'path':str(out)}}).execute()
    nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
    root=Path(json.loads((out/'results/latest_run.json').read_text())['root']);s=json.loads((root/'summary.json').read_text())
    assert s['completed_physical_conditions']==30 and s['completed_key_conditions']==60 and s['nulls']['planned']==50
    assert s['newly_generated_images']==s['optimization_updates']==0 and s['content_path_rows']==240
    assert s['source_unchanged'] and not run.pending(root)
    # Resume must not reload a model; inputs and completed result hashes remain unchanged.
    from types import SimpleNamespace
    args=SimpleNamespace(source=source,synthetic=True)
    run.execute(root,args)
    target=run.run.path(root,run.run.cases()[0]);raw=target.read_bytes();v=json.loads(raw)
    target.write_text(json.dumps({**v,'status':'failed','message':'engineering injected failure'}));run.report(root,args)
    s=json.loads((root/'summary.json').read_text());assert s['completed_key_conditions']==58 and s['content_path_rows']==240 and s['nulls']['planned']==50
    target.write_bytes(raw);target.write_text(json.dumps({**v,'status':'started_unresolved'}))
    assert len(run.pending(root))==1 and len(list((root/'interrupted_reads').glob('*/event.json')))==1
    target.write_bytes(raw);run.report(root,args)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in protected.items())
    # Embedded frozen drivers must be byte-identical to previous notebook payload.
    old=nbformat.read(REPO/'notebooks/CEG_WM_Dual45_47_Reference_Content_Loop_V1_Colab.ipynb',4)
    olddir=out/'old_frozen';olddir.mkdir(exist_ok=True)
    exec('from pathlib import Path\nimport base64,zlib,json,hashlib\n'+old.cells[4].source,{**namespace,'DRIVER_ROOT':olddir})
    for name in ('coexist.py','joint_closure.py','closure_reader.py','run_closure.py'):assert (olddir/name).read_bytes()==(frozen/name).read_bytes()
    result={'scope':'CPU engineering only, not new real-VAE readout','notebook_cells_executed':len(nb.cells),
        'physical_conditions':30,'key_conditions':60,'null_conditions':50,'content_path_rows':240,
        'new_images':0,'optimization_updates':0,'fixed_top2_and_truth_free_interface':True,
        'rigid_fit_and_order_invariance':True,'all81_constraint_branches_exercised':True,'content_only_after_reference_selection':True,
        'negative_reference_not_hard_gate':True,'frozen_source_and_driver_integrity':True,'resume_and_failure_denominators':True,
        'saved_real_proposal_geometry_only':actual,'real_model_or_GPU_executed':False,
        'full_notebook_substitutions':['previous CPU toy saved RGB/records','ToyRuntime encoder','one refinement offset; full81 branches separately checked']}
    (HERE/'engineering_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
