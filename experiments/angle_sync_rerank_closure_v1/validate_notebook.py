"""Explicit CPU delivery checks, never scientific evidence."""
import copy,gzip,inspect,json,sys,tempfile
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
    sys.path.insert(0,str(driver));import run_rerank as run
    run.setup(worker,frozen);b,r,c=run.b,run.r,run.c;torch=run.w.torch;torch.set_num_threads(2)
    assert list(inspect.signature(b.detect).parameters)==['cache','key','proposals']
    assert len(run.cases())==78 and b.CONFIG['top2']==2 and c.THRESHOLD==0.027525536715984344
    # Real archived candidates: all156 original/new top2, no images or model calls.
    archive=Path('/mnt/d/CodexData/artifacts/angle-sync-nine-rerank-offline-20261209/adb2289e639c3f4b631a/inputs')
    expected=run.a.read(HERE/'expected_inputs.json');replayed=0
    for case in run.cases():
        folder=archive/case['case_id'];rec=run.a.read(folder/'result.json')
        banks=json.loads(gzip.decompress((folder/'candidates.json.gz').read_bytes()))
        for key in ('main','wrong'):
            assert b.reorder(banks[key],'margin')==rec['scans'][key]['proposals']
            assert run.s.digest(b.reorder(banks[key],'score'))==expected['new_top2'][case['case_id']+'/'+key]
            replayed+=1
    assets={'main':c.Assets('cpu'),'wrong':c.Assets('cpu',master=c.WRONG_MASTER)}
    torch.manual_seed(1210);rgb=torch.rand(1,3,768,768)
    rt=run.m.ToyRuntime(run.w.f.configuration(),transformer=False)
    pp=[]
    for marker in c.CONFIG['assignments'][0]['markers']:
        pp.append(dict(site=marker['site'],channel=marker['channel'],coarse_angle=marker['channel'],
            observed_point=r.geo.move(r.geo.SITES[marker['site']],46,(128,128)),marker_margin=.1,winner_score=.2,runner_score=.1))
    cache=b.ViewCache(rt,assets,rgb,out/'equivalence.json',dict(test='full-frozen-reference'),run.a.read,run.a.atomic_json)
    for props in ([pp[0]],pp):
        fit=r.pair_fit(props);fit=fit if fit['eligible'] else None
        original,_=r.refine(rt,assets['main'],rgb,props,fit)
        cached=b.refine(cache,'main',props,fit)
        assert original==cached,'Frozen reference curve/selection changed'
    route=b.detect(cache,'main',pp);cache.flush()
    for mode in c.CONFIG['modes']:assert route['decisions'][mode]==r.decide(route['candidates'],route['classes'],mode)
    restored=b.ViewCache(rt,assets,rgb,out/'equivalence.json',dict(test='full-frozen-reference'),run.a.read,run.a.atomic_json)
    def forbidden(*args,**kwargs):raise AssertionError('Forbidden model/front-end/write call')
    restored.field=forbidden
    assert b.detect(restored,'main',pp)==route
    assert restored.new_encodes==0
    rt.close()
    # Notebook control-path run: saved synthetic source, actual reader/visibility/
    # decisions, but reduced reference grid and ToyRuntime explicitly isolated.
    original_source=Path(json.loads(Path('/home/richar/.cache/angle-sync-nine-capture-qa-v1/results/latest_run.json').read_text())['root'])
    source=out/'synthetic_capture';source.mkdir(exist_ok=True)
    run.a.atomic_json(source/'run.json',run.a.read(original_source/'run.json'))
    # Explicit injected candidate fixture: exercises visible reference searches
    # in all312 paths; does not pretend the candidates were discovered in these RGBs.
    fixture=[]
    for i,marker in enumerate(c.CONFIG['assignments'][0]['markers']):
        fixture.append(dict(site=marker['site'],channel=marker['channel'],coarse_angle=marker['channel'],
            observed_point=r.geo.move(r.geo.SITES[marker['site']],46,(128,128)),marker_margin=.07-i*.01,
            winner_score=.2-i*.02,runner_score=.13-i*.01,scan_view_angle=0,sampling_phase=[0,0],
            marker_index=assets['main'].identity_index(marker['site'],marker['channel'])))
    fake={**fixture[0],'observed_point':[410,410],'marker_margin':.1,'winner_score':.12,'runner_score':.02}
    pool=[fake,*fixture]
    scans={key:dict(all_candidates=pool,proposals=b.reorder(dict(all_candidates=pool),'margin'),
        phase_counts=[dict(phase=list(p),valid_candidates=3 if i==0 else 0) for i,p in enumerate(run.cap.PHASES)],
        raw_candidate_count=3,observed_size=[768,768]) for key in ('main','wrong')}
    for case in run.cases():
        rec=run.a.read(original_source/'readout'/case['case_id']/'result.json')
        folder=source/'readout'/case['case_id'];folder.mkdir(parents=True,exist_ok=True)
        z=folder/'candidates.json.gz';z.write_bytes(gzip.compress(json.dumps(scans).encode()))
        rec.update(scans={key:{k:v for k,v in scan.items() if k!='all_candidates'} for key,scan in scans.items()},candidate_artifact_sha256=run.a.sha(z))
        run.a.atomic_json(folder/'result.json',rec)
    harness=out/'ENGINEERING_ONLY_harness.py'
    harness.write_text('import sys\nsys.path.insert(0,'+repr(str(driver))+')\nimport run_rerank as run\noriginal=run.setup\n'+'''
def setup(worker,frozen):
 original(worker,frozen)
 run.r.CONFIG.update(coarse_angles=[0.],coarse_xy=[0.],fine_angles=[0.],fine_xy=[0.])
 def forbidden(*args,**kwargs):raise AssertionError('Front-end or writer invoked')
 run.cap.scan=forbidden
 run.c.optimize=forbidden
 run.m.ToyRuntime.decode=forbidden
 run.m.ToyRuntime.tail=forbidden
run.setup=setup
run.main()
''')
    nb.cells[1].source="print('CPU engineering only: saved synthetic input, ToyRuntime, reduced reference grid; not a scientific run')"
    substitutions={'/content/angle_sync_rerank_closure_worker':str(worker),'/content/angle_sync_rerank_closure_frozen':str(frozen),
        '/content/angle_sync_rerank_closure_v1':str(driver),'/content/drive/MyDrive/CEG-WM/angle-sync-score-rank-closure-v1':str(out/'results'),
        '/content/drive/MyDrive/CEG-WM/angle-sync-nine-capture-v1/runs/adb2289e639c3f4b631a':str(source)}
    for cell in nb.cells:
        if cell.cell_type!='code':continue
        for before,after in substitutions.items():cell.source=cell.source.replace(before,after)
        cell.source=cell.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
    nb.cells[7].source=nb.cells[7].source.replace("DRIVER_ROOT/'run_rerank.py'",repr(str(harness)))
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'rerankqa';p.mkdir();(p/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Rerank CPU QA',language='python')))
        km=KernelManager(kernel_name='rerankqa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp]))
        NotebookClient(nb,km=km,timeout=900,resources={'metadata':{'path':str(out)}}).execute()
    nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
    root=Path(run.a.read(out/'results/latest_run.json')['root']);summary=run.a.read(root/'summary.json')
    assert summary['completed_backend_paths']==312 and summary['completed_paired_conditions']==156
    assert summary['committed_cached_backend_encodes']>0
    assert summary['null_planned']==130 and not summary['numerical_content_closure_gate_pass'] and not summary['numerical_strict_full_chain_gate_pass']
    assert summary['frontend_encodes']==summary['newly_generated_images']==summary['optimization_updates']==0
    args=SimpleNamespace(worker=worker,frozen=frozen,source=source,base=out/'results',synthetic=True)
    run.m.ToyRuntime=forbidden;run.execute(root,args) # completed resume must not load models
    target=run.record(root,run.cases()[0],'main','score');raw=target.read_bytes();row=run.a.read(target)
    run.a.atomic_json(target,dict(**{k:v for k,v in row.items() if k!='status'},status='failed'))
    run.report(root,args);bad=run.a.read(root/'summary.json')
    assert bad['planned_backend_paths']==312 and bad['completed_backend_paths']==311 and len(bad['missing_or_failed'])==1
    assert not run.todo(root) # failed path retained, no automatic retry
    run.a.atomic_json(target,dict(**{k:v for k,v in row.items() if k!='status'},status='started_unresolved'))
    assert len(run.todo(root))==1
    target.write_bytes(raw);run.report(root,args)
    result=dict(scope='CPU engineering only',real_saved_top2_replays=replayed,
        full_frozen_reference_curve_equal=['single','pair'],scalar_cache_resume_without_encoding=True,
        notebook_cells_executed=len(nb.cells),backend_paths=312,key_pairs=156,content_null_denominator=130,
        front_end_and_writer_forbidden=True,source_unchanged=run.unchanged(root),
        complete_resume_without_model=True,failed_and_interrupted_paths_retained=True,
        substitutions=['saved synthetic RGB with explicit injected candidate fixture for notebook execution','ToyRuntime','reduced reference grid for full312-path orchestration only'],
        real_model_executed=False,scientific_claim='none',visual_inspection='separate rendered QA figure')
    (HERE/'engineering_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
