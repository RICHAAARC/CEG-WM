"""CPU-only delivery QA: frozen-scan equivalence and all notebook control paths."""
import copy,inspect,json,sys,tempfile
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
    sys.path.insert(0,str(driver));import run_capture as run
    run.setup(worker,frozen);cap,c,r=run.cap,run.c,run.r;torch=run.w.torch;torch.set_num_threads(2)
    assert len(cap.ANGLES)==13 and 45.5 in cap.ANGLES and len(run.cases())==78
    assert list(inspect.signature(cap.scan).parameters)==['rt','rgb','assets_by_key']
    assert len(cap.PHASES)==16 and cap.CONFIG['topk']==2
    assert len(cap.support_geometry())==13
    real=json.loads(Path('/mnt/d/CodexData/artifacts/angle-sync-nine-region-review-20261209/ed8e5de512aea702b3ab/run.json').read_text())
    for n,h in {**real['code'],**real['frozen_code']}.items():assert run.a.sha(frozen/n)==h,n
    assets={'main':c.Assets('cpu'),'wrong':c.Assets('cpu',master=c.WRONG_MASTER)}
    assert all(len(x.identities)==4 and x.marker_bank.carriers.shape[0]==36 for x in assets.values())
    torch.manual_seed(20261209);rgb=torch.rand(1,3,256,256)
    rt=run.m.ToyRuntime(run.w.f.configuration(),transformer=False)
    meter=c.CountedRuntime(rt);old,cost=r.scan_shared(meter,rgb,assets);assert meter.counts['encode']==16
    meter=c.CountedRuntime(rt);new,lattices,cost=cap.scan(meter,rgb,assets);assert meter.counts['encode']==16
    for key in assets:
        for field in ('all_candidates','proposals','phase_counts','raw_candidate_count','observed_size'):assert new[key][field]==old[key][field],(key,field)
        assert len(lattices[key])==16
        assert all(x['scan_view_angle']==0 for x in new[key]['all_candidates'])
    rt.close()
    # Two true identities may be captured together; stronger false candidates
    # truncate the true one without letting the post-hoc audit rescue it.
    assignment=c.CONFIG['assignments'][0];aa=assets['main'];good=[]
    for i,marker in enumerate(assignment['markers']):
        good.append(dict(site=marker['site'],channel=marker['channel'],marker_index=aa.identity_index(marker['site'],marker['channel']),
            observed_point=cap.geo.move(cap.geo.SITES[marker['site']],46,(128,128)),coarse_angle=marker['channel'],
            scan_view_angle=0,marker_margin=.2-i*.01,winner_score=.3-i*.01,runner_score=.1,sampling_phase=[0,0]))
    scan=dict(all_candidates=good,proposals=good)
    audit=cap.audit(scan,[],assignment,46,aa,True);assert audit['both_captured']
    assert not cap.audit(scan,[],assignment,46,aa,False)['any_captured']
    false={**good[0],'observed_point':[600,600],'marker_margin':.4,'winner_score':.5}
    scan=dict(all_candidates=[false,*good],proposals=[false,good[0]])
    audit=cap.audit(scan,[],assignment,46,aa,True)
    assert audit['any_captured'] and not audit['both_captured'] and audit['channels'][1]['first_correct_raw_rank']==3
    assert audit['channels'][1]['failure_stage']=='candidate_not_top2' and audit['channels'][0]['margin_gap']<0
    scores=cap.np.zeros((10000,36),dtype='float32');scores[:,aa.identity_index(0,45)]=.1
    audit=cap.audit(dict(all_candidates=[],proposals=[]),[dict(phase=[0,0],rows=100,cols=100,scores=scores)],assignment,46,aa,True)
    assert not audit['any_captured'] and audit['channels'][0]['true_margin'] is None
    assert audit['channels'][0]['best_nearest_phase_diagnostic']['target_margin']>0
    runs=cap.sampled_runs({a:a!=45.5 for a in cap.ANGLES})
    assert len(runs)==2 and runs[0]['end']==45.25 and runs[1]['start']==45.75
    assert runs[0]['left_censored'] and runs[1]['right_censored']
    source=Path('/home/richar/.cache/angle-sync-support-visibility-qa-v2/synthetic_input')
    args=SimpleNamespace(worker=worker,frozen=frozen,source=source,base=out/'results',synthetic=True)
    protected={p:run.a.sha(p) for p in source.rglob('*') if p.is_file()}
    # Execute all78 conditions with the actual scan/audit/report implementation.
    # Only VAE is replaced: its spatial extent is reduced for lightweight CPU QA.
    harness=out/'ENGINEERING_ONLY_harness.py'
    harness.write_text('import sys\nsys.path.insert(0,'+repr(str(driver))+')\nimport run_capture as run\noriginal=run.setup\n'+'''
def setup(worker,frozen):
 original(worker,frozen)
 encode=run.m.ToyRuntime.encode
 def small_encode(self,rgb):return encode(self,rgb[...,:192,:192])
 run.m.ToyRuntime.encode=small_encode
 def forbidden(*args,**kwargs):raise AssertionError('Backend/write path invoked')
 run.m.ToyRuntime.decode=forbidden
 run.m.ToyRuntime.tail=forbidden
 run.c.optimize=forbidden
 run.r.refine=forbidden
 run.r.truth_read=forbidden
run.setup=setup
run.main()
''')
    nb.cells[1].source="print('CPU engineering only; saved synthetic RGB, reduced-extent ToyRuntime encoder')"
    substitutions={'/content/angle_sync_nine_capture_worker':str(worker),'/content/angle_sync_nine_capture_frozen':str(frozen),
        '/content/angle_sync_nine_capture_v1':str(driver),'/content/drive/MyDrive/CEG-WM/angle-sync-nine-capture-v1':str(out/'results'),
        '/content/drive/MyDrive/CEG-WM/angle-sync-nine-region-v1/runs/ed8e5de512aea702b3ab':str(source)}
    for cell in nb.cells:
        if cell.cell_type!='code':continue
        for before,after in substitutions.items():cell.source=cell.source.replace(before,after)
        cell.source=cell.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
    nb.cells[7].source=nb.cells[7].source.replace("DRIVER_ROOT/'run_capture.py'",repr(str(harness)))
    with tempfile.TemporaryDirectory() as tmp:
        k=Path(tmp)/'ninecaptureqa';k.mkdir();(k/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Nine capture CPU QA',language='python')))
        km=KernelManager(kernel_name='ninecaptureqa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp]))
        NotebookClient(nb,km=km,timeout=900,resources={'metadata':{'path':str(out)}}).execute()
    nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
    root=Path(json.loads((out/'results/latest_run.json').read_text())['root']);summary=run.a.read(root/'summary.json')
    assert summary['completed_conditions']==78 and summary['completed_key_conditions']==156 and summary['channel_rows']==312
    assert summary['completed_scan_vae_encodes']==1248 and not summary['backend_executed']
    assert summary['newly_generated_images']==summary['optimization_updates']==0
    assert len(summary['curves']['nine']['test03']['any_top2_points'])==0 # QA must not masquerade as capture success.
    assert all(run.a.sha(p)==h for p,h in protected.items())
    def forbidden(*args,**kwargs):raise AssertionError('Complete resume must not load a model')
    run.m.ToyRuntime=forbidden;run.execute(root,args)
    target=run.path(root,run.cases()[0]);raw=target.read_bytes();row=json.loads(raw)
    run.a.atomic_json(target,{**row,'status':'failed','message':'injected engineering failure'})
    run.report(root,args);summary=run.a.read(root/'summary.json')
    assert summary['planned_conditions']==78 and summary['completed_conditions']==77 and summary['channel_rows']==312
    assert len(summary['missing_or_failed'])==1 and not run.pending(root)
    run.a.atomic_json(target,{**row,'status':'started_unresolved'});assert len(run.pending(root))==1
    target.write_bytes(raw);run.report(root,args)
    assert all(run.a.sha(p)==h for p,h in protected.items())
    result=dict(scope='CPU engineering only, no real model or new image',notebook_cells_executed=len(nb.cells),
        physical_conditions=78,key_conditions=156,channel_rows=312,encoder_calls_toy=1248,
        frozen_scanner_equivalence='exact marker candidates/top2/phase counts on256px toy RGB, full16 phases and both36-template banks',
        interface_no_truth=True,truth_diagnostics_cannot_rescue_top2=True,two_correct_markers_not_ambiguous=True,
        missing_points_break_intervals=True,failed_and_interrupted_reads_retained=True,resume_complete_without_model=True,
        source_unchanged=True,no_backend_writer_or_decoder_called=True,
        substitutions=['saved synthetic RGB','ToyRuntime','reduced192px encoder input only for78-condition notebook execution; independent256px scanner equality uses full spatial input'],
        quality='no new image quality claim; rendered diagnostic figure visually inspected separately')
    (HERE/'engineering_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
