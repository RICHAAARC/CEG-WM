"""Bounded CPU notebook execution; synthetic fixtures are not research evidence."""
import ast,base64,hashlib,json,sys,tempfile,zlib
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from build_notebook import REPO,NAME,HERE

def main():
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    worker=out/'worker';worker.mkdir(exist_ok=True);driver=out/'driver';driver.mkdir(exist_ok=True)
    nb=nbformat.read(REPO/'notebooks'/NAME,4)
    payload=next(n.value for n in ast.walk(ast.parse(nb.cells[4].source)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>20000)
    files=json.loads(zlib.decompress(base64.b64decode(payload)))
    for name,content in files.items():
        p=worker/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(content)
    sys.path.insert(0,str(worker));sys.path.insert(0,str(HERE))
    import run_two as run
    run.setup(worker);w=run.w;t=run.t
    # Rules distinguish reject, unique pass and ambiguity without geometry truth.
    def candidate(margin,rank=1,ref=.1):return {'status':'selected','content':{'rank':rank,'margin':margin},'reference':{'margin':ref}}
    assert t.decide([candidate(.2),candidate(.1)],.15)['selected_index']==0
    assert t.decide([candidate(.2),candidate(.2)],.15)['status']=='ambiguous'
    assert not t.decide([candidate(.15)],.15)['accepted']
    assert not t.decide([candidate(.2,2)],.15)['accepted']
    assert t.single_index([candidate(.01,ref=.2),candidate(.9,ref=.1)])[0]==0
    cr=[{'case_id':'x','status':'completed','split':'cal','detection':{'candidates':[candidate(.2),candidate(.4)]}}]
    assert t.calibrate(cr,['x'])['threshold']==.4
    try:t.calibrate(cr,['x','missing'])
    except ValueError:pass
    else:raise AssertionError('Missing CAL must block freeze')
    cal=out/'cal';diag=out/'diagnostic';cal.mkdir(exist_ok=True);diag.mkdir(exist_ok=True)
    selected_cal=[c for c in run.roster('cal') if c['source']=='cal01' and c['family']=='unmarked_main' and c['pose_id']=='zero_offcenter_crop']
    selected_diag=[c for c in run.roster('diagnostic') if c['source']=='test01' and c['arm']=='combined' and c['detector_key']=='main' and c['primary']]
    assert len(selected_cal)==len(selected_diag)==2
    w.a.atomic_json(cal/'run.json',{'sources':w.cal.sources(),'writer':w.prior.design()})
    w.a.atomic_json(cal/'frozen_acceptance.json',{'threshold':w.design()['threshold']})
    w.a.atomic_json(diag/'run.json',{'sources':w.sources(),'writer':w.prior.design()})
    w.a.atomic_json(diag/'summary.json',{'completed_conditions':720})
    import numpy as np
    from PIL import Image
    rng=np.random.default_rng(44);im=Image.fromarray(rng.integers(80,180,(512,512,3),dtype=np.uint8))
    for root,cases in ((cal,selected_cal),(diag,selected_diag)):
        for c in cases:
            p=w.prior.image_path(root,c['config'],c['source'],c['arm']);p.parent.mkdir(parents=True,exist_ok=True);im.save(p)
    w.b.write_csv(diag/'readout.csv',[{'case_id':c['case_id'],'status':'completed','calibrated_accept':False,'joint_pass':False,'content_margin':'','seconds':0,'vae_encodes':0} for c in selected_diag])
    protected={p:hashlib.sha256(p.read_bytes()).hexdigest() for root in (cal,diag) for p in root.rglob('*') if p.is_file()}
    harness=out/'ENGINEERING_ONLY_harness.py'
    harness.write_text('import sys\nsys.path.insert(0,'+repr(str(driver))+')\nimport run_two as r\nold_setup=r.setup\n'+'''
def setup(worker):
    old_setup(worker)
    original=r.roster
    def small(split):
        return [c for c in original(split) if (split=='cal' and c['source']=='cal01' and c['family']=='unmarked_main' and c['pose_id']=='zero_offcenter_crop') or (split=='diagnostic' and c['source']=='test01' and c['arm']=='combined' and c['detector_key']=='main' and c['primary'])]
    r.roster=small
    class FixedScan:
        def __init__(self,rt,assets):self.assets=assets
        def scan(self,rgb):
            p=[]
            for idx in (0,3):
                ident=self.assets.identities[idx];site=ident['site'];channel=ident['channel'] if self.assets.variant=='ABC' else 0
                p.append(dict(site=site,channel=channel,code_label=ident['channel'],marker_index=idx,observed_point=list(r.w.geo.SITES[site]),coarse_angle=channel,marker_margin=.2-idx*.01,scan_view_angle=0))
            return {'proposals':p,'raw_candidate_count':2,'cost':{'vae_encodes':0,'seconds':0}},[]
    r.w.ObjectiveScanner=FixedScan
    r.w.audit=lambda *args:dict(top1=False,top2=False,true_candidate_margin=None,highest_false_location_margin=None)
r.setup=setup
r.main()
''')
    nb.cells[1].source="print('CPU synthetic execution, no Drive/model/GPU')"
    replacements={'/content/angle_sync_confirm_resume_v1':str(worker),'/content/angle_sync_two_candidate_v1':str(driver),'/content/drive/MyDrive/CEG-WM/angle-sync-fixed-top2-v1':str(out/'results'),'/content/drive/MyDrive/CEG-WM/angle-sync-acceptance-cal-v1/runs/f29f630dc2d397b57f5f':str(cal),'/content/drive/MyDrive/CEG-WM/angle-sync-confirm-resume-v1/runs/11d258d9f4175b307e9f':str(diag)}
    for c in nb.cells:
        if c.cell_type!='code':continue
        for old,new in replacements.items():c.source=c.source.replace(old,new)
        c.source=c.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
    nb.cells[7].source=nb.cells[7].source.replace("DRIVER_ROOT/'run_two.py'",repr(str(harness)))
    with tempfile.TemporaryDirectory() as tmp:
        k=Path(tmp)/'top2qa';k.mkdir();(k/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'CPU top2 QA','language':'python'}))
        km=KernelManager(kernel_name='top2qa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp]))
        NotebookClient(nb,km=km,timeout=1200,resources={'metadata':{'path':str(out)}}).execute()
    nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
    root=Path(json.loads((out/'results/latest_run.json').read_text())['root'])
    s=json.loads((root/'summary.json').read_text());assert s['cal_completed']==2 and s['diagnostic_completed']==2 and s['source_unchanged']
    # Recovery must archive incomplete reads, never redo completed/failed ones.
    r0=run.roster;run.roster=lambda split:selected_cal if split=='cal' else selected_diag
    preserved={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'cal').rglob('result.json')}
    assert not run.pending(root,'cal')
    case=selected_cal[0];p=run.record_path(root,case);raw=p.read_bytes()
    p.write_text(json.dumps({**case,'status':'started_unresolved'}))
    assert len(run.pending(root,'cal'))==1
    archives=list((root/'interrupted_attempts').glob('*/result.json'));assert len(archives)==1
    p.write_bytes(raw);assert not run.pending(root,'cal')
    run.roster=r0
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==v for p,v in preserved.items())
    assert all(hashlib.sha256(p.read_bytes()).hexdigest()==v for p,v in protected.items())
    # New shared computation must reproduce original single selector on same RGB/proposals.
    import torch
    from readers import JointReferenceDetector
    from matched_assets import annotate_selected_identity
    torch.set_num_threads(2)
    rt=w.m.ToyRuntime(w.f.configuration(),transformer=False);assets=w.Assets(rt.device,'ABC',w.MASTER)
    rgb=w.core.from_image(im,rt.device)
    proposals=[{'site':0,'channel':-10,'code_label':-10,'marker_index':0,'observed_point':list(w.geo.SITES[0]),'coarse_angle':-10,'marker_margin':.2},
               {'site':1,'channel':10,'code_label':10,'marker_index':3,'observed_point':list(w.geo.SITES[1]),'coarse_angle':10,'marker_margin':.1}]
    original=JointReferenceDetector(rt,assets,(proposals,2)).detect(rgb);annotate_selected_identity(original)
    fresh=t.detect(rt,assets,rgb,{'proposals':proposals,'raw_candidate_count':2,'cost':{'seconds':0,'vae_encodes':0}})['baseline']
    assert all(original[k]==fresh[k] for k in ('status','pose','reference','content','content_accept'));rt.close()
    result={'scope':'bounded CPU ToyRuntime; fixed synthetic scanner, no model/GPU/scientific evidence','notebook_cells_executed':len(nb.cells),
      'cal_conditions':2,'diagnostic_conditions':2,'original_single_selector_exact_replay':True,
      'unique_reject_ambiguity_and_strict_threshold_checked':True,'incomplete_cal_blocks_freeze':True,
      'inputs_unchanged':True,'resume_archive_and_completed_preservation':True,'new_generation_or_optimization':False}
    (HERE/'engineering_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
