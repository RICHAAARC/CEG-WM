"""CPU-only engineering; no real-model claim or threshold calibration."""
import ast,base64,csv,hashlib,json,sys,tempfile,zlib,inspect
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from build_notebook import HERE,REPO,NAME

def main():
 out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True);worker=out/'worker';worker.mkdir(exist_ok=True);driver=out/'driver';driver.mkdir(exist_ok=True)
 nb=nbformat.read(REPO/'notebooks'/NAME,4)
 payload=next(n.value for n in ast.walk(ast.parse(nb.cells[4].source)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>20000)
 for name,value in json.loads(zlib.decompress(base64.b64decode(payload))).items():
  p=worker/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value)
 sys.path.insert(0,str(worker));sys.path.insert(0,str(HERE))
 import run_closure as run
 run.setup(worker);w,c,r=run.w,run.c,run.r;torch=w.torch;torch.set_num_threads(2)
 assets=c.Assets('cpu');train=c.Assets('cpu',True);wrong=c.Assets('cpu',master=c.WRONG_MASTER)
 assert assets.keys==train.keys and assets.keys!=wrong.keys and assets.reference_bank.carriers.shape[0]==33 and train.reference_bank.carriers.shape[0]==9
 assert c.THRESHOLD==0.027525536715984344 and len(run.cases())==30 and len({x['case_id'] for x in run.cases()})==30
 assert len(c.support_geometry())==15 and all(x['support_inside'] for x in c.support_geometry())
 torch.manual_seed(17);z=torch.randn(1,16,64,64)*.2
 for dtype in (torch.float32,torch.bfloat16):
  for assignment in c.CONFIG['assignments']:
   for arm in ('combined','no_content'):
    params=c.initial_parameters(assets,assignment,arm).requires_grad_();field,budget=c.make_field(params,z.to(dtype),assignment,arm)
    assert budget['relative_l2_union']<=.04800005 and budget['union_latent_pixels']==1600
    assert all(abs(budget['group_energy_shares'][k]-v)<.02 for k,v in [('marker45',.25),('marker47',.25),('origin',.5)])
    mask=c.union_mask(z).expand_as(z);assert torch.equal(field[~mask],z.to(dtype)[~mask])
    field.float().square().sum().backward();assert params.grad is not None and torch.isfinite(params.grad).all()
 # Geometry uses both original coordinates and observed position, including translation.
 for angle in (0,45,45.5,46,47):
  t=[137.,111.];point=c.geo.move(c.geo.SITES[1],angle,t);recovered=c.geo.translation_from_anchor(point,c.geo.SITES[1],angle)
  assert max(abs(recovered[i]-t[i]) for i in range(2))<1e-9
 assert list(inspect.signature(r.blind).parameters)==['rt','assets','rgb','scan']
 assert list(inspect.signature(r.direct).parameters)==['rt','assets','rgb','seed']
 # Equivalent true markers collapse before content; distinct positive poses stay ambiguous.
 def candidate(angle,t,ref,accepted):return {'pose':r.pose_record(angle,t),'reference':{'margin':ref},'accepted':accepted}
 cs=[candidate(45,[128,128],.1,True),candidate(45.1,[128,128],.2,True)]
 cl=r.pose_classes(cs);assert len(cl)==1 and cl[0]['representative']==1 and r.decide(cs,cl)['accepted']
 cs[1]['pose']=r.pose_record(47,[128,128]);cl=r.pose_classes(cs);assert len(cl)==2 and r.decide(cs,cl)['status']=='ambiguous'
 cs[1]['accepted']=False;assert r.decide(cs,cl)['selected_index']==0
 cs[0]['accepted']=False;assert r.decide(cs,cl)['status']=='rejected'
 assert not r.accept({'content':{'rank':1,'margin':c.THRESHOLD}},c.THRESHOLD)
 # All81 real geometry/selection branches execute. Negative reference/boundary does not hard-reject content.
 class FakeRuntime:
  calls=0
  def encode(self,rgb):self.calls+=1;return torch.zeros(1,16,64,64)
 class FakeAssets:
  angle_bounds=(-90,90);reference_bank='ref';content_bank='content'
  def scores(self,field,point,bank):return torch.tensor([-.1,0.]) if bank=='ref' else torch.tensor([.2,0.])
 rt=FakeRuntime();rgb=torch.zeros(1,3,768,768)
 proposal={'site':0,'channel':45,'coarse_angle':45,'observed_point':c.dual.point(0,45),'marker_index':1}
 result=r.blind(rt,FakeAssets(),rgb,{'proposals':[proposal],'raw_candidate_count':1})
 assert rt.calls==81 and result['accepted'] and result['candidates'][0]['angle_boundary'] and result['candidates'][0]['reference']['rank']==2
 assert len(result['candidates'][0]['reference_curve'])==81
 # Direct baseline uses supplied RGB-derived reference seed, not received center.
 rt=FakeRuntime();direct=r.direct(rt,FakeAssets(),rgb,{'observed_origin':[350,370],'reference':{},'sampling_phase':[0,0]})
 assert rt.calls==9 and direct['pose']['angle']==0 and direct['pose']['translation']==[92.,112.]
 assert r.blind(rt,FakeAssets(),rgb,{'proposals':[],'raw_candidate_count':0})['status']=='rejected'
 # Bounded actual-scanner equivalence, shared-key encodes vs frozen original arithmetic.
 import spatial_reader
 oldph=spatial_reader.PHASES;newph=r.PHASES
 spatial_reader.PHASES=oldph[:2];r.PHASES=newph[:2]
 rt=w.m.ToyRuntime(w.f.configuration(),transformer=False)
 try:
  received=torch.rand(1,3,256,256);original,_=spatial_reader.ObjectiveScanner(rt,assets).scan(received)
  meter=c.CountedRuntime(rt);shared,cost=r.scan_shared(meter,received,{'main':assets,'wrong':wrong})
  assert meter.counts['encode']==2
  assert len(shared['main']['all_candidates'])==len(original['all_candidates'])
  for left,right in zip(shared['main']['all_candidates'],original['all_candidates']):
   assert left['marker_index']==right['marker_index'] and left['observed_point']==right['observed_point']
   assert abs(left['marker_margin']-right['marker_margin'])<1e-7
 finally:rt.close();spatial_reader.PHASES=oldph;r.PHASES=newph
 source=out/'source';source.mkdir(exist_ok=True);w.a.atomic_json(source/'run.json',{'mode':'synthetic_engineering_only','sources':w.sources()})
 rt=w.m.ToyRuntime(w.f.configuration(),transformer=True)
 for sid in c.CONFIG['sources']:
  zz=torch.randn(1,16,64,64)*.2;cache={'z18':zz};w.m.save_tensor(source/'sources'/sid/'cache.pt',cache)
  w.a.atomic_json(source/'sources'/sid/'complete.json',{'synthetic':True});w.m.write_image(run.old_image(source,sid),w.core.to_image(rt.decode(rt.tail(zz,cache))))
 rt.close();protected={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
 harness=out/'ENGINEERING_ONLY_harness.py'
 harness.write_text('import sys\nsys.path.insert(0,'+repr(str(driver))+')\nimport run_closure as run\nold=run.setup\n'+'''
def setup(worker):
 old(worker)
 # Full writer gradients use ToyRuntime and a local replacement for expensive full-field TRAIN scoring.
 def spatial(field,assets,point,index,active):
  scores=assets.scores(field,point,assets.marker_bank);other=run.w.torch.cat((scores[:index],scores[index+1:]))
  gap=scores[index]-other.max();return run.w.torch.relu(.015-gap),{'target_margin':float(gap.detach()),'synthetic_spatial_surrogate':True}
 run.c.dual.spatial_competition=spatial
 run.r.ANGLES=[0];run.r.OFFSETS=(0,)  # Full81-grid logic separately tested; notebook flow bounded on CPU.
 def scanner(rt,rgb,assets_by_key):
  out={}
  for key,assets in assets_by_key.items():
   cs=[]
   if key=='main':
    for i,(site,ch) in enumerate(((0,45),(1,47))):
     cs.append({'site':site,'channel':ch,'marker_index':assets.identity_index(site,ch),'observed_point':run.c.dual.point(site,45),
      'coarse_angle':ch,'marker_margin':.2-i*.05,'winner_score':.3-i*.05,'runner_score':.1})
   out[key]={'proposals':cs,'all_candidates':cs,'raw_candidate_count':len(cs),'phase_counts':[],
    'reference_seed':{'observed_origin':[384,384],'reference':{'margin':.1},'sampling_phase':[0,0]}}
  return out,{'vae_encodes':0,'seconds':0,'scope':'synthetic fixed public proposals, not detection evidence'}
 run.r.scan_shared=scanner
run.setup=setup
run.main()
''')
 nb.cells[1].source="print('CPU synthetic engineering only; not real-model closure evidence')"
 replacements={'/content/angle_sync_dual_closure_frozen':str(worker),'/content/angle_sync_dual_closure_v1':str(driver),
  '/content/drive/MyDrive/CEG-WM/angle-sync-dual-closure-v1':str(out/'results'),
  '/content/drive/MyDrive/CEG-WM/angle-sync-confirm-resume-v1/runs/11d258d9f4175b307e9f':str(source)}
 for cell in nb.cells:
  if cell.cell_type!='code':continue
  for oldtext,new in replacements.items():cell.source=cell.source.replace(oldtext,new)
  cell.source=cell.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
 nb.cells[7].source=nb.cells[7].source.replace("DRIVER_ROOT/'run_closure.py'",repr(str(harness)))
 with tempfile.TemporaryDirectory() as tmp:
  k=Path(tmp)/'closureqa';k.mkdir();(k/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Closure CPU QA','language':'python'}))
  km=KernelManager(kernel_name='closureqa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp]))
  NotebookClient(nb,km=km,timeout=1800,resources={'metadata':{'path':str(out)}}).execute()
 nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
 root=Path(json.loads((out/'results/latest_run.json').read_text())['root']);s=json.loads((root/'summary.json').read_text())
 assert s['completed_physical_conditions']==30 and s['completed_key_conditions']==60 and s['completed_new_images']==4 and s['committed_updates']==64
 assert s['content_path_rows']==180 and s['candidate_path_rows']==120
 costs=json.loads((root/'writer_cost.json').read_text());assert sum(x['logical_calls']['tail'] for x in costs)==64 and sum(x['logical_calls']['encode'] for x in costs)==320
 assert all(x['committed']==x['reserved']==16 for x in costs)
 csvrows=list(csv.DictReader((root/'content_paths.csv').open()));assert len(csvrows)==180
 target=run.path(root,run.cases()[0]);raw=target.read_bytes();obj=json.loads(raw);target.write_text(json.dumps({**obj,'status':'failed','message':'synthetic failure'}))
 run.report(root,None);s=json.loads((root/'summary.json').read_text());assert s['completed_physical_conditions']==29 and s['completed_key_conditions']==58 and s['content_path_rows']==180 and s['candidate_path_rows']==120
 target.write_bytes(raw);run.report(root,None);assert not run.pending(root)
 target.write_text(json.dumps({**obj,'status':'started_unresolved'}));assert len(run.pending(root))==1;target.write_bytes(raw)
 ck=w.m.load_tensor(root/'optimization/test03/combined/checkpoint.pt');lost=out/'lost';lost.mkdir()
 w.m.save_tensor(lost/'checkpoint.pt',{**ck,'completed':ck['completed'][:15],'logs':ck['logs'][:15],'costs':ck['costs'][:15]});w.a.atomic_json(lost/'attempts.json',{'reserved':16,'limit':16})
 rt=w.m.ToyRuntime(w.f.configuration(),transformer=True)
 try:
  c.optimize(rt,w.m.load_tensor(source/'sources/test03/cache.pt'),train,c.CONFIG['assignments'][0],'combined',lost)
 except ValueError as e:assert 'Uncommitted' in str(e)
 else:raise AssertionError('Hidden17th update')
 finally:rt.close()
 assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in protected.items())
 result={'scope':'CPU toy notebook; bounded real scanner arithmetic and81 reference-geometry branches; not real-model evidence',
  'notebook_cells_executed':len(nb.cells),'toy_images':4,'toy_joint_updates':64,'physical_conditions':30,'key_conditions':60,
  'content_path_rows':180,'candidate_path_rows':120,'logical_training_tail_calls':64,'logical_training_encode_calls':320,
  'shared_union_budget_checked':True,'three_region_energy_shares_checked':True,'scanner_equivalence_checked':True,
  'negative_reference_and_boundary_not_content_hard_gate_checked':True,'geometry_classes_before_content_checked':True,
  'direct_no_center_assumption_checked':True,'source_unchanged':True,'failure_denominators_and_interruption_checked':True,
  'real_model_or_GPU_executed':False,'full_notebook_CPU_substitutions':['toy model','local spatial-loss surrogate','fixed synthetic scan','one-angle one-offset refinement']}
 (HERE/'engineering_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
