"""Bounded CPU engineering with explicit coexistence, budget and report regressions."""
import ast,base64,csv,hashlib,json,sys,tempfile,zlib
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
 import run_coexist as r
 r.setup(worker);w=r.w;c=r.c;torch=w.torch;torch.set_num_threads(2)
 assets=c.Assets('cpu');train=c.Assets('cpu',True)
 assert len(assets.identities)==4 and assets.marker_bank.carriers.shape[0]==36 and train.marker_bank.carriers.shape[0]==12
 assert assets.identity_index(0,45)==1 and assets.identity_index(0,47)==0
 assert assets.keys[1].endswith('channel:10') and assets.keys[0].endswith('channel:-10')
 assert min(x['edge_clearance'] for x in c.support_geometry())>0
 assert len(r.cases())==56 and len({x['case_id'] for x in r.cases()})==56
 torch.manual_seed(71);z=torch.randn(1,16,64,64)*.2
 denominators=[]
 for dtype in (torch.float32,torch.bfloat16):
  for assignment in c.CONFIG['assignments']:
   for arm in ('single45','single47','dual'):
    markers=c.active_markers(assignment,arm)
    params=torch.cat([assets.carrier(assets.keys[assets.identity_index(x['site'],x['channel'])])*96 for x in markers]).requires_grad_()
    field,budget=c.make_field(params,z.to(dtype),markers);denominators.append(budget['host_union_norm'])
    assert budget['relative_l2_union']<=.04800005 and budget['union_latent_pixels']==1152
    mask=c.union_mask(z).expand_as(z)
    assert torch.equal(field[~mask],z.to(dtype)[~mask])
    if arm=='dual':assert all(abs(x-.5)<.02 for x in budget['site_energy_shares'].values())
    else:assert budget['site_delta_norms'][str(1-markers[0]['site'])]==0
    field.float().square().sum().backward();assert params.grad is not None and torch.isfinite(params.grad).all()
 # Excluding the second real marker must remove it from the training false-location maximum.
 class Bank:
  carriers=torch.zeros(12,1)
  def __call__(self,windows):
   scores=torch.zeros(len(windows),12);scores[:,0]=windows[:,0,0,0];scores[:,2]=windows[:,1,0,0];return scores
 class FakeAssets:
  identities=[{}, {}, {}, {}];marker_bank=Bank()
  def scores(self,field,point,bank):return bank(c.geo.patch(field,point))[0]
 f=torch.zeros(1,16,48,48);f[0,0,2,2]=.4;f[0,1,2,20]=.9
 one,d1=c.spatial_competition(f,FakeAssets(),[112,112],0,[[112,112]])
 two,d2=c.spatial_competition(f,FakeAssets(),[112,112],0,[[112,112],[256,112]])
 assert d1['highest_false_location_margin']>.8 and d2['highest_false_location_margin']==0 and float(one)>float(two)
 # Actual NMS retains distinct sites even when direction labels differ by only2 degrees.
 assignment=c.CONFIG['assignments'][0]
 candidates=[]
 for n,marker in enumerate(assignment['markers']):
  candidates.append({'site':marker['site'],'channel':marker['channel'],'marker_index':assets.identity_index(marker['site'],marker['channel']),
   'observed_point':c.point(marker['site'],46),'coarse_angle':marker['channel'],'marker_margin':.2-.05*n,'winner_score':.3-.05*n,'runner_score':.1})
 fake={**candidates[0],'observed_point':[500,500],'marker_margin':.03,'winner_score':.1}
 scan={'proposals':c.suppress(candidates+[fake],2),'all_candidates':candidates+[fake]}
 dual=c.audit(scan,[],assignment,'dual',46,assets);single=c.audit(scan,[],assignment,'single45',46,assets)
 assert dual['all_active_top2'] and dual['false_proposals']==0 and len(dual['active_channels_captured'])==2
 assert abs(dual['highest_false_location_margin']-.03)<1e-8 and abs(single['highest_false_location_margin']-.15)<1e-8
 null=c.audit(scan,[],assignment,'unmarked',46,assets);assert not null['any_active_top2'] and null['nominal_any_top2']
 source=out/'source';source.mkdir(exist_ok=True);w.a.atomic_json(source/'run.json',{'mode':'synthetic_engineering_only','sources':w.sources()})
 rt=w.m.ToyRuntime(w.f.configuration(),transformer=True)
 for sid in c.CONFIG['sources']:
  zz=torch.randn(1,16,64,64)*.2;cache={'z18':zz};w.m.save_tensor(source/'sources'/sid/'cache.pt',cache)
  w.a.atomic_json(source/'sources'/sid/'complete.json',{'synthetic':True})
  w.m.write_image(r.old_image(source,sid),w.core.to_image(rt.decode(rt.tail(zz,cache))))
 rt.close();protected={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
 harness=out/'ENGINEERING_ONLY_harness.py'
 harness.write_text('import sys\nsys.path.insert(0,'+repr(str(driver))+')\nimport run_coexist as r\nold=r.setup\n'+'''
def setup(worker):
 old(worker)
 def spatial(field,assets,point,index,active):
  scores=assets.scores(field,point,assets.marker_bank);other=r.w.torch.cat((scores[:index],scores[index+1:]))
  gap=scores[index]-other.max();return r.w.torch.relu(.015-gap),{'target_margin':float(gap.detach()),'synthetic_full_field_surrogate':True}
 r.c.spatial_competition=spatial
 class Scanner:
  calls=0
  def __init__(self,rt,assets):self.assets=assets
  def scan(self,rgb):
   Scanner.calls+=1;cs=[]
   # Deliberately alternate populated/empty candidates to exercise the previous CSV failure.
   if Scanner.calls%2:
    for i,(site,ch) in enumerate(((0,45),(1,47))):
     cs.append({'site':site,'channel':ch,'marker_index':self.assets.identity_index(site,ch),'observed_point':r.c.point(site,45),'coarse_angle':ch,'marker_margin':.2-i*.05,'winner_score':.3-i*.05,'runner_score':.1})
   return {'proposals':cs,'all_candidates':cs,'raw_candidate_count':len(cs),'phase_counts':[],'cost':{'vae_encodes':0,'seconds':0}},[]
 r.c.ObjectiveScanner=Scanner
r.setup=setup
r.main()
''')
 nb.cells[1].source="print('CPU synthetic engineering only: no real model/GPU, not capture evidence')"
 replacements={'/content/angle_sync_adjacent_dual_frozen':str(worker),'/content/angle_sync_adjacent_dual_v1':str(driver),
  '/content/drive/MyDrive/CEG-WM/angle-sync-adjacent-dual-v1':str(out/'results'),
  '/content/drive/MyDrive/CEG-WM/angle-sync-confirm-resume-v1/runs/11d258d9f4175b307e9f':str(source)}
 for cell in nb.cells:
  if cell.cell_type!='code':continue
  for oldtext,new in replacements.items():cell.source=cell.source.replace(oldtext,new)
  cell.source=cell.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
 nb.cells[7].source=nb.cells[7].source.replace("DRIVER_ROOT/'run_coexist.py'",repr(str(harness)))
 with tempfile.TemporaryDirectory() as tmp:
  k=Path(tmp)/'dualqa';k.mkdir();(k/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Dual CPU QA','language':'python'}))
  km=KernelManager(kernel_name='dualqa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp]))
  NotebookClient(nb,km=km,timeout=1800,resources={'metadata':{'path':str(out)}}).execute()
 nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
 root=Path(json.loads((out/'results/latest_run.json').read_text())['root']);summary=json.loads((root/'summary.json').read_text())
 assert summary['completed_conditions']==56 and summary['committed_updates']==96 and summary['completed_new_images']==6 and summary['channel_rows']==112
 costs=json.loads((root/'writer_cost.json').read_text());assert sum(x['logical_calls']['tail'] for x in costs)==96 and sum(x['logical_calls']['encode'] for x in costs)==128
 for x in costs:assert x['committed']==x['reserved']==16
 cr=list(csv.DictReader((root/'capture_channels.csv').open()));assert len(cr)==112 and 'correct_candidate' not in cr[0]
 assert any(x['true_margin']=='' for x in cr) and any(x['true_margin']!='' for x in cr)
 # Report handles failed/missing cases without dropping either channel row or total denominator.
 target=r.path(root,r.cases()[0]);raw=target.read_bytes();obj=json.loads(raw);target.write_text(json.dumps({**obj,'status':'failed','message':'synthetic failure'}))
 r.report(root,None);s=json.loads((root/'summary.json').read_text());assert s['completed_conditions']==55 and s['channel_rows']==112 and len(s['missing_or_failed'])==1
 target.write_bytes(raw);r.report(root,None)
 assert not r.pending(root)
 interrupted=json.loads(raw);interrupted['status']='started_unresolved';target.write_text(json.dumps(interrupted))
 assert len(r.pending(root))==1;target.write_bytes(raw);assert not r.pending(root)
 ck=w.m.load_tensor(root/'optimization/test03/dual/checkpoint.pt');assert ck['completed']==list(range(16))
 lost=out/'lost';lost.mkdir();w.m.save_tensor(lost/'checkpoint.pt',{**ck,'completed':ck['completed'][:15],'logs':ck['logs'][:15],'costs':ck['costs'][:15]});w.a.atomic_json(lost/'attempts.json',{'reserved':16,'limit':16})
 rt=w.m.ToyRuntime(w.f.configuration(),transformer=True)
 try:
  c.optimize(rt,w.m.load_tensor(source/'sources/test03/cache.pt'),train,assignment,'dual',lost)
 except ValueError as e:assert 'Uncommitted' in str(e)
 else:raise AssertionError('Lost write must not trigger17th attempt')
 finally:rt.close()
 assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in protected.items())
 # Actual scanner arithmetic/phase indexing, bounded CPU input; no substitute for real VAE.
 import spatial_reader
 oldph=spatial_reader.PHASES;spatial_reader.PHASES=oldph[:2];rt=w.m.ToyRuntime(w.f.configuration(),transformer=False)
 try:
  with w.loop.Image.open(r.old_image(source,'test03')) as im:rgb=w.core.from_image(im,'cpu')
  scan,lattices=spatial_reader.ObjectiveScanner(rt,assets).scan(c.observed(rgb,46))
  result=c.audit(scan,lattices,assignment,'dual',46,assets);assert len(lattices)==2 and len(result['channels'])==2
 finally:spatial_reader.PHASES=oldph;rt.close()
 result={'scope':'CPU toy gradients and synthetic scanner; one bounded actual-scanner arithmetic probe; not scientific evidence',
  'notebook_cells_executed':len(nb.cells),'toy_images':6,'toy_joint_updates':96,'synthetic_conditions':56,'channel_rows':112,
  'logical_training_tail_calls':96,'logical_training_encode_calls':128,'shared_stored_dtype_budget_checked':True,
  'dual_equal_energy_shares_checked':True,'other_true_marker_not_false_competitor_checked':True,'two_true_proposals_not_ambiguity_checked':True,
  'mixed_null_csv_and_failed_rows_checked':True,'source_unchanged':True,'read_write_interruption_checked':True,'real_model_or_GPU_executed':False}
 (HERE/'engineering_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
