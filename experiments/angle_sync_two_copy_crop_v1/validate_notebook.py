"""CPU-only bounded engineering checks. Never real-model feasibility evidence."""
import copy,hashlib,inspect,json,sys,tempfile
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from build_notebook import HERE,REPO,NAME

def main():
 out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True);worker=out/'worker';frozen=out/'frozen';driver=out/'driver'
 for p in (worker,frozen,driver):p.mkdir(exist_ok=True)
 nb=nbformat.read(REPO/'notebooks'/NAME,4)
 ns={'ROOT':worker,'FROZEN_DRIVER':frozen,'DRIVER_ROOT':driver,'SOURCE':out/'source','BASE':out/'results'}
 exec('import base64,zlib,json,hashlib\n'+nb.cells[4].source,ns)
 sys.path.insert(0,str(driver));import run_copies as run
 run.setup(worker,frozen);w,c,r=run.w,run.c,run.r;torch=w.torch;torch.set_num_threads(2)
 assets=c.Assets('cpu');train=c.Assets('cpu',True);wrong=c.Assets('cpu',master=c.WRONG_MASTER)
 assert assets.copy_keys==train.copy_keys and assets.copy_keys!=wrong.copy_keys
 assert assets.copy_keys[0]!=assets.copy_keys[1] and assets.copy_banks[0].carriers.shape[0]==33 and train.copy_banks[0].carriers.shape[0]==9
 assert c.THRESHOLD==.027525536715984344 and len(run.cases())==32
 geometry=c.support_geometry();assert [x['expected_visible'] for x in geometry]==[[1,2],[1,2],[2],[1]]
 assert all(x['dropped_nominal_support_clearance_px']>0 for x in geometry[2:])
 assert list(inspect.signature(r.detect).parameters)==['rt','assets','rgb','scan']
 torch.manual_seed(37);z=torch.randn(1,16,64,64)*.2;denom=(z*c.old.union_mask(z)).norm()
 for dtype in (torch.float32,torch.bfloat16):
  caps=[]
  for arm in ('single','dual','no_content'):
   params=c.initial_parameters(train,c.CONFIG['assignments'][0],arm).requires_grad_()
   field,budget=c.make_field(params,z.to(dtype),c.CONFIG['assignments'][0],arm,train);caps.append(budget['absolute_cap'])
   assert budget['old_union_pixels']==1600 and budget['relative_l2_old_union']<=.04800005
   assert budget['actual_delta_norm']<=budget['absolute_cap']*budget['allocated_energy_fraction']**.5*(1+1e-6)
   for name,value in budget['component_norms'].items():assert value<=budget['component_caps'][name]*(1+1e-6)
   mask=torch.zeros_like(z,dtype=torch.bool)
   for spec in c.components(train,c.CONFIG['assignments'][0],arm):
    x,y=(int(v/8) for v in spec['point']);mask[...,y-12:y+12,x-12:x+12]=True
   assert torch.equal(field[~mask],z.to(dtype)[~mask])
   field.float().square().sum().backward();assert params.grad is not None and torch.isfinite(params.grad).all()
  assert len(set(caps))==1
 # Visibility is geometric, mode fixed, no success-based selection of surviving copies.
 class FakeAssets:
  copy_banks=['copy1','copy2'];reference_bank='ref'
  def __init__(self):self.events=[];self.bad=False
  def scores(self,field,point,bank):
   self.events.append(bank)
   return torch.tensor([-.1,0.]) if bank=='ref' or (self.bad and bank=='copy2') else torch.tensor([.2,0.])
 fake=FakeAssets()
 for case,expect in zip(c.CASES,([1,2],[1,2],[2],[1])):
  angle,t=c.pose_truth(case);rec={'pose':r.old.pose_record(angle,t),'reference':{'margin':-.1}}
  l,top,right,bottom=case['crop'];r.visibility_before_content([rec],right-l,bottom-top)
  assert rec['predicted_visible_copies']==expect;fake.events=[]
  r.score_copies(None,fake,[rec],[torch.zeros(1)])
  assert fake.events==['copy'+str(i) for i in expect]
  group=[{'members':[0],'representative':0}]
  assert r.decide([rec],group,'dual')['accepted']
  assert r.decide([rec],group,'single')['accepted']==(1 in expect)
  assert r.decide([rec,rec],[{'members':[0],'representative':0},{'members':[1],'representative':1}],'dual')['status']=='ambiguous'
 fake.bad=True;full={'pose':r.old.pose_record(0,(128,128))};r.visibility_before_content([full],768,768);r.score_copies(None,fake,[full],[torch.zeros(1)])
 assert not r.decide([full],group,'dual')['accepted'] and r.decide([full],group,'single')['accepted']
 empty={'predicted_visible_copies':[],'copies':{}};assert not r.decide([empty],group,'dual')['accepted']
 # Full81 joint-reference branches retain actual two-anchor constraints.
 class FakeRuntime:
  calls=0
  def encode(self,rgb):self.calls+=1;return torch.zeros(1,16,64,64)
 pp=[{'site':s,'channel':ch,'coarse_angle':ch,'observed_point':r.geo.move(r.geo.SITES[s],46,(128,128))} for s,ch in ((0,45),(1,47))]
 fake=FakeAssets();rt=FakeRuntime();rec,field=r.joint_reference(rt,fake,torch.zeros(1,3,768,768),pp,r.joint.pair_fit(pp))
 assert len(rec['reference_curve'])==81 and fake.events==['ref']*rt.calls and rec['reference']['rank']==2
 # Actual scanner arithmetic on both rectangular crop sizes, with two phases.
 saved_phases=r.old.PHASES;r.old.PHASES=saved_phases[:2]
 toy=w.m.ToyRuntime(w.f.configuration(),transformer=False)
 try:
  for height,width in ((508,736),(736,508)):
   meter=c.CountedRuntime(toy);scan,cost=r.scan_shared(meter,torch.zeros(1,3,height,width),{'main':assets,'wrong':wrong})
   assert meter.counts['encode']==2 and cost['vae_encodes']==2
   for sc in scan.values():
    assert sc['observed_size']==[width,height] and sc['encoder_padding_right_bottom']==[(-width)%8,(-height)%8]
    assert len(sc['proposals'])<=2 and all(0<=p['observed_point'][0]<width and 0<=p['observed_point'][1]<height for p in sc['all_candidates'])
 finally:toy.close();r.old.PHASES=saved_phases
 assert (frozen/'joint_reader.py').read_text()==(HERE.parent/'angle_sync_joint_geometry_v1/joint_reader.py').read_text()
 # Use existing toy source trajectory caches only, never a real model.
 source=Path('/home/richar/.cache/angle-sync-dual-closure-qa-v2/source')
 protected={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
 harness=out/'ENGINEERING_ONLY_harness.py'
 harness.write_text('import sys\nsys.path.insert(0,'+repr(str(driver))+')\nimport run_copies as run\noriginal=run.setup\n'+'''
def setup(worker,frozen):
 original(worker,frozen)
 def spatial(field,assets,point,index,active):
  scores=assets.scores(field,point,assets.marker_bank);other=run.w.torch.cat((scores[:index],scores[index+1:]))
  gap=scores[index]-other.max();return run.w.torch.relu(.015-gap),{'target_margin':float(gap.detach()),'toy_surrogate':True}
 run.c.old.dual.spatial_competition=spatial
 run.r.old.ANGLES=[0];run.r.old.OFFSETS=(0,)
 run.r.joint.CONFIG['angle_offsets']=[0.];run.r.joint.CONFIG['translation_offsets_px']=[0.]
 def scanner(rt,rgb,assets_by_key):
  out={}
  for key,assets in assets_by_key.items():
   pp=[]
   if key=='main':
    for site,ch in ((0,45),(1,47)):
     pp.append({'site':site,'channel':ch,'marker_index':assets.identity_index(site,ch),'coarse_angle':ch,
      'observed_point':run.r.geo.move(run.r.geo.SITES[site],46,(128,128)),'marker_margin':.2,'scan_view_angle':0})
   out[key]={'proposals':pp,'all_candidates':pp,'raw_candidate_count':len(pp),'reference_seed':{'observed_origin':[384,384]},'observed_size':list(rgb.shape[-2:][::-1])}
  return out,{'vae_encodes':0,'seconds':0,'scope':'fixed toy proposals, not real detection'}
 run.r.scan_shared=scanner
run.setup=setup
run.main()
''')
 nb.cells[1].source="print('CPU engineering only; toy model and frozen synthetic proposals')"
 replacements={'/content/angle_sync_two_copy_frozen_worker':str(worker),'/content/angle_sync_two_copy_frozen':str(frozen),
  '/content/angle_sync_two_copy_v1':str(driver),'/content/drive/MyDrive/CEG-WM/angle-sync-two-copy-crop-v1':str(out/'results'),
  '/content/drive/MyDrive/CEG-WM/angle-sync-confirm-resume-v1/runs/11d258d9f4175b307e9f':str(source)}
 for cell in nb.cells:
  if cell.cell_type!='code':continue
  for before,after in replacements.items():cell.source=cell.source.replace(before,after)
  cell.source=cell.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
 nb.cells[7].source=nb.cells[7].source.replace("DRIVER_ROOT/'run_copies.py'",repr(str(harness)))
 with tempfile.TemporaryDirectory() as tmp:
  k=Path(tmp)/'copyqa';k.mkdir();(k/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Two-copy CPU QA','language':'python'}))
  km=KernelManager(kernel_name='copyqa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp]))
  NotebookClient(nb,km=km,timeout=1800,resources={'metadata':{'path':str(out)}}).execute()
 nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
 root=Path(json.loads((out/'results/latest_run.json').read_text())['root']);s=json.loads((root/'summary.json').read_text())
 assert s['completed_new_images']==6 and s['committed_updates']==96 and s['completed_physical_conditions']==32
 assert s['completed_key_mode_conditions']==128 and s['content_path_rows']==384 and s['nulls']['planned']==96
 costs=json.loads((root/'writer_cost.json').read_text());assert all(x['committed']==x['reserved']==16 for x in costs)
 assert sum(x['logical_calls']['encode'] for x in costs)==480 and sum(x['logical_calls']['tail'] for x in costs)==96
 assert not run.pending(root)
 target=run.path(root,run.cases()[0]);raw=target.read_bytes();record=json.loads(raw)
 target.write_text(json.dumps({**record,'status':'failed','message':'engineering injected failure'}));run.report(root,None)
 s=json.loads((root/'summary.json').read_text());assert s['completed_key_mode_conditions']==124 and s['content_path_rows']==384 and s['nulls']['planned']==96
 target.write_bytes(raw);target.write_text(json.dumps({**record,'status':'started_unresolved'}));assert len(run.pending(root))==1;target.write_bytes(raw);run.report(root,None)
 assert all(hashlib.sha256(p.read_bytes()).hexdigest()==sha for p,sha in protected.items())
 # Uncommitted16th update cannot trigger a17th; expected stop before gradients.
 lost=out/'lost';lost.mkdir(exist_ok=True);ck=w.m.load_tensor(root/'optimization/test03/single/checkpoint.pt')
 w.m.save_tensor(lost/'checkpoint.pt',{**ck,'completed':ck['completed'][:15],'logs':ck['logs'][:15],'costs':ck['costs'][:15]});w.a.atomic_json(lost/'attempts.json',{'reserved':16,'limit':16})
 rt=w.m.ToyRuntime(w.f.configuration(),transformer=True)
 try:c.optimize(rt,w.m.load_tensor(source/'sources/test03/cache.pt'),train,c.CONFIG['assignments'][0],'single',lost)
 except ValueError as e:assert 'Uncommitted' in str(e)
 else:raise AssertionError('Uncommitted write silently retried')
 finally:rt.close()
 result={'scope':'CPU engineering only, no real model/GPU execution','notebook_cells_executed':len(nb.cells),'toy_new_images':6,
  'committed_updates':96,'physical_conditions':32,'key_mode_conditions':128,'null_key_mode_conditions':96,'content_path_rows':384,
  'budget_same_old_denominator':True,'no_content_not_reallocated':True,'float32_bfloat16_component_caps_and_gradients':True,
  'crop_feasibility_before_model':geometry,'visibility_before_content':True,'two_visible_require_both':True,
  'single_copy_and_zero_copy_rules':True,'ambiguous_incompatible_poses_rejected':True,'full81_joint_reference_branches':True,
  'source_unchanged':True,'resume_failure_denominators_and_no_extra_update':True,'rectangular_crop_scanner_padding_checked':True,'joint_geometry_source_unchanged':True,
  'substitutions':['ToyRuntime','local TRAIN spatial surrogate','fixed synthetic scan','single fine-refinement offset; full81 separately checked']}
 (HERE/'engineering_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
