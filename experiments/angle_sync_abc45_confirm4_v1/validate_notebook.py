"""Bounded CPU engineering: real toy gradients, synthetic scanner, no diffusion claims."""
import ast,base64,hashlib,json,sys,tempfile,zlib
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
 import run_capture as r
 r.setup(worker);w=r.w;c=r.c
 # Keep every scientific write/scan function identical to the two-source delivery.
 oldtree=ast.parse((HERE.parent/'angle_sync_abc45_capture_v1/capture.py').read_text());newtree=ast.parse((HERE/'capture.py').read_text())
 for name in ('Assets45','observed','point','support_geometry','make_field','optimize'):
  oldnode=next(x for x in oldtree.body if getattr(x,'name',None)==name);newnode=next(x for x in newtree.body if getattr(x,'name',None)==name)
  assert ast.dump(oldnode,include_attributes=False)==ast.dump(newnode,include_attributes=False),name
 assert c.CONFIG['sources']==['test03','test04','test05','test06']
 assert [x['site'] for x in c.CONFIG['assignments']]==[0,1,0,1]
 assert len(r.cases())==88
 import torch
 torch.set_num_threads(2)
 assets=c.Assets45('cpu');assert len(assets.identities)==4 and assets.marker_bank.carriers.shape[0]==36
 assert c.Assets45('cpu',True).marker_bank.carriers.shape[0]==12
 assert assets.identity_index(0,45)==1 and assets.identity_index(1,45)==3
 assert assets.keys[1].endswith('channel:10') and assets.identities[1]['channel']==45
 assert min(x['edge_clearance'] for x in c.support_geometry())>0
 yy,xx=torch.meshgrid(torch.arange(24)+.5,torch.arange(24)+.5,indexing='ij')
 seed=torch.exp(-((xx-16.5)**2+(yy-9.5)**2)/2)[None,None]
 def center(im):return [(im*xx).sum().item()/im.sum().item(),(im*yy).sum().item()/im.sum().item()]
 rotated=c.core.rotate(seed,45);expected=c.geo.move([16.5,9.5],45,origin=(12,12))
 assert max(abs(a-b) for a,b in zip(center(rotated),expected))<.2
 inverse=c.core.rotate(seed,-45);back=c.geo.rotate_canvas(inverse+128/255,45)-128/255
 assert max(abs(a-b) for a,b in zip(center(back),[16.5,9.5]))<.3
 source=out/'source';source.mkdir(exist_ok=True);w.a.atomic_json(source/'run.json',{'mode':'synthetic_engineering_only','sources':w.sources()})
 rt=w.m.ToyRuntime(w.f.configuration(),transformer=True);torch.manual_seed(71)
 for sid in c.CONFIG['sources']:
  z=torch.randn(1,16,64,64)*.2;cache={'z18':z};w.m.save_tensor(source/'sources'/sid/'cache.pt',cache)
  w.a.atomic_json(source/'sources'/sid/'complete.json',{'synthetic':True})
  w.m.write_image(r.old_image(source,sid),w.core.to_image(rt.decode(rt.tail(z,cache))))
  param=assets.carrier(assets.keys[1])*96;field,budget=c.make_field(param,z,0)
  assert budget['relative_l2_union']<=.04800005
  mask=c.geo.insert(torch.zeros_like(z),torch.ones(1,16,24,24),c.geo.SITES[0])!=0
  assert torch.equal(field[~mask],z[~mask])
 rt.close();protected={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
 harness=out/'ENGINEERING_ONLY_harness.py'
 harness.write_text('import sys\nsys.path.insert(0,'+repr(str(driver))+')\nimport run_capture as r\nold=r.setup\n'+'''
def setup(worker):
 old(worker)
 # Bounded gradient surrogate only for the expensive full-field spatial term.
 def spatial(field,assets,point,index,*args):
  scores=assets.scores(field,point,assets.marker_bank);other=r.w.torch.cat((scores[:index],scores[index+1:]))
  gap=scores[index]-other.max();return r.w.torch.relu(.015-gap),{'target_margin':float(gap.detach()),'synthetic_full_field_surrogate':True}
 r.c.spatial_loss=spatial
 class Scanner:
  def __init__(self,rt,assets):pass
  def scan(self,rgb):
   return {'proposals':[],'all_candidates':[],'raw_candidate_count':0,'phase_counts':[],'cost':{'vae_encodes':0,'seconds':0}},[]
 r.c.ObjectiveScanner=Scanner
r.setup=setup
r.main()
''')
 nb.cells[1].source="print('CPU engineering: four toy sources, 64 toy-gradient updates, 88 synthetic scans; no model/GPU')"
 replacements={'/content/angle_sync_abc45_confirm4_frozen':str(worker),'/content/angle_sync_abc45_confirm4_v1':str(driver),'/content/drive/MyDrive/CEG-WM/angle-sync-abc45-confirm4-v1':str(out/'results'),'/content/drive/MyDrive/CEG-WM/angle-sync-confirm-resume-v1/runs/11d258d9f4175b307e9f':str(source)}
 for cell in nb.cells:
  if cell.cell_type!='code':continue
  for a,b in replacements.items():cell.source=cell.source.replace(a,b)
  cell.source=cell.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
 nb.cells[7].source=nb.cells[7].source.replace("DRIVER_ROOT/'run_capture.py'",repr(str(harness)))
 with tempfile.TemporaryDirectory() as tmp:
  k=Path(tmp)/'qa45';k.mkdir();(k/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'ABC45 CPU QA','language':'python'}))
  km=KernelManager(kernel_name='qa45',kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp]))
  NotebookClient(nb,km=km,timeout=1800,resources={'metadata':{'path':str(out)}}).execute()
 nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
 root=Path(json.loads((out/'results/latest_run.json').read_text())['root']);s=json.loads((root/'summary.json').read_text())
 assert s['completed_conditions']==88 and s['committed_updates']==64 and s['completed_new_images']==4 and s['source_unchanged']
 assert not r.pending(root)
 # No true match must remain missing, never replaced by oracle-nearest values or zero.
 first=json.loads(next((root/'readout').rglob('result.json')).read_text())
 assert first['audit']['true_margin'] is None and first['audit']['margin_gap'] is None
 p=next((root/'readout').rglob('result.json'));raw=p.read_bytes();fake=json.loads(raw);fake['status']='started_unresolved';p.write_text(json.dumps(fake))
 assert len(r.pending(root))==1 and len(list((root/'interrupted_reads').glob('*/result.json')))==1
 p.write_bytes(raw);assert not r.pending(root)
 # A lost reserved writer step is retained, not silently retried beyond 16 attempts.
 ck=root/'optimization/test03/checkpoint.pt';state=w.m.load_tensor(ck)
 assert state['completed']==list(range(16))
 lost=out/'interrupted_writer';lost.mkdir(exist_ok=True)
 broken={**state,'completed':state['completed'][:15],'logs':state['logs'][:15],'costs':state['costs'][:15]}
 w.m.save_tensor(lost/'checkpoint.pt',broken);w.a.atomic_json(lost/'attempts.json',{'reserved':16,'limit':16})
 rt=w.m.ToyRuntime(w.f.configuration(),transformer=True)
 try:
  c.optimize(rt,w.m.load_tensor(source/'sources/test03/cache.pt'),c.Assets45('cpu',True),c.CONFIG['assignments'][0],lost)
 except ValueError as e:assert 'Uncommitted' in str(e)
 else:raise AssertionError('Lost writer attempt must not silently extend budget')
 finally:rt.close()
 assert all(hashlib.sha256(p.read_bytes()).hexdigest()==sha for p,sha in protected.items())
 # Exercise real scanner arithmetic on one synthetic original-view image, two bounded phases.
 import spatial_reader
 oldph=spatial_reader.PHASES;spatial_reader.PHASES=oldph[:2]
 rt=w.m.ToyRuntime(w.f.configuration(),transformer=False)
 try:
  with w.loop.Image.open(source/'ABC_spatial/images/test03/unmarked/image.png') as im:rgb=w.core.from_image(im,'cpu')
  scan,lattices=spatial_reader.ObjectiveScanner(rt,assets).scan(c.observed(rgb,45))
  diag=c.audit(scan,lattices,c.CONFIG['assignments'][0],45,assets)
  assert len(lattices)==2 and len(scan['proposals'])<=2 and len(diag['nearest_phase_diagnostics'])==2
 finally:spatial_reader.PHASES=oldph;rt.close()
 result={'scope':'CPU ToyRuntime, synthetic full-field training term and scanner in notebook; one real scanner arithmetic probe with two phases; not scientific evidence',
 'notebook_cells_executed':len(nb.cells),'toy_updates':64,'synthetic_conditions':88,'images':4,'source_unchanged':True,
 'rotation_sign_checked':True,'support_no_clipping_checked':True,'stored_budget_and_single_window_checked':True,
 'four_legal_train8_eval32_checked':True,'missing_candidate_not_zero':True,'read_resume_archive_checked':True,'lost_write_attempt_stops_without_budget_extension':True,
 'frozen_writer_and_geometry_AST_equal':True,'source_roster_fixed':True,'real_model_or_GPU_executed':False}
 (HERE/'engineering_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
