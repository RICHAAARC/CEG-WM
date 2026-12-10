"""Explicit CPU engineering checks; never real-model or scientific evidence."""
import copy,inspect,json,sys,time
from pathlib import Path
import nbformat
from build_notebook import HERE,REPO,NAME

def main():
 out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
 worker,frozen,driver=(out/x for x in ('worker','frozen','driver'))
 for p in (worker,frozen,driver):p.mkdir(exist_ok=True)
 nb=nbformat.read(REPO/'notebooks'/NAME,4)
 assert nb.cells[1].source.strip()=="from google.colab import drive\ndrive.mount('/content/drive')"
 exec('import base64,zlib,json,hashlib\n'+nb.cells[4].source,dict(ROOT=worker,FROZEN_DRIVER=frozen,DRIVER_ROOT=driver,SOURCE=out/'source',BASE=out/'results'))
 sys.path.insert(0,str(driver));import run21 as run
 run.setup(worker,frozen);c,r,b=run.c,run.r,run.b;torch=run.w.torch;torch.set_num_threads(2)
 assets=c.Assets('cpu');train=c.Assets('cpu',True);wrong=c.Assets('cpu',master=c.old.WRONG_MASTER)
 assert len(run.cases())==270 and len(c.ANGLES)==45 and len(c.BACKEND_ANGLES)==5
 assert assets.marker_bank.carriers.shape==(53,16,12,12) and train.marker_bank.carriers.shape==(29,16,12,12)
 assert len(set(assets.keys))==21 and set(assets.marker_keys[21:]).isdisjoint(train.marker_keys[21:])
 assert assets.copy_keys==train.copy_keys and assets.copy_keys!=wrong.copy_keys
 assert all(torch.equal(x,y) for x,y in zip(c.COPY_MASKS,[c.old.content_mask(s) for s in range(1,10)]))
 assert list(inspect.signature(r.scan_shared).parameters)==['rt','rgb','assets_by_key']
 assert list(inspect.signature(b.detect).parameters)==['cache','key','proposals']
 geo=c.geometry_check();assert geo['supports_disjoint'] and geo['old_union_cells']==1600
 torch.manual_seed(1210);z=torch.randn(1,16,64,64)*.2
 for dtype in (torch.float32,torch.bfloat16,torch.float16):
  caps=[]
  for arm in ('nine','no_content'):
   params=c.initial_parameters(train,arm).requires_grad_();field,budget=c.make_field(params,z.to(dtype),None,arm,train);caps.append(budget['absolute_cap'])
   assert budget['relative_l2_old_union']<=.04800005
   assert budget['actual_delta_norm']<=budget['absolute_cap']*budget['allocated_energy_fraction']**.5*(1+1e-6)
   for name,value in budget['component_norms'].items():assert value<=budget['component_caps'][name]*(1+1e-6)
   used=torch.zeros_like(z,dtype=torch.bool)
   for spec in c.components(train,arm):used|=c.geo.insert(torch.zeros_like(z),(c.mask_for(spec,'cpu')>0).expand(1,16,spec['side'],spec['side']).float(),spec['point']).bool()
   assert torch.equal(field[~used],z.to(dtype)[~used]);field.float().square().sum().backward()
   assert params.grad is not None and torch.isfinite(params.grad).all()
  assert caps[0]==caps[1]
 # Actual21-identity spatial competitor and all component gradients, CPU tensor test.
 p=c.initial_parameters(train,'nine').requires_grad_();field,_=c.make_field(p,z,None,'nine',train)
 idx=10;marker=c.IDENTITIES[idx];spatial,info=c.spatial_competition(field,train,c.POINTS[marker['site']],idx,list(c.POINTS))
 spatial.backward();assert torch.isfinite(p.grad).all()
 # Full16-phase scanner, both keys share encodes. Toy VAE only.
 toy=run.m.ToyRuntime(run.w.f.configuration(),transformer=False);meter=c.CountedRuntime(toy)
 rgb=torch.rand(1,3,768,768)
 scans,lattices,cost=r.scan_shared(meter,rgb,{'main':assets,'wrong':wrong})
 assert meter.counts['encode']==16 and cost['vae_encodes']==16
 for key in scans:
  scan=scans[key];assert len(scan['proposals'])<=2
  assert scan['proposals']==r.suppress(scan['all_candidates'],2)
  assert r.full_nms(scan['all_candidates'][:1500])==r.suppress(scan['all_candidates'][:1500])
  assert all(x['scan_view_angle']==0 for x in scan['all_candidates'])
  assert all(x['winner_score']>=y['winner_score'] for x,y in zip(scan['all_candidates'],scan['all_candidates'][1:]))
  audit=r.audit(scan,lattices[key],0,key=='main');assert len(audit['channels'])==21
  assert all(len(x['nearest_phase_diagnostics'])==16 for x in audit['channels'])
 # Perfect public-anchor correspondences at -20/0/20 recover correct geometry;
 # paired middle channels retain existing joint-fit eligibility and semantics.
 pp=[]
 for channel in (0,2):
  identity=next(x for x in c.IDENTITIES if x['channel']==channel)
  pp.append(dict(**identity,coarse_angle=channel,observed_point=c.point(identity['site'],1),marker_margin=.1))
 fit=b.r.pair_fit(pp);assert fit['eligible'] and abs(fit['fit_pose']['angle']-1)<1e-8
 cache=b.ViewCache(toy,{'main':assets,'wrong':wrong},rgb,out/'scores.json',{'engineering':'reference-equivalence'},run.a.read,run.a.atomic_json)
 original,_=b.r.refine(toy,assets,rgb,pp,fit)
 cached=b.refine(cache,'main',pp,fit);assert original==cached
 route=b.detect(cache,'main',pp);cache.flush()
 replay=b.ViewCache(toy,{'main':assets,'wrong':wrong},rgb,out/'scores.json',{'engineering':'reference-equivalence'},run.a.read,run.a.atomic_json)
 def forbidden(*args,**kwargs):raise AssertionError('Unexpected encoder on full cache replay')
 replay.field=forbidden;assert b.detect(replay,'main',pp)==route and replay.new_encodes==0
 assert b.r.decide(route['candidates'],route['classes'],'nine')==route['decisions']['nine']
 toy.close()
 result=dict(status='passed',scope='CPU tensors/ToyRuntime only; no SD3.5/GPU outcome',
  geometry='all31 nominal supports disjoint;1600-cell old denominator',budget_dtypes=['float32','bfloat16','float16'],
  scan='actual16-phase original-view,53-code EVAL bank,both keys; one shared encode per phase',
  backend='full frozen reference grid and exact cache replay equivalence',planned_physical_conditions=270,planned_backend_key_conditions=60)
 (out/'unit_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
