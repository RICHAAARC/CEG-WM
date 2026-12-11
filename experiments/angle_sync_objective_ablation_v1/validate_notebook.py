"""Explicit CPU-only semantic tests. Never reports scientific success."""
import ast,inspect,json,sys
from pathlib import Path
import nbformat
from build_notebook import HERE,REPO,NAME

def main():
 out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
 worker,frozen,driver=(out/x for x in ('worker','frozen','driver'))
 for p in (worker,frozen,driver):p.mkdir(exist_ok=True)
 nb=nbformat.read(REPO/'notebooks'/NAME,4);nbformat.validate(nb)
 exec('import base64,zlib,json,hashlib\n'+nb.cells[4].source,dict(ROOT=worker,FROZEN_DRIVER=frozen,DRIVER_ROOT=driver,SOURCE=out/'source',BASE=out/'results'))
 sys.path.insert(0,str(driver));import run21 as run
 run.setup(worker,frozen);c,r=run.c,run.r;t=run.w.torch;t.set_num_threads(2)
 assert len(run.cases())==630 and sum(len(run.keys(x)) for x in run.cases())==1260
 assert sum(len(run.keys(x)) for x in run.cases() if x['angle'] in c.BACKEND_ANGLES)==140
 assert len(c.NEW_ARMS)*len(c.SOURCES)*16==128
 expected=json.loads((HERE/'baseline_expected.json').read_text())['run']
 assert run.a.sha(driver/'reader21.py')==expected['code']['reader21.py']
 for group,path in [('worker_code',worker),('frozen_code',frozen)]:
  for name,sha in expected[group].items():assert run.a.sha(path/name)==sha,(group,name)
 # Writer support, cap, initialization and reference/content code are preserved.
 def funcs(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
 prior=funcs(HERE.parent/'angle_sync_subject_priority_factorial_v1/method21.py');new=funcs(HERE/'method21.py')
 for name in ('Assets','make_field','components','mask_for','initial_parameters','union_mask','optimize'):
  assert prior[name]==new[name],name
 assert list(inspect.signature(r.scan_shared).parameters)==['rt','rgb','assets_by_key']
 public=c.Assets('cpu',radius=4.5);train=c.Assets('cpu',True,radius=4.5,multiplier=4.,source='test03')
 assert public.active_indices is None
 assert set(train.marker_keys[40:]).isdisjoint(public.marker_keys[40:])
 # Distinct spatial and direction terms, compatible neighbors never negatives.
 points=t.tensor([[100.,100.],[200.,200.],[0.,0.]])
 active_points=t.tensor([[0.,0.],[30.,0.],[100.,100.],[130.,100.]])
 scores=t.tensor([[.1,.1,.7,.1,0.],[.5,.1,.1,.1,0.],[.6,.1,.1,.1,0.]],requires_grad=True)
 local=t.tensor([.1,.4,.3,.2],requires_grad=True);channels=t.tensor([0,2,8,10])
 args=(scores,points,local,[0,1,2,3],active_points,channels,0,4,0)
 ls,si=c.score_competition_terms(*args,'score');ld,di=c.score_competition_terms(*args,'direction')
 assert abs(float(ls)-.415)<1e-6 and abs(float(ld-ls)-.315)<1e-6
 assert di['compatible_channels']==[0,2]
 (ld-ls).backward();assert local.grad[1]<0 and scores.grad[0,2]>0 and scores.grad[2].abs().sum()==0
 # A training-negative winning row cannot act as a legal detector proposal.
 bad=scores.detach().clone();bad[1,4]=.9
 _,info=c.score_competition_terms(bad,*args[1:],'score');assert info['highest_false_location_score']==0
 t.manual_seed(1211);z=t.randn(1,16,64,64)*.2
 for sid in c.SOURCES:
  c.geometry_check(sid)
  for dtype in (t.float32,t.float16,t.bfloat16):
   for arm in ('nine','no_content'):
    assets=c.Assets('cpu',True,radius=4.5,multiplier=4.,source=sid)
    p=c.initial_parameters(assets,arm).requires_grad_();field,budget=c.make_field(p,z.to(dtype),None,arm,assets)
    assert budget['old_union_pixels']==1600
    assert budget['relative_l2_old_union']<=.048*(2.5 if arm=='nine' else 2.25)**.5*(1+1e-6)
    for name,val in budget['component_norms'].items():assert val<=budget['component_caps'][name]*(1+1e-6)
    field.float().square().sum().backward();assert t.isfinite(p.grad).all()
 # Both full new objective paths are differentiable on real tensor geometry.
 for objective in ('score','direction'):
  train.objective=objective;p=c.initial_parameters(train,'nine').requires_grad_();field,_=c.make_field(p,z,None,'nine',train)
  idx=train.active_indices[10];angle=c.IDENTITIES[idx]['channel'];pts=[c.point(c.IDENTITIES[i]['site'],angle) for i in train.active_indices]
  loss,info=c.spatial_competition(c.F.pad(field,(16,16,16,16)),train,pts[10],idx,pts);loss.backward()
  assert t.isfinite(p.grad).all() and info['objective']==objective
 result=dict(status='passed',scope='CPU tensor and asset checks only; no SD3.5 execution',
  unchanged_budget_writer_and_optimizer=True,unchanged_reader_and_dependencies=True,compatible_neighbors_not_suppressed=True,
  full_objective_gradients=True,train_eval_separated=True,planned_new_images=8,planned_updates=128,
  planned_front_physical=630,planned_front_keys=1260,planned_backend_keys=140)
 (out/'unit_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
