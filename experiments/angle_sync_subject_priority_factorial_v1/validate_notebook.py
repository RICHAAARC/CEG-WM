"""Explicit CPU geometry/tensor/scanner checks; not SD3.5 evidence."""
import inspect,json,sys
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
 run.setup(worker,frozen);c,r,b=run.c,run.r,run.b;torch=run.w.torch;torch.set_num_threads(2)
 assert len(run.cases())==540
 assert sum(len(run.keys(x)) for x in run.cases())==1260
 assert sum(len(run.keys(x)) for x in run.cases() if x['angle'] in c.BACKEND_ANGLES)==140
 assert list(inspect.signature(r.scan_shared).parameters)==['rt','rgb','assets_by_key']
 assert list(inspect.signature(b.detect).parameters)==['cache','key','proposals']
 public=c.Assets('cpu');train=c.Assets('cpu',True,source='test03')
 assert public.active_indices is None and len(train.active_indices)==21
 assert len(set(public.keys))==len(c.IDENTITIES)
 assert set(public.marker_keys[len(c.IDENTITIES):]).isdisjoint(train.marker_keys[len(c.IDENTITIES):])
 # Original support formulas are identical at the original positions.
 sys.path.insert(0,str(HERE));import supports
 import numpy as np
 protected=supports.frozen_supports()
 for slot,pt in enumerate(c.old.COPY_POINTS,1):
  mask=c.geo.insert(torch.zeros(1,1,64,64),c.copy_mask(slot),pt)>0
  assert np.array_equal(mask[0,0].numpy(),protected['content'+str(slot)])
 torch.manual_seed(1210);z=torch.randn(1,16,64,64)*.2
 geometry=[]
 for sid in c.SOURCES:
  geometry.append(c.geometry_check(sid))
  for dtype in (torch.float32,torch.bfloat16,torch.float16):
   reference_caps=[];content_caps=[];marker_caps=[]
   for name,(radius,multiplier,content) in c.ARMSPECS.items():
    assets=c.Assets('cpu',True,radius=radius,multiplier=multiplier,source=sid)
    arm='nine' if content else 'no_content'
    params=c.initial_parameters(assets,arm).requires_grad_()
    field,budget=c.make_field(params,z.to(dtype),None,arm,assets)
    ceiling=.048*(.5*multiplier+.25+(.25 if content else 0))**.5
    assert budget['relative_l2_old_union']<=ceiling*(1+1e-6)
    assert budget['old_union_pixels']==1600
    for key,value in budget['component_norms'].items():assert value<=budget['component_caps'][key]*(1+1e-6)
    reference_caps.append(budget['component_caps']['reference'])
    if content:content_caps.append(budget['component_caps']['copy1'])
    marker_caps.append(budget['component_caps']['marker0'])
    occupied=torch.zeros_like(z,dtype=torch.bool)
    for spec in c.components(assets,arm):
     full=c.geo.insert(torch.zeros_like(z),c.mask_for(spec,'cpu').expand(1,16,spec['side'],spec['side']),spec['point'])>0
     assert not (occupied&full).any();occupied|=full
    assert torch.equal(field[~occupied],z.to(dtype)[~occupied])
    field.float().square().sum().backward();assert torch.isfinite(params.grad).all()
   assert len(set(reference_caps))==1 and len(set(content_caps))==1
   assert abs(marker_caps[2]/marker_caps[0]-2)<1e-6
 # Same base identity vectors and negative sets for all four configurations.
 small=c.Assets('cpu',radius=3.5);large=c.Assets('cpu',radius=4.5)
 assert small.keys==large.keys and small.marker_keys==large.marker_keys
 assert not torch.equal(small.marker_bank.template,large.marker_bank.template)
 assert torch.equal(small.marker_bank.mask,large.marker_bank.mask)
 assert small.copy_keys==large.copy_keys
 # Full actual spatial loss, gradients and multi-radius shared scanner on a Toy VAE.
 p=c.initial_parameters(train,'nine').requires_grad_();field,_=c.make_field(p,z,None,'nine',train)
 idx=train.active_indices[10];marker=c.IDENTITIES[idx]
 loss,_=c.spatial_competition(field,train,c.POINTS[marker['site']],idx,[c.POINTS[c.IDENTITIES[i]['site']] for i in train.active_indices])
 loss.backward();assert torch.isfinite(p.grad).all()
 toy=run.m.ToyRuntime(run.w.f.configuration(),transformer=False);meter=c.CountedRuntime(toy)
 banks=run.bank_for_case(toy,dict(arm='unmarked'));rgb=torch.rand(1,3,768,768)
 scans,lattices,cost=r.scan_shared(meter,rgb,banks)
 assert len(scans)==4 and meter.counts['encode']==16
 for key,scan in scans.items():
  assert len(scan['proposals'])<=2 and scan['proposals']==r.suppress(scan['all_candidates'],2)
  assert all(x['scan_view_angle']==0 for x in scan['all_candidates'])
  audit=r.audit(scan,lattices[key],0,False,'test03')
  assert len(audit['channels'])==21 and not audit['any_top2']
  assert all(len(x['nearest_phase_diagnostics'])==16 for x in audit['channels'])
 # Off-direction actual markers must be reported, not counted as compatible.
 idx=next(i for i in train.active_indices if c.IDENTITIES[i]['channel']==10)
 ident=c.IDENTITIES[idx];pp=dict(**ident,marker_index=idx,observed_point=c.point(ident['site'],0),coarse_angle=10,winner_score=.5,marker_margin=.1)
 audit=r.audit(dict(all_candidates=[pp],proposals=[pp]),[],0,True,'test03')
 assert audit['any_top2'] and not audit['pose_compatible_top2'] and len(audit['off_direction_real_top2'])==1
 null=r.audit(dict(all_candidates=[pp],proposals=[pp]),[],0,False,'test03')
 assert null['highest_false_location_score']==.5 and not null['any_top2']
 # Check expanded public coordinates still fit a true joint transform.
 pp=[]
 for channel in (0,2):
  ident=next(x for x in c.assignment('test04')['markers'] if x['channel']==channel)
  pp.append(dict(**ident,coarse_angle=channel,observed_point=c.point(ident['site'],1),marker_margin=.1))
 fit=b.r.pair_fit(pp);assert fit['eligible'] and abs(fit['fit_pose']['angle']-1)<1e-8
 toy.close()
 result=dict(status='passed',scope='CPU tensors/ToyRuntime; no diffusion result',
  legal_public_identities=len(c.IDENTITIES),source_marker_counts=[21,21],fixed_content_supports_equal=True,
  budget_dtypes=['float32','bfloat16','float16'],reference_and_content_absolute_caps_unchanged=True,
  full_shared_four_bank_scan_encodes=16,off_direction_marker_not_success=True,
  planned_images=10,planned_updates=160,front_physical=540,front_key_templates=1260,backend_key_templates=140)
 (out/'unit_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
