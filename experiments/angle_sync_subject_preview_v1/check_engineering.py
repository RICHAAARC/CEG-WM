"""Explicit CPU fixtures only; never run on real images or call the real model."""
from pathlib import Path
from types import SimpleNamespace
import contextlib,io,json,tempfile
import numpy as np
import torch
from PIL import Image
import layout,model_asset,preview

def check(destination):
 destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
 checks={}
 assert layout.radial(12,3.5,2.5).astype(bool).sum()==32
 # Independent torch arithmetic checks the frozen support construction.
 def radial(n,outer,inner):
  y,x=torch.meshgrid(torch.arange(n)-(n-1)/2,torch.arange(n)-(n-1)/2,indexing='ij')
  return ((outer-torch.hypot(x,y))/(outer-inner)).clamp(0,1).numpy()
 for n,o,i in [(12,3.5,2.5),(16,6.5,4.5),(24,10.5,9.)]:
  np.testing.assert_array_equal(layout.radial(n,o,i)>0,radial(n,o,i)>0)
 checks['frozen_support_arithmetic']=True
 empty=layout.analyze(np.zeros((512,512),np.float32))
 assert empty['stats']['greedy_packing_lower_bound']==0 and 'near_empty_foreground' in empty['stats']['review_flags']
 full=layout.analyze(np.ones((512,512),np.float32))
 used=np.zeros((64,64),bool)
 for p in full['selected']:
  mask=layout.support_cells((p['x'],p['y']))
  assert not (mask&used).any() and not(mask&full['protected']).any();used|=mask
  assert p['grid_id']==((p['y']//8-6)*53+p['x']//8-6)
 assert len(full['selected'])<=full['stats']['area_upper_bound']
 assert full['stats']['semantic_review'].startswith('pending')
 checks['packing_bounds_no_overlap_and_public_ids']=True
 center=np.zeros((512,512),np.float32);center[200,200]=1
 r=layout.analyze(center);row=next(x for x in r['candidates'] if x['x']==200 and x['y']==200)
 assert not row['support_inside_subject'] and not row['legal']
 row=next(x for x in full['candidates'] if x['x']==256 and x['y']==256)
 assert row['support_overlaps_protected'] and not row['legal']
 mask=np.zeros((512,512),np.float32);mask[30:200,30:180]=1;mask[300:490,330:490]=1
 r=layout.analyze(mask);assert len(r['components'])==2
 assert r['stats']['subject_pixels']==int(mask.sum())
 checks['whole_support_not_center_and_components_preserved']=True
 class Fake:
  def forward_inspyre(self,x):
   assert x.shape==(1,3,1024,1024) and not torch.is_grad_enabled()
   return {'saliency':[torch.linspace(-2,2,1024**2).reshape(1,1,1024,1024)]}
 rgb=Image.new('RGB',(512,512),(120,160,200));sal,raw,cost=model_asset.infer(Fake(),rgb)
 assert cost['model_forward_calls']==1 and sal.shape==raw.shape==(512,512)
 assert .119<raw.min()<.121 and .879<raw.max()<.882 and sal.min()<.001 and sal.max()>.999
 checks['fixture_preprocessing_and_float_maps']=True
 source=destination/'fixture_source';source.mkdir(exist_ok=True)
 (source/'run.json').write_text(json.dumps({'sources':[{'id':s,'prompt':'SYNTHETIC ENGINEERING FIXTURE'} for s in preview.SOURCES]}))
 for sid in preview.SOURCES:
  path=preview.source_path(source,sid);path.parent.mkdir(parents=True,exist_ok=True);rgb.save(path)
 args=SimpleNamespace(source=source,base=destination/'fixture_output',device='cpu',weight=None,engineering=True)
 calls=[]
 def infer(*unused):calls.append(1);return mask.copy(),mask*.6+.2,dict(model_forward_calls=0,fixture_calls=1,seconds=0.,scope='synthetic map only')
 with contextlib.redirect_stdout(io.StringIO()):root,summary=preview.run(args,lambda:object(),infer)
 assert summary['completed_images']==2 and summary['source_unchanged'] and len(calls)==2
 assert summary['mode']=='ENGINEERING_ONLY_synthetic_map_fixture'
 def forbidden():raise AssertionError('Resume must not reload model')
 with contextlib.redirect_stdout(io.StringIO()):_,summary2=preview.run(args,forbidden,infer)
 assert summary2==summary and len(calls)==2
 checks['two_unit_outputs_source_integrity_and_resume']=True
 # Resume from saved floating map, before final result exists.
 (root/'images/test03/result.json').unlink()
 with contextlib.redirect_stdout(io.StringIO()):_,summary3=preview.run(args,forbidden,infer)
 assert summary3['completed_images']==2 and len(calls)==2
 checks['map_checkpoint_resume_without_model']=True
 args.base=destination/'fixture_failed_output'
 def failed(*unused):raise ValueError('explicit synthetic failure')
 with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):failroot,failed_summary=preview.run(args,lambda:object(),failed)
 assert failed_summary['planned_images']==2 and failed_summary['completed_images']==0
 assert all(x['status']=='failed' for x in failed_summary['capacity'])
 with contextlib.redirect_stdout(io.StringIO()):preview.run(args,forbidden,failed)
 checks['failures_retained_no_hidden_retry']=True
 checks['no_real_model_forward_or_GPU']=True
 record=dict(status='ENGINEERING_PASS_ONLY',checks=checks,preview=str(root/'images/test03/preview.png'),real_inference=0,watermark_writes=0,crop_simulations=0)
 (destination/'engineering_validation.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))

if __name__=='__main__':
 import sys
 torch.set_num_threads(4);check(sys.argv[1])
