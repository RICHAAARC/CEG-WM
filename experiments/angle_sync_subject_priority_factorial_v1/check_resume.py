"""CPU interruption/replay and fixed failure-denominator checks."""
import copy,json,sys
from pathlib import Path

def main():
 out=Path(sys.argv[1]);sys.path.insert(0,str(out/'driver'));import run21 as run
 run.setup(out/'worker',out/'frozen');c,m,a=run.c,run.m,run.a;torch=run.w.torch;torch.set_num_threads(2)
 root=Path(json.loads((out/'results/latest_run.json').read_text())['root']);args=type('Args',(),{})()
 args.source=Path(a.read(root/'run.json')['source']);args.synthetic=True
 # Completed execution must return before loading a runtime or re-encoding.
 original_runtime=m.ToyRuntime
 def forbidden(*args,**kwargs):raise AssertionError('Unexpected model operation on completed resume')
 m.ToyRuntime=forbidden;run.execute(root,args);m.ToyRuntime=original_runtime
 # One injected failed capture remains in all key/channel denominators.
 target=run.recpath(root,run.cases()[0]);raw=target.read_bytes();rec=a.read(target)
 a.atomic_json(target,{**rec,'status':'failed','message':'engineering injected failure'})
 try:
  run.report(root,args);s=a.read(root/'summary.json')
  assert s['planned_key_conditions']==1260 and s['completed_key_conditions']==1258
  import csv
  with (root/'channel_curves.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
  assert len(rows)==1260*21 and sum(x['status']=='failed' for x in rows)==42
 finally:target.write_bytes(raw);run.report(root,args)
 # Stop immediately after first committed checkpoint, then abandon reservation2.
 dest=out/'interruption_fixture';dest.mkdir(exist_ok=True);assets=c.Assets('cpu',True,source='test03')
 cache=m.load_tensor(args.source/'sources/test03/cache.pt');runtime=original_runtime(run.w.f.configuration(),True)
 def spatial(field,assets,point,index,active):
  scores=assets.scores(field,point,assets.marker_bank);other=torch.cat((scores[:index],scores[index+1:]))
  gap=scores[index]-other.max();return torch.relu(.015-gap),dict(ENGINEERING_ONLY_local_surrogate=True)
 c.spatial_competition=spatial
 class Interrupted(BaseException):pass
 save=m.save_tensor
 def stop_after_first(path,value):
  save(path,value)
  if len(value['completed'])==1:raise Interrupted()
 m.save_tensor=stop_after_first
 try:c.optimize(runtime,cache,assets,c.assignment('test03'),'nine',dest)
 except Interrupted:pass
 finally:m.save_tensor=save
 assert len(m.load_tensor(dest/'checkpoint.pt')['completed'])==1
 a.atomic_json(dest/'attempts.json',dict(reserved=2,limit=16))
 final=c.optimize(runtime,cache,assets,c.assignment('test03'),'nine',dest)
 saved=m.load_tensor(dest/'checkpoint.pt');assert saved['completed']==list(range(16))
 assert a.read(dest/'attempts.json')['reserved']==16
 reference=m.load_tensor(root/'optimization/test03/A/checkpoint.pt')
 assert torch.equal(final.cpu(),reference['parameters']), 'Interrupted resume differs from uninterrupted fixed writer'
 runtime.encode=forbidden;runtime.decode=forbidden;runtime.tail=forbidden
 again=c.optimize(runtime,cache,assets,c.assignment('test03'),'nine',dest);assert torch.equal(again,final)
 result=dict(status='passed',scope='CPU surrogate only',completed_resume_zero_model_calls=True,
  failed_capture_retained_key_rows=2,failed_capture_retained_channel_rows=42,channel_rows=26460,
  interrupted_resume='one committed step plus abandoned reservation, then15 updates; identical final params to uninterrupted16',
  no_seventeenth_update=True)
 (out/'resume_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
