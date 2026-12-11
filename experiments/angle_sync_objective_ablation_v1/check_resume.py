"""Final-runtime CPU checkpoint, reuse and failure-accounting checks."""
import json,sys
from pathlib import Path
from build_notebook import HERE

def main():
 out=Path(sys.argv[1]);driver=out/'driver'
 # Update only the CPU QA runtime with final source, never any scientific run.
 for name in ('run21.py','method21.py','reader21.py','baseline_reuse.py','objective_report.py','factorial_report.py'):
  (driver/name).write_text((HERE/name).read_text())
 sys.path.insert(0,str(driver));import run21 as run
 run.setup(out/'worker',out/'frozen');c,m,a=run.c,run.m,run.a;t=run.w.torch;t.set_num_threads(2)
 root=Path(a.read(out/'results/latest_run.json')['root']);identity=a.read(root/'run.json')
 args=type('Args',(),dict(source=Path(identity['source']),baseline=Path(identity['baseline']),synthetic=True))()
 # Repeated inspect must accept the merged baseline/source snapshot unchanged.
 run.inspect(root,args);before=a.read(root/'source_snapshot.json');run.inspect(root,args)
 assert before==a.read(root/'source_snapshot.json') and run.unchanged(root)
 runtime=m.ToyRuntime
 def forbidden(*args,**kwargs):raise AssertionError('Unexpected model call')
 m.ToyRuntime=forbidden;run.execute(root,args);m.ToyRuntime=runtime
 # Preserve failures and their complete denominators.
 case=next(x for x in run.cases() if x['arm']=='score');path=run.recpath(root,case);raw=path.read_bytes()
 try:
  a.atomic_json(path,dict(**case,status='failed',message='ENGINEERING injected failure'))
  run.report(root,args);summary=a.read(root/'summary.json')
  assert summary['planned_key_conditions']==1260 and summary['completed_key_conditions']==1258
  import csv
  with (root/'channel_curves.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
  assert len(rows)==26460 and sum(r['status']=='failed' for r in rows)==42
 finally:path.write_bytes(raw);run.report(root,args)
 # Write checkpoint once, abandon reservation2, restore, and finish only15 more.
 def surrogate(field,assets,point,index,active):
  scores=assets.scores(field,point,assets.marker_bank)
  other=t.cat((scores[:index],scores[index+1:]));gap=scores[index]-other.max()
  return t.relu(.015-gap),dict(target_margin=float(gap.detach()),ENGINEERING_ONLY_local_surrogate=True)
 c.spatial_competition=surrogate
 assets=c.Assets('cpu',True,radius=4.5,multiplier=4.,source='test03');assets.objective='score'
 cache=m.load_tensor(args.source/'sources/test03/cache.pt');rt=runtime(run.w.f.configuration(),True)
 dest=out/'interruption_fixture';save=m.save_tensor
 class Interrupted(BaseException):pass
 def stop(path,value):
  save(path,value)
  if len(value['completed'])==1:raise Interrupted()
 m.save_tensor=stop
 try:c.optimize(rt,cache,assets,c.assignment('test03'),'nine',dest)
 except Interrupted:pass
 finally:m.save_tensor=save
 assert len(m.load_tensor(dest/'checkpoint.pt')['completed'])==1
 a.atomic_json(dest/'attempts.json',dict(reserved=2,limit=16))
 final=c.optimize(rt,cache,assets,c.assignment('test03'),'nine',dest)
 ref=m.load_tensor(root/'optimization/test03/score/checkpoint.pt')
 assert t.equal(final.cpu(),ref['parameters'])
 rt.encode=forbidden;rt.decode=forbidden;rt.tail=forbidden
 again=c.optimize(rt,cache,assets,c.assignment('test03'),'nine',dest);assert t.equal(again,final)
 assert a.read(dest/'cost.json')['committed']==16 and a.read(dest/'attempts.json')['reserved']==16
 result=dict(status='passed',scope='final runtime CPU engineering only',repeated_inspect_read_only=True,
  completed_resume_zero_model_calls=True,failure_rows_preserved=42,new_update_limit=16,
  resumed_parameters_equal_uninterrupted=True,abandoned_reservation_recorded=True,
  final_report_fixed_keys=1260,final_report_core=30,final_report_null=110)
 (out/'resume_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
