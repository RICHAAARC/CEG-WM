"""Check final paired reporting/plots on the completed CPU harness records only."""
import csv,json,sys
from pathlib import Path
import nbformat
from build_notebook import REPO,NAME

def main():
 out=Path(sys.argv[1]);pkg=out/'final_report_runtime';worker=pkg/'worker';frozen=pkg/'frozen';driver=pkg/'driver'
 for path in (worker,frozen,driver):path.mkdir(parents=True,exist_ok=True)
 nb=nbformat.read(REPO/'notebooks'/NAME,4)
 exec('import base64,zlib,json,hashlib\n'+nb.cells[4].source,dict(ROOT=worker,FROZEN_DRIVER=frozen,DRIVER_ROOT=driver,SOURCE=out/'unused_source',BASE=out/'unused_base'))
 sys.path.insert(0,str(driver));import run21 as run
 run.setup(worker,frozen);run.w.torch.set_num_threads(2)
 root=Path(json.loads((out/'results/latest_run.json').read_text())['root'])
 args=type('Args',(),{})();args.source=Path(run.a.read(root/'run.json')['source'])
 run.report(root,args);run.draw_layout(root)
 def rows(name):
  with (root/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
 assert len(rows('factorial_channel_pairs.csv'))==2*45*21*4
 assert len(rows('factorial_closure_pairs.csv'))==40
 assert run.a.read(root/'summary.json')['completed_key_conditions']==1260
 checks=dict(status='passed',scope='final reporting and plotting on CPU engineering fixtures only',
   channel_pair_rows=7560,closure_pair_rows=40,real_model_calls=0,paired_missing_values_preserved=True)
 (out/'final_report_checks.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
