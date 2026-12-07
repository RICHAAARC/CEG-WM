"""Regression for mixed candidate/None rows and report-only notebook execution."""
import ast,csv,hashlib,json,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from PIL import Image
import repair_report as repair
from build_notebook import HERE,REPO,NAME

def main():
 out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
 root=out/'fixture';root.mkdir(exist_ok=True);source=out/'source';source.mkdir(exist_ok=True)
 config={'stage':'ABC45_marker_only_four_source_confirmation_v1','sources':repair.SOURCES,'angles':list(range(40,51)),'updates':16,'relative_l2_union':.048}
 repair.save(root/'run.json',{'mode':'sd35_real','config':config,'code':repair.EXPECTED_CODE,'source_run':str(source)})
 records=[]
 for sid in repair.SOURCES:
  for arm in ('marked','unmarked'):
   for angle in config['angles']:
    good=arm=='marked' and 44<=angle<=46
    candidate={'observed_point':[200,384]} if angle%2==0 else None
    r={'case_id':f'{sid}/{arm}/{angle}','source':sid,'arm':arm,'angle':angle,'status':'completed',
     'audit':{'top1':good,'top2':good,'true_margin':.1 if candidate else None,'true_score':.12 if candidate else None,
      'highest_false_location_margin':.05,'maximum_legal_margin':.1 if good else .05,'margin_gap':.05 if candidate else None,
      'correct_candidate':candidate,'strongest_false_location':candidate,'nearest_phase_diagnostics':[],'nominal_target':[200,384]},
     'cost':{'seconds':1,'vae_encodes':16},'peak_allocated_bytes':0,'proposals':[{},{}],'attempt_seconds':1.1}
    repair.save(root/'readout'/r['case_id']/'result.json',r);records.append(r)
  p=root/'images'/sid/'marked.png';p.parent.mkdir(parents=True,exist_ok=True);Image.new('RGB',(512,512),(110,120,130)).save(p)
  repair.save(p.with_name('complete.json'),{'image_sha256':repair.sha(p),'render_seconds':1,'image_persist_seconds':.1,'write_and_render_seconds':20})
  repair.save(root/'optimization'/sid/'cost.json',{'committed':16,'reserved':16,'seconds':16})
  old=source/'ABC_spatial/images'/sid/'unmarked/image.png';old.parent.mkdir(parents=True,exist_ok=True);Image.new('RGB',(512,512),(100,120,130)).save(old)
 repair.save(root/'source_snapshot.json',{str(p):repair.sha(p) for p in source.rglob('*.png')})
 # Reproduce the exact old failure: first row dict filtered away; later None becomes a column.
 oldrows=[]
 for r in records:oldrows.append({k:v for k,v in r['audit'].items() if not isinstance(v,(dict,list))})
 try:
  with (out/'old_broken.csv').open('w',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=list(oldrows[0]));writer.writeheader();writer.writerows(oldrows)
 except ValueError as e:assert 'correct_candidate' in str(e)
 else:raise AssertionError('Regression must reproduce mixed-schema failure')
 for variant in [records,list(reversed(records)),[{**records[0],'status':'failed','message':'retained failure'}]+records[1:]]:
  rows=repair.rows_for(variant);repair.write_csv(out/'union.csv',rows)
  parsed=list(csv.DictReader((out/'union.csv').open()))
  assert len(parsed)==88 and 'correct_candidate' not in parsed[0]
  assert any(x.get('true_margin','')=='' for x in parsed)
 # Compare frozen original summary on these identical JSONs, substituting ONLY safe CSV serialization.
 tree=ast.parse((HERE.parent/'angle_sync_abc45_confirm4_v1/run_capture.py').read_text())
 selected=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('intervals','report')]
 def safe_csv(p,rows):repair.write_csv(p,[{k:v for k,v in row.items() if k not in repair.STRUCTURED} for row in rows])
 ns={'json':json,'read_records':lambda _:records,'c':SimpleNamespace(CONFIG=config),
  'a':SimpleNamespace(read=repair.read,atomic_json=repair.save),'w':SimpleNamespace(b=SimpleNamespace(write_csv=safe_csv)),
  'unchanged':lambda _:True}
 exec(compile(ast.Module(body=selected,type_ignores=[]),'frozen_report','exec'),ns)
 ns['report'](root,None);baseline=repair.read(root/'summary.json')
 protected={p:repair.sha(p) for p in root.rglob('*') if p.is_file()}
 nb=nbformat.read(REPO/'notebooks'/NAME,4)
 nb.cells[1].source="print('Synthetic saved JSON only; no generation, optimization or model calls')"
 for cell in nb.cells:
  if cell.cell_type=='code':
   cell.source=cell.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-abc45-confirm4-v1/runs/ffd7bfbe2b6e5ab82142',str(root))
   cell.source=cell.source.replace('/content/angle_sync_abc45_confirm4_report_repair_v1',str(out/'driver'))
 with tempfile.TemporaryDirectory() as td:
  k=Path(td)/'reportqa';k.mkdir();(k/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Report CPU QA','language':'python'}))
  km=KernelManager(kernel_name='reportqa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[td]))
  NotebookClient(nb,km=km,timeout=180,resources={'metadata':{'path':str(out)}}).execute()
 nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
 new=repair.read(root/'report_repair_v1/summary.json')
 assert all(new[k]==v for k,v in baseline.items()),'Frozen summary changed'
 assert all(repair.sha(p)==h for p,h in protected.items()),'Original evidence overwritten'
 assert new['report_repair']['model_calls']==0 and new['report_repair']['optimization_updates']==0
 result={'mixed_dict_none_failure_reproduced':True,'mixed_rows_both_orders_export':True,'failed_rows_retained':True,
  'missing_scalar_stays_empty':True,'all_frozen_summary_fields_equal':True,'original_evidence_unchanged':True,
  'notebook_cells_executed':len(nb.cells),'fixture_read_conditions':88,'model_calls':0,'optimization_updates':0,
  'scope':'synthetic persisted JSON report regression, not new watermark evidence'}
 repair.save(HERE/'engineering_validation.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
