"""Regression against real SAVED readouts; report-only, no model execution."""
import ast,csv,hashlib,importlib.util,json,sys,tempfile
from pathlib import Path
from types import SimpleNamespace
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from build_report_repair import HERE,REPO,NAME

def main():
 source=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=True)
 nb=nbformat.read(REPO/'notebooks'/NAME,4)
 nb.cells[1].source="print('Report-only validation using real saved readouts; no model loaded')"
 for cell in nb.cells:
  if cell.cell_type=='code':
   cell.source=cell.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-two-copy-crop-v1/runs/78c0152c79123390fae2',str(source))
   cell.source=cell.source.replace('/content/two_copy_report_repair_v1.py',str(out/'report_repair.py'))
 with tempfile.TemporaryDirectory() as temp:
  k=Path(temp)/'reportqa';k.mkdir();(k/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'CPU saved report QA','language':'python'}))
  km=KernelManager(kernel_name='reportqa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
  NotebookClient(nb,km=km,timeout=900,resources={'metadata':{'path':str(out)}}).execute()
 nbformat.write(nb,out/'executed_report_repair.ipynb')
 report=source/'report_repair_v1';summary=json.loads((report/'summary.json').read_text())
 assert summary['status']=='completed' and summary['completed_new_images']==6 and summary['committed_updates']==96
 assert summary['completed_physical_conditions']==32 and summary['completed_key_mode_conditions']==128 and summary['content_path_rows']==384
 rows=list(csv.DictReader((report/'paired_readout.csv').open()));assert len(rows)==128
 assert len({(x['case_id'],x['key'],x['mode']) for x in rows})==128
 cfg=json.loads((source/'run.json').read_text())['config'];actual=[];selected_with_true_visible=0
 for path in sorted((source/'readout').glob('*/*/*/result.json')):
  rec=json.loads(path.read_text());assert rec['status']=='completed';actual.append(rec)
  for key in ('main','wrong'):
   for mode in ('single','dual'):
    row=next(x for x in rows if x['case_id']==rec['case_id'] and x['key']==key and x['mode']==mode)
    det=rec['detections'][key];selected=det['audit']['modes'][mode]['selected']
    for route in ('direct','blind','oracle'):assert (row[route+'_accept']=='True')==det[route]['decisions'][mode]['accepted']
    assert (row['strict_full_chain']=='True')==det['audit']['modes'][mode]['strict_full_chain']
    assert json.loads(row['true_visible'])==det['audit']['true_visible']
    if selected and 'true_visible' in selected:
     selected_with_true_visible+=1
     try:{}.update(true_visible='explicit',**selected)
     except TypeError:pass
     else:raise AssertionError('Expected old duplicate-key regression not reproduced')
 assert selected_with_true_visible>0
 # Exercise the fixed future runner's reporting directly without setup/model imports.
 spec=importlib.util.spec_from_file_location('report_only_future_runner',HERE/'run_copies.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 import report_repair as helper
 module.c=SimpleNamespace(CONFIG=cfg,CASES=cfg['cases'],THRESHOLD=cfg['content_threshold'])
 module.records=lambda root:actual;module.unchanged=lambda root:True;module.base=SimpleNamespace(write_csv=helper.write_csv);module.a=helper.a
 future=out/'future_report_branch';future.mkdir(exist_ok=True);module.report(future,None)
 future_rows=list(csv.DictReader((future/'paired_readout.csv').open()))
 assert {(x['case_id'],x['key'],x['mode']):x for x in future_rows}=={(x['case_id'],x['key'],x['mode']):x for x in rows}
 imported=[n.module or '' for n in ast.walk(ast.parse((HERE/'report_repair.py').read_text())) if isinstance(n,ast.ImportFrom)]
 imported += [v.name for n in ast.walk(ast.parse((HERE/'report_repair.py').read_text())) if isinstance(n,ast.Import) for v in n.names]
 assert not any(x.startswith(('torch','diffusers','transformers','run_copies','copy_method')) for x in imported)
 # Re-running repair is idempotent and source protection still holds.
 import subprocess
 before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in report.rglob('*') if p.is_file()}
 subprocess.run([sys.executable,str(HERE/'report_repair.py'),'--source',str(source)],check=True)
 assert all(hashlib.sha256(p.read_bytes()).hexdigest()==h for p,h in before.items())
 result={'scope':'report-only regression on real saved32 conditions, not new model/GPU execution','notebook_cells_executed':len(nb.cells),
  'physical_conditions':32,'key_mode_conditions':128,'content_paths':384,'committed_updates_preserved':96,
  'old_duplicate_key_reproduced_on_selected_records':selected_with_true_visible,'all_saved_acceptance_and_strict_decisions_unchanged':True,
  'future_runner_report_branch_matches_repair':True,'protected_source_files':summary['report_repair']['protected_files'],
  'source_unchanged':summary['source_unchanged'],'idempotent_repeat':True,'model_calls':0,'optimization_updates':0,'newly_generated_images':0}
 (HERE/'report_repair_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
