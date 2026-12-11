"""All-cell CPU harness: real budgets/resume, ToyRuntime, disclosed costly-path surrogates."""
import json,sys,tempfile,hashlib
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from build_notebook import REPO,NAME

def main():
 out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
 worker,frozen,driver=(out/x for x in ('worker','frozen','driver'))
 source=Path('/home/richar/.cache/angle-sync-dual-closure-qa-v2/source')
 baseline_base=Path('/mnt/d/CodexData/artifacts/angle-sync-subject-priority-factorial-20261210/notebook/results')
 baseline=Path(json.loads((baseline_base/'latest_run.json').read_text())['root'])
 protected={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
 harness=out/'ENGINEERING_ONLY_harness.py'
 harness.write_text('import sys\nsys.path.insert(0,'+repr(str(driver))+')\nimport run21 as run\noriginal=run.setup\n'+'''
def setup(worker,frozen):
 original(worker,frozen)
 def spatial(field,assets,point,index,active):
  scores=assets.scores(field,point,assets.marker_bank)
  other=run.w.torch.cat((scores[:index],scores[index+1:]));gap=scores[index]-other.max()
  return run.w.torch.relu(.015-gap),dict(target_margin=float(gap.detach()),ENGINEERING_ONLY_local_surrogate=True)
 run.c.spatial_competition=spatial
 run.b.r.old.OFFSETS=(0,)
 run.b.r.CONFIG['coarse_angles']=[0.];run.b.r.CONFIG['coarse_xy']=[0.]
 run.b.r.CONFIG['fine_angles']=[0.];run.b.r.CONFIG['fine_xy']=[0.]
 def scanner(rt,rgb,assets_by_key):
  out={};lattices={}
  for key,assets in assets_by_key.items():
   pp=[]
   for channel in (0,2):
    identity=next(x for x in run.c.assignment('test03')['markers'] if x['channel']==channel)
    pp.append(dict(**identity,marker_index=assets.identity_index(identity['site'],channel),
     coarse_angle=channel,observed_point=run.c.point(identity['site'],1),marker_margin=.2,
     winner_score=.3,runner_score=.1,scan_view_angle=0,sampling_phase=[0,0]))
   out[key]=dict(all_candidates=pp,proposals=pp,raw_candidate_count=2,phase_counts=[],
    reference_seed=dict(observed_origin=[384,384]),observed_size=[768,768])
   lattices[key]=[]
  return out,lattices,dict(vae_encodes=0,seconds=0,scope='ENGINEERING_ONLY injected proposals, not detection')
 run.r.scan_shared=scanner
run.setup=setup
run.main()
''')
 nb=nbformat.read(REPO/'notebooks'/NAME,4)
 nb.cells[1].source="print('ENGINEERING ONLY: ToyRuntime, TRAIN spatial surrogate, synthetic proposals, reduced reference grid')"
 replacements={'/content/angle_sync_objective_ablation_worker':str(worker),'/content/angle_sync_objective_ablation_frozen':str(frozen),
  '/content/angle_sync_objective_ablation_v1':str(driver),'/content/drive/MyDrive/CEG-WM/angle-sync-objective-ablation-v1':str(out/'results'),
  '/content/drive/MyDrive/CEG-WM/angle-sync-confirm-resume-v1/runs/11d258d9f4175b307e9f':str(source),
  '/content/drive/MyDrive/CEG-WM/angle-sync-subject-priority-factorial-v1/runs/957dc03e84795f2fbd49':str(baseline)}
 for cell in nb.cells:
  if cell.cell_type!='code':continue
  for before,after in replacements.items():cell.source=cell.source.replace(before,after)
  cell.source=cell.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
 nb.cells[7].source=nb.cells[7].source.replace("DRIVER_ROOT/'run21.py'",repr(str(harness)))
 with tempfile.TemporaryDirectory() as tmp:
  k=Path(tmp)/'factorialqa';k.mkdir();(k/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Factorial CPU QA',language='python')))
  km=KernelManager(kernel_name='factorialqa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp]))
  try:NotebookClient(nb,km=km,timeout=1800,resources={'metadata':{'path':str(out)}}).execute()
  finally:nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
 root=Path(json.loads((out/'results/latest_run.json').read_text())['root']);summary=json.loads((root/'summary.json').read_text())
 assert summary['completed_new_images']==8 and summary['committed_updates']==128 and summary['completed_reused_images']==4
 assert summary['completed_physical_conditions']==630 and summary['completed_key_conditions']==1260 and summary['completed_backend_key_conditions']==140
 assert summary['core_closure_planned']==30 and summary['null_planned']==110
 costs=json.loads((root/'writer_cost.json').read_text());assert all(x['committed']==x['reserved']==16 for x in costs)
 assert sum(x['logical_calls']['encode'] for x in costs)==3072
 assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha for p,sha in protected.items())
 result=dict(status='passed',scope='CPU engineering only; no SD3.5/GPU results',notebook_cells_executed=len(nb.cells),
  toy_images=8,reused_images=4,committed_updates=128,training_encodes=3072,front_physical=630,front_key_templates=1260,backend_key_templates=140,
  source_unchanged=True,substitutions=['ToyRuntime','TRAIN spatial local surrogate','fixed synthetic proposals','one reference offset'])
 (out/'notebook_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
