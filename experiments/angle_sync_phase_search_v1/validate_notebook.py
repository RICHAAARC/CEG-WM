"""Bounded CPU integration QA: all cells, 20 preselected cases, no pretrained models.

The production notebook always plans 240 cases. QA leaves the other 220 explicitly
missing and checks that the production status remains incomplete, never a fake PASS.
"""
import argparse,ast,base64,hashlib,json,shutil,subprocess,sys,tempfile,textwrap,zlib
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_BlindCoordinate_Phase2px_Search_Colab.ipynb'
SOURCE='/content/drive/MyDrive/CEG-WM/angle-sync-blind-coordinate-v1/runs/26ab62de3183517a44f6'
PREVIOUS='/content/drive/MyDrive/CEG-WM/angle-sync-coordinate-check-v1/runs/db97b70fff3b775776f2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--fixture-source',type=Path,required=True);p.add_argument('--fixture-previous',type=Path,required=True);args=p.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True);worker=out/'worker';source=out/'source';previous=out/'previous'
    for src,dst in ((args.fixture_source,source),(args.fixture_previous,previous)):
        if not dst.exists():shutil.copytree(src,dst)
        assert json.loads((dst/'run.json').read_text())['mode']=='synthetic_engineering_only'
    protected={p:sha(p) for parent in (source,previous) for p in parent.rglob('*') if p.is_file()}
    old={p:sha(p) for p in (REPO/'notebooks').glob('*.ipynb') if p.name!=NAME}
    nb=nbformat.read(REPO/'notebooks'/NAME,4)
    encoded=next(n.value for n in ast.walk(ast.parse(nb.cells[4].source)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    raw=zlib.decompress(base64.b64decode(encoded));assert hashlib.sha256(raw).hexdigest()==nb.metadata['payload_sha256']
    for name,value in json.loads(raw).items():
        f=worker/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(value)
    harness=out/'ENGINEERING_ONLY_20_CASES.py'
    harness.write_text('import sys\nsys.path.insert(0,'+repr(str(worker))+')\n'+textwrap.dedent('''
    import run_phase as w
    original=w.read_images
    def bounded(*args):
        all_cases=w.old.cases;selected=[]
        for v in w.old.VARIANTS:
            for ai,arm in enumerate(w.old.ARMS):
                for ki,key in enumerate(('main','wrong')):
                    selected.append((v,w.old.assignments()[(ai+ki)%4],arm,w.old.design()['poses'][(2*ai+ki)%3],key))
        w.old.cases=lambda:selected
        try:return original(*args)
        finally:w.old.cases=all_cases
    w.read_images=bounded
    w.main()
    '''))
    nb.cells[1].source="print('CPU-only QA: 20 predefined cases; no real VAE evidence; production denominator 240 retained')"
    for c in nb.cells:
        if c.cell_type!='code':continue
        c.source=c.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True').replace('/content/angle_sync_phase_search_v1',str(worker))
        c.source=c.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-phase-search-v1',str(out/'results')).replace(SOURCE,str(source)).replace(PREVIOUS,str(previous))
    nb.cells[3].source+='\n'+textwrap.dedent('''
    full_run_command=run_command
    def run_command(command,log=None,env=None):
        command=list(command)
        if len(command)>2 and str(command[1]).endswith('run_phase.py') and command[2]=='read':command[1]=QA_HARNESS
        return full_run_command(command,log,env)
    ''').replace('QA_HARNESS',repr(str(harness)))
    with tempfile.TemporaryDirectory() as temp:
        kernel=Path(temp)/'phase-qa';kernel.mkdir()
        (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Phase CPU QA','language':'python'}))
        km=KernelManager(kernel_name='phase-qa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        NotebookClient(nb,km=km,timeout=3600,resources={'metadata':{'path':str(out)}}).execute()
    nbformat.validate(nb);nbformat.write(nb,out/'ENGINEERING_ONLY_20_CASES_executed.ipynb')
    root=Path(json.loads((out/'results/latest_run.json').read_text())['root']);s=json.loads((root/'summary.json').read_text())
    assert s['mode']=='synthetic_engineering_only' and s['planned_conditions']==240 and s['completed_conditions']==20,s
    assert s['status']=='incomplete' and len(s['missing_or_failed'])==220
    assert all(r['status']=='missing' for r in s['missing_or_failed'])
    records=[json.loads(p.read_text()) for p in root.glob('readout/**/result.json')]
    assert len(records)==20 and all(r['replay']['all_fields_within_tolerance'] for r in records)
    assert all(r['replay']['same_pose_selected_score_max_abs_error'] in (None,0) for r in records)
    assert {r['arm'] for r in records}=={'marker_only','reference_only','content_only','combined','unmarked'}
    assert {r['detector_key'] for r in records}=={'main','wrong'}
    assert s['source_integrity']['unchanged'] and s['newly_generated_images']==s['optimization_updates']==0
    hashes={p:sha(p) for p in root.glob('readout/**/result.json')}
    for stage in ('inspect','read','report'):
        script=harness if stage=='read' else worker/'run_phase.py'
        r=subprocess.run([sys.executable,str(script),stage,'--base',str(out/'results'),'--source',str(source),'--previous',str(previous),'--synthetic'],capture_output=True,text=True)
        assert r.returncode==0,r.stderr[-3000:]
    assert all(sha(p)==v for p,v in hashes.items()) and all(sha(p)==v for p,v in protected.items()) and all(sha(p)==v for p,v in old.items())
    value={'scope':'bounded CPU engineering; no pretrained models','notebook_cells_executed':len(nb.cells),'predeclared_QA_conditions':20,
        'blind_decisions_executed':40,'writer_variants':2,'all_five_arms_and_both_keys_covered':True,
        'production_denominator':240,'unexecuted_QA_conditions_explicitly_missing':220,'full_240_execution_verified':False,
        'selected_baseline_replays_exact':True,'source_files_unchanged':len(protected),'resume_results_unchanged':len(hashes),
        'old_notebooks_unchanged':True,'real_model_executed':False}
    (out/'validation.json').write_text(json.dumps(value,indent=2));print(json.dumps(value,indent=2))

if __name__=='__main__':main()
