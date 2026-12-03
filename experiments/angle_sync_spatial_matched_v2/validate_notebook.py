"""Bounded CPU engineering: 4 fixed-16 writers and 40 acquisitions; retain full denominators."""
import argparse,ast,base64,hashlib,json,shutil,subprocess,sys,tempfile,textwrap,zlib
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_SpatialCompetition_MatchedCodes_V2_Colab.ipynb'
SOURCE='/content/drive/MyDrive/CEG-WM/angle-sync-strength-confirm-v1/runs/e83a4c494a1696d0831a'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--fixture-source',type=Path,required=True);args=p.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True);worker=out/'worker';source=out/'source'
    if not source.exists():shutil.copytree(args.fixture_source,source)
    assert json.loads((source/'run.json').read_text())['mode']=='synthetic_engineering_only'
    protected={f:sha(f) for f in source.rglob('*') if f.is_file()}
    old_notebooks={f:sha(f) for f in (REPO/'notebooks').glob('*.ipynb') if f.name!=NAME}
    nb=nbformat.read(REPO/'notebooks'/NAME,4)
    encoded=next(n.value for n in ast.walk(ast.parse(nb.cells[4].source)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    raw=zlib.decompress(base64.b64decode(encoded));assert hashlib.sha256(raw).hexdigest()==nb.metadata['payload_sha256']
    for name,value in json.loads(raw).items():
        f=worker/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(value)
    harness=out/'ENGINEERING_ONLY_BOUNDED.py'
    harness.write_text('import sys\nsys.path.insert(0,'+repr(str(worker))+')\n'+textwrap.dedent('''
    import run_spatial as w
    original_write,original_acquire=w.write,w.acquire
    def bounded_write(*args):
        configs,assignments=w.configurations,w.assignments
        selected=list(zip(configs(),assignments()))
        try:
            for config,assignment in selected:
                w.configurations=lambda c=config:[c]
                w.assignments=lambda x=assignment:[x]
                original_write(*args)
        finally:w.configurations,w.assignments=configs,assignments
    def bounded_acquire(*args):
        cases=w.cases
        selected_sources={c['id']:x['source'] for c,x in zip(w.configurations(),w.assignments())}
        selected=[c for c in cases() if c[1]['source']==selected_sources[c[0]['id']] and c[3]['angle']==c[1]['channel']]
        assert len(selected)==40
        w.cases=lambda:selected
        try:original_acquire(*args)
        finally:w.cases=cases
    w.write,w.acquire=bounded_write,bounded_acquire
    w.main()
    '''))
    nb.cells[1].source="print('CPU engineering only: 4 writer units x 16 steps; 40 read conditions; full production denominators retained')"
    for cell in nb.cells:
        if cell.cell_type!='code':continue
        cell.source=cell.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
        cell.source=cell.source.replace('/content/angle_sync_spatial_matched_v2',str(worker))
        cell.source=cell.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-spatial-matched-v2',str(out/'results')).replace(SOURCE,str(source))
    nb.cells[3].source+='\n'+textwrap.dedent('''
    production_run_command=run_command
    def run_command(command,log=None,env=None):
        command=list(command)
        if len(command)>2 and str(command[1]).endswith('run_spatial.py') and command[2] in ('write','acquire'):
            command[1]=QA_HARNESS
        return production_run_command(command,log,env)
    ''').replace('QA_HARNESS',repr(str(harness)))
    with tempfile.TemporaryDirectory() as temp:
        kernel=Path(temp)/'spatial-qa';kernel.mkdir()
        (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
            'display_name':'Spatial objective CPU QA','language':'python'}))
        km=KernelManager(kernel_name='spatial-qa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        NotebookClient(nb,km=km,timeout=7200,resources={'metadata':{'path':str(out)}}).execute()
    nbformat.validate(nb);nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
    root=Path(json.loads((out/'results/latest_run.json').read_text())['root']);s=json.loads((root/'summary.json').read_text())
    assert s['mode']=='synthetic_engineering_only' and s['status']=='incomplete'
    assert s['planned_optimizer_updates']==256 and s['completed_optimizer_updates']==64
    assert s['planned_output_images']==80 and s['completed_output_images']==20
    assert s['planned_acquisition_conditions']==480 and s['completed_acquisition_conditions']==40
    assert s['completed_refinement_conditions']==0 and len(s['missing_or_failed'])==440
    import csv
    with (root/'response_metrics.csv').open() as stream: responses=list(csv.DictReader(stream))
    assert len(responses)==1440 and sum(r['acquisition_status']=='completed' for r in responses)==120
    with (root/'response_pairs.csv').open() as stream: pairs=list(csv.DictReader(stream))
    residuals=[float(r['delta_gap_decomposition_residual']) for r in pairs if r['delta_gap_decomposition_residual']]
    assert residuals and max(abs(v) for v in residuals)<1e-6
    costs=json.loads((root/'writer_cost.json').read_text())
    assert len(costs)==4 and all(c['completed_updates']==16 for c in costs)
    assert all(c['logical_forward_calls_committed']=={'encode':160,'decode':64,'tail':64} for c in costs)
    assert {c['config'] for c in costs}=={'AB_local','AB_spatial','ABC_local','ABC_spatial'}
    assert sum(c['spatial_score_map_calls_committed'] for c in costs)==64
    result_hashes={f:sha(f) for parent in (root/'acquisition',root/'optimization') for f in parent.rglob('*') if f.is_file()}
    image_hashes={f:sha(f) for f in root.glob('*/images/**/image.png')}
    for stage in ('inspect','write','acquire','refine','report'):
        script=harness if stage in ('write','acquire') else worker/'run_spatial.py'
        r=subprocess.run([sys.executable,str(script),stage,'--base',str(out/'results'),'--source',str(source),'--synthetic'],capture_output=True,text=True)
        assert r.returncode==0,r.stderr[-2500:]
    assert all(sha(f)==v for f,v in result_hashes.items())
    assert all(sha(f)==v for f,v in image_hashes.items())
    assert all(sha(f)==v for f,v in protected.items())
    assert all(sha(f)==v for f,v in old_notebooks.items())
    assert not [o for c in nb.cells if c.cell_type=='code' for o in c.outputs if o.output_type=='error']
    panels=list((root/'blinded_review').glob('*_panel.png'));assert len(panels)==20
    from PIL import Image
    assert all(Image.open(p).size==(916,660) for p in panels)
    validation={'scope':'bounded CPU synthetic engineering, not scientific evidence',
        'notebook_cells_executed':len(nb.cells),'writer_configurations_exercised':4,
        'writer_units_executed':4,'updates_per_executed_writer':16,'total_updates_executed':64,
        'acquisition_conditions_executed':40,'production_acquisition_denominator':480,'missing_conditions_explicit':440,
        'all_four_routes_five_arms_two_keys_exercised':True,'refinement_conditions_executed':0,
        'resume_results_and_images_unchanged':True,'source_files_unchanged':len(protected),
        'old_notebooks_unchanged':True,'anonymous_panels_checked':20,'real_model_executed':False,
        'response_rows_with_fixed_denominators':len(responses),'complete_response_rows':120,
        'paired_gap_decomposition_checked':len(residuals)}
    (out/'validation.json').write_text(json.dumps(validation,indent=2));print(json.dumps(validation,indent=2))
if __name__=='__main__':main()
