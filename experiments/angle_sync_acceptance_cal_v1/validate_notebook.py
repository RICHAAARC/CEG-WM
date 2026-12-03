"""Bounded CPU execution of every delivery cell. Never a real-model result."""
import argparse,ast,base64,hashlib,json,subprocess,sys,tempfile,textwrap,zlib
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
NAME='CEG_WM_MatchedSpatial_AcceptanceCalibration_V1_Colab.ipynb'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True);worker=out/'worker';development=out/'development'
    development.mkdir(exist_ok=True)
    old={f:sha(f) for f in (REPO/'notebooks').glob('*.ipynb') if f.name!=NAME}
    nb=nbformat.read(REPO/'notebooks'/NAME,4)
    encoded=next(n.value for n in ast.walk(ast.parse(nb.cells[4].source)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    raw=zlib.decompress(base64.b64decode(encoded));assert sha_bytes(raw)==nb.metadata['payload_sha256']
    for name,value in json.loads(raw).items():
        path=worker/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(value)
    harness=out/'ENGINEERING_ONLY_BOUNDED.py'
    harness.write_text('import sys\nsys.path.insert(0,'+repr(str(worker))+')\n'+textwrap.dedent('''
    import run_calibration as w
    original_write,original_read=w.write,w.read
    def bounded_write(*args):
        assignments=w.assignments
        try:
            w.assignments=lambda:assignments()[:1]
            original_write(*args)
        finally:w.assignments=assignments
    def bounded_read(*args):
        cases=w.cases
        selected=[c for c in cases() if c['source']=='cal01' and c['pose']['angle']==-10]
        assert len(selected)==10
        try:
            w.cases=lambda:selected
            original_read(*args)
        finally:w.cases=cases
    w.write,w.read=bounded_write,bounded_read
    w.main()
    '''))
    nb.cells[1].source="print('CPU synthetic engineering only; 2 writer units, 32 updates, 10 reads; full denominators retained')"
    for cell in nb.cells:
        if cell.cell_type!='code':continue
        cell.source=cell.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
        cell.source=cell.source.replace('/content/angle_sync_acceptance_cal_v1',str(worker))
        cell.source=cell.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-acceptance-cal-v1',str(out/'results'))
        cell.source=cell.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-spatial-matched-v2/runs/d3134c13172d2ad3fb6f',str(development))
    nb.cells[3].source+='\n'+textwrap.dedent('''
    production_run_command=run_command
    def run_command(command,log=None,env=None):
        command=list(command)
        if len(command)>2 and str(command[1]).endswith('run_calibration.py') and command[2] in ('write','read'):
            command[1]=QA_HARNESS
        return production_run_command(command,log,env)
    ''').replace('QA_HARNESS',repr(str(harness)))
    with tempfile.TemporaryDirectory() as temp:
        kernel=Path(temp)/'cal-qa';kernel.mkdir()
        (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
            'display_name':'CAL CPU QA','language':'python'}))
        km=KernelManager(kernel_name='cal-qa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        NotebookClient(nb,km=km,timeout=3600,resources={'metadata':{'path':str(out)}}).execute()
    nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
    root=Path(json.loads((out/'results/latest_run.json').read_text())['root']);summary=json.loads((root/'summary.json').read_text())
    assert summary['status']=='incomplete_no_threshold' and summary['mode']=='synthetic_engineering_only'
    assert summary['completed_sources']==24 and summary['completed_updates']==32
    assert summary['completed_output_images']==10 and summary['completed_conditions']==10
    assert len(summary['missing_or_failed'])==710 and summary['frozen_threshold'] is None
    assert not (root/'frozen_acceptance.json').exists() and not (root/'development_gate.json').exists()
    costs=json.loads((root/'writer_cost.json').read_text())
    assert len(costs)==2 and all(c['completed_updates']==16 for c in costs)
    assert all(c['logical_forward_calls_committed']=={'encode':160,'decode':64,'tail':64} for c in costs)
    protected={f:sha(f) for parent in (root/'sources',root/'null_readout',root/'optimization') for f in parent.rglob('*') if f.is_file()}
    for stage in ('prepare','write','read','report'):
        script=harness if stage in ('write','read') else worker/'run_calibration.py'
        r=subprocess.run([sys.executable,str(script),stage,'--base',str(out/'results'),'--development',str(development),'--synthetic'],capture_output=True,text=True)
        assert r.returncode==0,r.stderr[-3000:]
    assert all(sha(f)==v for f,v in protected.items()) and all(sha(f)==v for f,v in old.items())
    assert not [o for c in nb.cells if c.cell_type=='code' for o in c.outputs if o.output_type=='error']
    validation={'scope':'bounded synthetic engineering; no model weights/GPU experiment',
        'notebook_cells_executed':len(nb.cells),'completed_writer_units':2,'updates':32,'completed_reads':10,
        'retained_condition_denominator':720,'explicit_missing':710,'incomplete_calibration_blocks_threshold':True,
        'resume_files_unchanged':len(protected),'old_notebooks_unchanged':True,'real_model_executed':False}
    (out/'validation.json').write_text(json.dumps(validation,indent=2));print(json.dumps(validation,indent=2))
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
if __name__=='__main__':main()
