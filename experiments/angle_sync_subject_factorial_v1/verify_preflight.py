"""Execute the real CPU geometry notebook and verify resume preserves completed records."""
import hashlib,json,sys,tempfile
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from build_preflight import ROOT,main as build

def execute(nb, output):
    with tempfile.TemporaryDirectory() as tmp:
        kernel=Path(tmp)/'geometry_cpu';kernel.mkdir()
        (kernel/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Real CPU geometry',language='python')))
        km=KernelManager(kernel_name='geometry_cpu',kernel_spec_manager=KernelSpecManager(kernel_dirs=[tmp]))
        NotebookClient(nb,km=km,timeout=600,resources={'metadata':{'path':str(output)}}).execute()

def main():
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    build()
    path=ROOT/'notebooks/CEG_WM_Subject21_Factorial_Geometry_Preflight_V1_Colab.ipynb'
    nb=nbformat.read(path,4);nbformat.validate(nb)
    execute(nb,out)
    nbformat.write(nb,out/'executed.ipynb')
    roots=list((out/'preflight_local_outputs/runs').iterdir());assert len(roots)==1
    root=roots[0];summary=json.loads((root/'summary.json').read_text())
    assert not summary['geometry_gate'] and summary['completed_new_images']==summary['committed_updates']==0
    assert [(v['capacity_lower'],v['capacity_upper']) for v in summary['sources'].values()]==[(18,18),(15,15)]
    protected={p:(hashlib.sha256(p.read_bytes()).hexdigest(),p.stat().st_mtime_ns) for p in root.glob('*_geometry.json')}
    fresh=nbformat.read(path,4);execute(fresh,out)
    assert all((hashlib.sha256(p.read_bytes()).hexdigest(),p.stat().st_mtime_ns)==old for p,old in protected.items())
    nbformat.write(fresh,out/'resume_executed.ipynb')
    checks=dict(status='passed',scope='actual finite-grid CPU geometry; no model surrogate or GPU',
                cells=len(nb.cells),capacity=[18,15],resume_completed_records_unchanged=True,
                new_watermark_images=0,optimization_updates=0,writer_runtime_implemented=False)
    (out/'checks.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))

if __name__=='__main__':main()
