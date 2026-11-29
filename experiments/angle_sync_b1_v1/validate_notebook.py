"""Create external CPU fixtures, then verify B1 only reads them in a full notebook run."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
import b1


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    b1.torch.set_num_threads(2)
    source,cfg,_=b1.b.initialize(args.output/"synthetic_input",synthetic=True)
    b1.b.synthetic_generate(source,cfg) # External test harness only; not part of the delivered B1 entrypoint.
    before={str(p.relative_to(source)):b1.a.sha(p) for p in source.rglob("*") if p.is_file()}
    repo=Path(__file__).resolve().parents[2]
    nb=nbformat.read(repo/"notebooks/CEG_WM_AngleSync_B1_ReadersOnly_Colab.ipynb",as_version=4)
    cell=next(c for c in nb.cells if c.cell_type=="code")
    cell.source=cell.source.replace("VALIDATION_ONLY = False","VALIDATION_ONLY = True")
    cell.source=cell.source.replace("/content/angle_sync_b1_v1",str(args.output/"worker"))
    cell.source=cell.source.replace("/content/drive/MyDrive/CEG-WM/angle-sync-b1-v1/runs",str(args.output/"runs"))
    cell.source=cell.source.replace("/content/drive/MyDrive/CEG-WM/angle-sync-stage-b-v1/runs/bbc0aff48318fe805c79",str(source))
    nb.cells[0].source="# SYNTHETIC ENGINEERING ONLY — NOT REAL B1 RESULTS\n\n"+nb.cells[0].source
    with tempfile.TemporaryDirectory() as temp:
        kernel=Path(temp)/"b1-qa"; kernel.mkdir()
        (kernel/"kernel.json").write_text(json.dumps({"argv":[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],
            "display_name":"B1 engineering","language":"python"}))
        manager=KernelManager(kernel_name="b1-qa",kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        NotebookClient(nb,km=manager,timeout=300,resources={"metadata":{"path":str(args.output)}}).execute()
    after={str(p.relative_to(source)):b1.a.sha(p) for p in source.rglob("*") if p.is_file()}
    assert before==after,"B1 modified input fixtures"
    nbformat.validate(nb); nbformat.write(nb,args.output/"ENGINEERING_ONLY_executed.ipynb")
    print("All B1 cells executed. Input fixture hashes unchanged. Real image VAE comparison not run.")


if __name__=="__main__": main()
