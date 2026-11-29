"""Execute every delivered notebook cell in a real kernel using a CPU fixture."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    repo=Path(__file__).resolve().parents[2]
    nb=nbformat.read(repo/"notebooks/CEG_WM_AngleSync_StageB_SeparateAngles_Colab.ipynb",as_version=4)
    cell=next(c for c in nb.cells if c.cell_type=="code")
    cell.source=cell.source.replace("VALIDATION_ONLY = False","VALIDATION_ONLY = True")
    cell.source=cell.source.replace("/content/angle_sync_stage_b_v1",str(args.output/"worker"))
    cell.source=cell.source.replace("/content/drive/MyDrive/CEG-WM/angle-sync-stage-b-v1/runs",str(args.output/"runs"))
    nb.cells[0].source="# SYNTHETIC ENGINEERING ONLY — NOT SD3.5 RESULTS\n\n"+nb.cells[0].source
    with tempfile.TemporaryDirectory() as temp:
        kernel=Path(temp)/"stage-b-qa"; kernel.mkdir()
        (kernel/"kernel.json").write_text(json.dumps({"argv":[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],
            "display_name":"Stage B engineering","language":"python"}))
        manager=KernelManager(kernel_name="stage-b-qa",kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        NotebookClient(nb,km=manager,timeout=240,resources={"metadata":{"path":str(args.output)}}).execute()
    nbformat.validate(nb); nbformat.write(nb,args.output/"ENGINEERING_ONLY_executed.ipynb")
    print("All Stage B cells executed on CPU fixtures. Real SD3.5/CUDA not run.")


if __name__=="__main__": main()
