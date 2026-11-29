"""Execute all delivered cells with an explicit synthetic fixture, in a real kernel."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[2]
    notebook = nbformat.read(repo/"notebooks/CEG_WM_AngleSync_V1_SingleSite_Colab.ipynb", as_version=4)
    first_code = next(cell for cell in notebook.cells if cell.cell_type == "code")
    first_code.source = first_code.source.replace("VALIDATION_ONLY = False", "VALIDATION_ONLY = True")
    first_code.source = first_code.source.replace('Path("/content/angle_sync_v1")', repr(str(args.output/"worker")))
    first_code.source = first_code.source.replace('ROOT = '+repr(str(args.output/"worker")), 'ROOT = Path('+repr(str(args.output/"worker"))+')')
    first_code.source = first_code.source.replace('Path("/content/drive/MyDrive/CEG-WM/angle-sync-feasibility-v1/runs")',
                                                  'Path('+repr(str(args.output/"runs"))+')')
    notebook.cells[0].source = "# SYNTHETIC ENGINEERING EXECUTION — NOT SD3.5 RESULTS\n\n" + notebook.cells[0].source
    with tempfile.TemporaryDirectory() as temp:
        kernel = Path(temp)/"angle-sync-validation"
        kernel.mkdir()
        (kernel/"kernel.json").write_text(json.dumps({"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Angle sync engineering", "language": "python"}))
        manager = KernelManager(kernel_name="angle-sync-validation", kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        NotebookClient(notebook, km=manager, timeout=180, resources={"metadata": {"path": str(repo)}}).execute()
    nbformat.validate(notebook)
    nbformat.write(notebook, args.output/"ENGINEERING_ONLY_executed.ipynb")
    print("All cells executed with synthetic decoder. Actual Colab/CUDA execution remains unverified.")


if __name__ == "__main__":
    main()
