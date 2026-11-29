"""Execute the shared-writer notebook using the explicit synthetic fixture only."""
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
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    repo=Path(__file__).resolve().parents[2]
    nb=nbformat.read(repo/'notebooks/CEG_WM_AngleSync_Universal_V1_Colab.ipynb',as_version=4)
    cell=next(c for c in nb.cells if c.cell_type=='code')
    cell.source=cell.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
    for old,new in [('/content/angle_sync_universal_v1',str(args.output/'worker')),
        ('/content/drive/MyDrive/CEG-WM/angle-sync-universal-v1/runs',str(args.output/'runs')),
        ('/content/drive/MyDrive/CEG-WM/angle-sync-source-cache-v1',str(args.output/'cache'))]:
        cell.source=cell.source.replace(old,new)
    nb.cells[0].source='# SYNTHETIC ENGINEERING ONLY — NOT GENERALIZATION EVIDENCE\n\n'+nb.cells[0].source
    with tempfile.TemporaryDirectory() as temp:
        kernel=Path(temp)/'angle-sync-universal-qa'; kernel.mkdir()
        (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
            'display_name':'Shared writer engineering','language':'python'}))
        manager=KernelManager(kernel_name='angle-sync-universal-qa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        NotebookClient(nb,km=manager,timeout=240,resources={'metadata':{'path':str(repo)}}).execute()
    nbformat.validate(nb)
    nbformat.write(nb,args.output/'ENGINEERING_ONLY_executed.ipynb')
    print('All shared-writer notebook cells executed with synthetic data; real CUDA/SD3.5 not run.')


if __name__=='__main__':
    main()
