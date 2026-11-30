"""Execute every delivered cell on external synthetic input; no downloads or model calls."""
import argparse,json,sys,tempfile
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
import torch
import run as m
from runtime import ToyRuntime
import core
NAME='CEG_WM_AngleSync_FourRoutes_RLWC_MemoryFix_Colab.ipynb'

def fixture(path):
    path.mkdir(parents=True,exist_ok=True)
    if (path/'run.json').exists() and len(list(path.glob('*/*/*/complete.json')))==312:return
    cfg=m.config();rt=ToyRuntime(cfg);bank=m.carrier_bank(cfg)
    m.a.atomic_json(path/'run.json',{'mode':'engineering_only','fixture':'four_route_512_RGB'})
    for source in [r for r in m.sources(True) if r['split']=='pilot_dev']:
        z=torch.randn((1,16,64,64),generator=torch.Generator().manual_seed(source['seed']))*.1
        for arm in m.b.arms():
            marked=z.clone()
            if arm['channel'] is not None:
                idx=core.CHANNELS.index(arm['channel']);patch=core.crop(z,24)
                delta=core.budget_direction(core.rotate(bank.carriers[idx:idx+1],arm['pre_angle']),patch)
                marked=core.insert(marked,patch+delta)
            im=core.to_image(rt.decode(marked))
            for angle in cfg['angles']:
                dest=path/source['id']/arm['id']/m.b.angle_name(angle);dest.mkdir(parents=True,exist_ok=True)
                attacked=m.b.attack(im,angle);attacked.save(dest/'attacked.png')
                scores=m.read_rgb(rt,attacked,bank)
                m.a.atomic_json(dest/'readback.json',{'scores':scores})
                m.a.record(dest,'complete.json',['attacked.png','readback.json'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--source',type=Path);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    source=args.source or args.output/'source_fixture';fixture(source)
    before={str(p.relative_to(source)):m.a.sha(p) for p in source.rglob('*') if p.is_file()}
    repo=Path(__file__).resolve().parents[2]
    nb=nbformat.read(repo/'notebooks'/NAME,as_version=4)
    nb.cells[0].source='# ENGINEERING ONLY; TOY MODELS\n'+nb.cells[0].source
    first=next(c for c in nb.cells if c.cell_type=='code');first.source="print('Engineering fixture: Drive mount bypassed')"
    for cell in nb.cells:
        if cell.cell_type!='code':continue
        cell.source=cell.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True').replace('/content/angle_sync_four_v1',str(args.output/'worker')).replace('/content/drive/MyDrive/CEG-WM/angle-sync-four-routes-v1',str(args.output/'results')).replace('/content/drive/MyDrive/CEG-WM/angle-sync-stage-b-v1/runs/bbc0aff48318fe805c79',str(source))
    with tempfile.TemporaryDirectory() as temp:
        kernel=Path(temp)/'four-qa';kernel.mkdir()
        (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Four routes QA','language':'python'}))
        km=KernelManager(kernel_name='four-qa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        NotebookClient(nb,km=km,timeout=1200,resources={'metadata':{'path':str(args.output)}}).execute()
    after={str(p.relative_to(source)):m.a.sha(p) for p in source.rglob('*') if p.is_file()}
    assert before==after,'Source modified'
    root=Path(m.a.read(args.output/'results/latest_run.json')['root'])
    summary=m.a.read(root/'summary.json')
    assert summary['mode']=='synthetic_engineering_only'
    for row in summary['routes']:
        assert row['status']=='completed',(row['route'],row['split'],row['missing_conditions'][:2])
        assert row['completed_conditions']==row['planned_conditions']
    nbformat.validate(nb);nbformat.write(nb,args.output/'ENGINEERING_ONLY_executed.ipynb')
    print('All delivered cells completed on toy models; every fixed denominator complete; source unchanged. No real GPU result.')
if __name__=='__main__':main()
