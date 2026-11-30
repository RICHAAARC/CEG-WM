"""Execute delivered notebook end-to-end on CPU fixture RGB; no Drive or weights."""
import argparse, ast, base64, hashlib, importlib.util, json, subprocess, sys, tempfile, zlib
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
HERE=Path(__file__).resolve().parent; REPO=HERE.parents[1]
NAME='CEG_WM_AngleSync_048_ZeroRef_FineSearch_Colab.ipynb'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def fixture(worker,source):
    import numpy as np
    from PIL import Image
    spec=importlib.util.spec_from_file_location('fixture_reader',worker/'run_fine.py')
    f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
    f.torch.set_num_threads(2)
    cfg=f.configuration();route=source/f.design()['route']
    f.a.atomic_json(source/'run.json',{'mode':'synthetic_engineering_only','stage':f.s.design()['stage'],
        'design':f.s.design(),'base_config':f.s.j.configuration()})
    f.a.atomic_json(source/'summary.json',{'scope':'CPU fixture only'})
    f.a.atomic_json(route/'summary.json',{'scope':'CPU fixture only'})
    rt=f.m.ToyRuntime(cfg);reader=f.loop.Readers(rt,cfg)
    yy,xx=np.mgrid[:512,:512]
    for i,sid in enumerate(f.design()['source_ids']):
        rng=np.random.default_rng(182+i)
        for j,arm in enumerate(f.loop.ARMS):
            rgb=np.stack([128+30*np.sin(xx/(7+i)+j),128+30*np.cos(yy/(11+j)),128+25*np.sin((xx+yy)/15)],axis=-1)
            rgb=np.uint8(np.clip(rgb+rng.normal(0,1,rgb.shape),0,255));clean=Image.fromarray(rgb)
            p=f.loop.image_path(route,sid,arm);f.m.write_image(p,clean)
            f.a.atomic_json(p.parent/'embedding.json',{'source':sid,'arm':arm,'scope':'CPU synthetic, not a watermark'})
            for angle in f.design()['attack_angles']:
                path=f.loop.case_path(route,sid,arm,angle);attacked=f.b.attack(clean,angle)
                f.m.write_image(path/'attacked.png',attacked)
                direct=reader.both(attacked);oracle=direct if angle==0 else reader.both(f.b.attack(attacked,-angle))
                common={'source':sid,'arm':arm,'attack_angle':angle,'status':'completed','input_sha':f.a.sha(path/'attacked.png')}
                f.a.atomic_json(path/'readout.json',{**common,'direct':direct,'oracle':oracle})
                coarse,_=f.loop.blind_read(attacked,reader.geometry,reader.content)
                f.a.atomic_json(route/'blind'/sid/arm/f'angle_{angle:+03d}'/'result.json',{**common,**coarse})
    rt.close()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True);worker=out/'worker';source=out/'source'
    old={p:sha(p) for p in (REPO/'notebooks').glob('*AngleSync*.ipynb') if p.name!=NAME}
    nb=nbformat.read(REPO/'notebooks'/NAME,4)
    first=next(c for c in nb.cells if c.cell_type=='code')
    assert first.source.strip()=="from google.colab import drive\ndrive.mount('/content/drive')"
    packed=next(c.source for c in nb.cells if c.cell_type=='code' and c.source.startswith('raw=zlib.decompress'))
    encoded=next(x.value for x in ast.walk(ast.parse(packed)) if isinstance(x,ast.Constant) and isinstance(x.value,str) and len(x.value)>1000)
    raw=zlib.decompress(base64.b64decode(encoded));assert hashlib.sha256(raw).hexdigest()==nb.metadata['payload_sha256']
    for name,value in json.loads(raw).items():
        p=worker/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value)
    manifest=json.loads((worker/'frozen_manifest.json').read_text())
    assert all(sha(worker/'frozen_strength'/name)==value for name,value in manifest['files'].items())
    fixture(worker,source)
    protected={p:sha(p) for p in source.rglob('*') if p.is_file()}
    first.source="print('CPU substitute; no Google Drive or model access')"
    for cell in nb.cells:
        if cell.cell_type!='code':continue
        cell.source=cell.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True')
        cell.source=cell.source.replace('/content/angle_sync_ref_fine_v1',str(worker))
        cell.source=cell.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-ref-fine-v1',str(out/'results'))
        cell.source=cell.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-strength-v1/runs/a046a31ccf045d1c3505',str(source))
    with tempfile.TemporaryDirectory() as temp:
        kernel=Path(temp)/'fine-qa';kernel.mkdir()
        (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
            'display_name':'Fine reference CPU QA','language':'python'}))
        km=KernelManager(kernel_name='fine-qa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        NotebookClient(nb,km=km,timeout=600,resources={'metadata':{'path':str(out)}}).execute()
    nbformat.validate(nb);nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
    assert not any(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs)
    root=Path(json.loads((out/'results/latest_run.json').read_text())['root'])
    summary=json.loads((root/'summary.json').read_text())
    assert summary['mode']=='synthetic_engineering_only' and summary['status']=='completed'
    assert summary['completed_conditions']==summary['planned_conditions']==80 and len(summary['comparison'])==20
    assert summary['baseline_score_replay_pass'] and summary['decision_checks']['historical_replay_decisions_equal']
    assert summary['newly_generated_images']==summary['optimization_updates']==0
    result_hashes={p:sha(p) for p in (root/'conditions').rglob('*') if p.is_file()}
    for stage in ('inspect','read','report'):
        r=subprocess.run([sys.executable,str(worker/'run_fine.py'),stage,'--source',str(source),'--base',str(out/'results'),'--synthetic'],capture_output=True,text=True)
        assert r.returncode==0,r.stderr[-3000:]
    assert all(sha(p)==value for p,value in result_hashes.items())
    assert all(sha(p)==value for p,value in protected.items()) and all(sha(p)==value for p,value in old.items())
    validation={'scope':'CPU fixture only, not real model evidence','notebook_cells':len(nb.cells),'completed_conditions':80,
        'comparison_rows':20,'original_payload_hashes_unchanged':True,'old_notebooks_unchanged':True,
        'source_files_unchanged':len(protected),'resume_result_files_unchanged':len(result_hashes),
        'baseline_replay_pass':True,'generation_or_optimizer_called':False,'real_model_executed':False}
    (out/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    print(json.dumps(validation,indent=2))

if __name__=='__main__':main()
