"""Full notebook CPU surrogate; all three strengths retain 16 updates per source."""
import argparse,json,subprocess,sys,tempfile
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
import run_strength as x

def fixtures(out):
    source=out/'source_fixture';previous=out/'previous_fixture';cfg=x.j.configuration()
    rows=[{'id':sid,'seed':193+i,'prompt':'A natural landscape, engineering fixture only.'} for i,sid in enumerate(x.design()['source_ids'])]
    x.a.atomic_json(source/'run.json',{'mode':'synthetic_engineering_only','stage':cfg['loop']['source_stage'],'config':cfg,'sources':rows})
    x.m.prepare_sources(cfg,rows,source,x.a.atomic_json,True)
    x.a.atomic_json(previous/'run.json',{'mode':'synthetic_engineering_only','stage':cfg['joint']['stage'],'config':cfg,
        'content_keys':x.loop.content_keys(cfg),'geometry_keys':list(x.b.READER_KEYS),'fixture_only':'Prior images are fixed-carrier CPU placeholders, not original joint evidence'})
    rt=x.m.ToyRuntime(cfg)
    for row in rows:
        sid=row['id'];cache=x.m.load_tensor(source/'sources'/sid/'cache.pt');z=cache['z18']
        with x.torch.no_grad():
            patches,allocation=x.j.joint_patches(x.j.fixed_initialization(cfg,'cpu'),x.core.crop(z,24),cfg)
            clean=x.core.to_image(rt.decode(rt.tail(z,cache)))
            for arm in x.loop.ARMS:
                image=clean if arm=='unmarked' else x.core.to_image(rt.decode(rt.tail(x.core.insert(z,patches[arm]),cache)))
                p=x.loop.image_path(previous/'joint',sid,arm);x.m.write_image(p,image)
                x.a.atomic_json(p.parent/'embedding.json',{'source':sid,'arm':arm,'relative_l2_actual':0 if arm=='unmarked' else allocation['actual_relative_l2'][arm],
                    'quality':None if arm=='unmarked' else x.m.image_quality(clean,image),'fixture_only':True})
    return source,previous

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output
    out.mkdir(parents=True,exist_ok=True);source,previous=fixtures(out)
    inputs={p:p.read_bytes() for folder in (source,previous) for p in folder.rglob('*') if p.is_file()}
    repo=Path(__file__).resolve().parents[2]
    old={p:p.read_bytes() for p in (repo/'notebooks').glob('*AngleSync*.ipynb') if 'Strength_NoMSE' not in p.name}
    nb=nbformat.read(repo/'notebooks/CEG_WM_AngleSync_Strength_NoMSE_Colab.ipynb',as_version=4)
    next(c for c in nb.cells if c.cell_type=='code').source="print('CPU fixture only; no remote Drive/GPU')"
    for c in nb.cells:
        if c.cell_type=='code':
            c.source=c.source.replace('VALIDATION_ONLY = False','VALIDATION_ONLY = True').replace('/content/angle_sync_strength_v1',str(out/'worker'))
            c.source=c.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-strength-v1',str(out/'results'))
            c.source=c.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-w-confirm-v1/runs/5ca70e5954cbfb467115',str(source))
            c.source=c.source.replace('/content/drive/MyDrive/CEG-WM/angle-sync-joint-loop-v1/runs/818e126b9acc45fc9183',str(previous))
    with tempfile.TemporaryDirectory() as temp:
        kernel=Path(temp)/'strength-qa';kernel.mkdir()
        (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Strength QA','language':'python'}))
        km=KernelManager(kernel_name='strength-qa',kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        NotebookClient(nb,km=km,timeout=2400,resources={'metadata':{'path':str(out)}}).execute()
    root=Path(json.loads((out/'results/latest_run.json').read_text())['root']);s=json.loads((root/'summary.json').read_text())
    assert s['mode']=='synthetic_engineering_only' and s['completed_new_updates']==192 and not s['update_gaps']
    assert all(r['completed_output_images']==20 and r['precheck']['completed_cases']==80 for r in s['routes'])
    assert all(r['blind']['status']=='skipped_by_precheck' for r in s['routes'])
    assert s['source_integrity']['unchanged'] and s['quality_review']['available']==80 and s['selected_strength'] is None
    assert all('quality_screen_pass' not in r and 'quality_screen_pass' not in r['precheck'] for r in s['routes'])
    assert all(p.read_bytes()==v for p,v in inputs.items()) and all(p.read_bytes()==v for p,v in old.items())
    protected={p:p.read_bytes() for p in root.rglob('*') if p.is_file() and (p.suffix in ('.pt','.png') or p.name in ('readout.json','embedding.json','allocation.json','private_review_mapping.json','ratings.csv'))}
    for stage in ('write','precheck','blind','report'):
        r=subprocess.run([sys.executable,str(out/'worker/run_strength.py'),stage,'--base',str(out/'results'),'--source',str(source),'--previous',str(previous),'--synthetic'],capture_output=True,text=True)
        assert r.returncode==0,r.stderr[-3000:]
    assert all(p.read_bytes()==v for p,v in protected.items())
    nbformat.validate(nb);nbformat.write(nb,out/'ENGINEERING_ONLY_executed.ipynb')
    x.a.atomic_json(out/'validation.json',{'scope':'CPU engineering only','updates':192,'C0_conditions':320,'image_files':80,
        'review_items':80,'no_auto_strength_selection':True,'resume_and_input_protection_passed':True})
    print('Run-all passed: 192 CPU updates, 320 C0 cases, 80 image/review items; no PSNR gate or automatic selection; resume passed.')
if __name__=='__main__':main()
