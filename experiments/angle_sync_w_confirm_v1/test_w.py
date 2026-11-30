"""Explicit engineering checks only. No real model download or GPU selection."""
import ast,base64,hashlib,json,zlib
from pathlib import Path
import pytest
import torch
import run_w as w

def test_frozen_configuration_sources_and_keys():
    cfg,rows=w.configuration();old=w.m.config()
    for key in ('image_size','patch_size','downsample','generation_steps','injection_step_zero_based','guidance_scale','relative_l2','W'):
        assert cfg[key]==old[key]
    assert len(rows)==12 and len({r['seed'] for r in rows})==12
    assert len(cfg['angles'])==27 and set(old['angles'])<=set(cfg['angles'])
    assert len(set(w.angle_file(x) for x in cfg['angles']))==27
    assert len(w.new_keys(cfg))==128
    assert w.m.optimize_w.__globals__['core'] is w.core

def test_original_35_scores_unchanged():
    torch.set_num_threads(2);cfg,_=w.configuration()
    extended=w.ExtendedReader(cfg,'cpu');old=w.m.carrier_bank(cfg,'cpu')
    x=torch.randn(2,16,24,24)
    assert torch.equal(extended(x)[:,:35],old(x))
    assert extended(x).shape==(2,163)
    assert len(w.GROUPS['131'])==131 and len(set(w.GROUPS['163']))==163

def test_incomplete_curves_and_strict_rank_ties():
    scores=[0.]*163;scores[0]=1;scores[35]=1
    assert w.ranks(scores,0)=={'3':1,'35':1,'131':2,'163':2}
    good={-11:scores,-10:scores}
    assert not w.curve_metrics(good,0,-10,[-11,-10,-9])['peak_correct']
    assert w.curve_metrics(good,0,-10,[-11,-10])['peak_correct']
    assert not w.curve_metrics(good,0,-10,[-11,-10])['peak_exact']

def test_empty_report_has_fixed_denominators_and_no_success(tmp_path):
    root,cfg,identity=w.initialize(tmp_path,True);summary=w.summarize(root,cfg,identity)
    assert summary['planned_unique_conditions']==2*11*27
    for r in summary['routes']:
        assert r['status']=='not_executed' and r['metrics']['dense']['peak_correct'] is None
        assert len(r['missing_conditions'])==2*6*27
    assert all(r['completed']==0 and r['rank163_first'] is None for r in summary['offset_comparison'])

def test_no_cache_no_model_and_orphan_png_not_complete(tmp_path,monkeypatch):
    root,cfg,identity=w.initialize(tmp_path,True)
    def forbidden(*a,**kw):raise AssertionError('No model should load')
    monkeypatch.setattr(w.m,'ToyRuntime',forbidden)
    with pytest.raises(FileNotFoundError):w.write_sources(root,cfg,identity,True)
    with pytest.raises(FileNotFoundError):w.evaluate(root,cfg,identity,True)
    arm=w.b.arms()[1];path=w.image_path(root,'W','new01',arm);path.parent.mkdir(parents=True);path.touch()
    assert not w.written(root,'W','new01',arm)

def test_dense_peak_and_offsets_computed_from_scores(tmp_path):
    root,cfg,identity=w.initialize(tmp_path,True)
    arm=next(a for a in w.b.arms() if a['id']=='prerotated_-10')
    rows=[]
    for angle in cfg['angles']:
        sc=[-.1]*163;sc[0]=1-abs(angle+9.5)/20
        rows.append({'angle':angle,'scores':sc,'status':'completed'})
    path=w.evaluation_path(root,'W','new01',arm);w.a.atomic_json(path,{'rows':rows})
    out=w.summarize(root,cfg,identity);r=out['routes'][1]
    assert r['metrics']['dense']['peak_correct']==1 and r['metrics']['dense']['peak_exact']==0
    assert r['metrics']['coarse']['peak_exact']==1
    off=next(x for x in out['offset_comparison'] if x['route']=='W' and x['scope']=='nonzero_prerotated' and x['offset']==.5)
    assert off['planned']==4 and off['completed']==1 and off['rank163_first']==1
    assert r['status']=='incomplete'

def test_notebook_freezes_previous_payload():
    import nbformat
    repo=Path(__file__).resolve().parents[2]
    old=nbformat.read(repo/'notebooks/CEG_WM_AngleSync_FourRoutes_RLWC_MemoryFix_Colab.ipynb',as_version=4)
    new=nbformat.read(repo/'notebooks/CEG_WM_AngleSync_W_12Sources_Offsets_Colab.ipynb',as_version=4)
    def unpack(nb):
        cell=next(c.source for c in nb.cells if c.cell_type=='code' and c.source.startswith('raw=zlib.decompress'))
        s=next(x.value for x in ast.walk(ast.parse(cell)) if isinstance(x,ast.Constant) and isinstance(x.value,str) and len(x.value)>1000)
        return json.loads(zlib.decompress(base64.b64decode(s)))
    before,after=unpack(old),unpack(new)
    assert all(after['frozen/'+name]==text for name,text in before.items())
    assert not any('run_stage(' in c.source and "'L'" in c.source for c in new.cells if c.cell_type=='code')
