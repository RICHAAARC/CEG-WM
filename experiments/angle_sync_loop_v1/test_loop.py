"""Explicit CPU checks of budget fairness, blind boundaries and stop behavior."""
import ast,base64,importlib.util,json,sys,zlib
from pathlib import Path
import pytest
import torch
import nbformat
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run_loop as x

@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
def test_shared_actual_budget_and_component_scales(dtype):
    torch.manual_seed(39);host=torch.randn(1,16,24,24).to(dtype)
    directions=[torch.randn_like(host).float() for _ in range(3)]
    patches,meta=x.mixtures(host,directions)
    assert all(v<=.012*(1+1e-6) for v in meta['actual_relative_l2'].values())
    alpha=meta['common_component_scale']
    for name,d in zip(x.ARMS[:3],directions):
        assert torch.equal(patches[name],(host.float()+alpha*x.core.unit(d)).to(dtype))
    assert torch.equal(patches['combined'],(host.float()+alpha*sum(x.core.unit(d) for d in directions)).to(dtype))
    assert meta['intended_component_relative_l2']<.008

def test_ties_fail_and_candidate_limit():
    assert x.strict_rank([1.,1.,0.],0)==2
    assert x.top_candidates([1.,1.,1.]+[9.]*32)==[0,1]
    assert not x.content_info([0.]*33)['rank_pass']

@pytest.mark.parametrize('flags,expected,content_calls',[
    ([True,False],'unique',1),([True,True],'ambiguous',0),([False,False],'rejected',0)])
def test_blind_selection_and_independent_resampling(monkeypatch,flags,expected,content_calls):
    original=object();attacks=[];observations=[];contents=[]
    def attack(image,angle):
        assert image is original
        out=object();attacks.append((angle,out));return out
    def geometry(image):
        observations.append(image)
        if len(observations)==1:return {'candidate_angles':[10,-10]}
        return {'reference_pass':flags[len(observations)-2]}
    def content(image):contents.append(image);return {'rank_pass':False}
    monkeypatch.setattr(x.b,'attack',attack)
    result,_=x.blind_read(original,geometry,content)
    assert result['selection_status']==expected and len(contents)==content_calls
    assert [v[0] for v in attacks]==[-10,10]
    if contents:assert contents[0] is attacks[0][1] and result['selected_angle']==10
    assert list(__import__('inspect').signature(x.blind_read).parameters)==['image','read_geometry','read_content']

def test_failed_precheck_does_not_load_model(tmp_path,monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('Model loaded despite failed C0')
    monkeypatch.setattr(x.m,'Runtime',forbidden)
    x.a.atomic_json(tmp_path/'precheck.json',{'gate_pass':False})
    x.run_blind(tmp_path,x.configuration())
    assert x.a.read(tmp_path/'blind_status.json')['status']=='skipped_by_precheck'

def test_gate_uses_proposal_not_all_wrong_key_rank():
    records={}
    both={'geometry':{'candidate_angles':[0,10],'reference_pass':True,'sync_rank35':30},'content':{'rank_pass':True}}
    for arm in x.ARMS:
        for angle in (0,10):records[arm,angle]={'status':'completed','direct':both,'oracle':both}
    assert x.source_gate(records)['pass']
    records['combined',10]={'status':'failed'}
    assert not x.source_gate(records)['pass']

def test_full_blind_stage_and_resume(tmp_path,monkeypatch):
    cfg=x.configuration();x.a.atomic_json(tmp_path/'precheck.json',{'gate_pass':True})
    class FakeReaders:
        def __init__(self,*args):self.calls=0
        def geometry(self,image):
            self.calls+=1
            return {'candidate_angles':[10,0],'reference_pass':self.calls%3==2}
        def content(self,image):return x.content_info([1.]+[0.]*32)
    monkeypatch.setattr(x,'Readers',FakeReaders)
    for sid in cfg['loop']['source_ids']:
        for arm in x.ARMS:
            for angle in cfg['loop']['attack_angles']:
                x.m.write_image(x.case_path(tmp_path,sid,arm,angle)/'attacked.png',x.Image.new('RGB',(32,32),(91,132,179)))
    x.run_blind(tmp_path,cfg,True)
    paths=list((tmp_path/'blind').rglob('result.json'));assert len(paths)==80
    before={p:p.read_bytes() for p in paths}
    assert all(x.a.read(p)['selected_angle']==10 for p in paths)
    def forbidden(*args,**kwargs):raise AssertionError('Completed stage loaded model')
    monkeypatch.setattr(x.m,'ToyRuntime',forbidden)
    x.run_blind(tmp_path,cfg,True)
    assert all(p.read_bytes()==old for p,old in before.items())

def unpack(nb):
    packed=next(c.source for c in nb.cells if c.cell_type=='code' and c.source.startswith('raw=zlib.decompress'))
    value=next(n.value for n in ast.walk(ast.parse(packed)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    return json.loads(zlib.decompress(base64.b64decode(value)))

def test_notebook_freezes_original_payload():
    repo=HERE.parents[1]
    old=unpack(nbformat.read(repo/'notebooks/CEG_WM_AngleSync_FourRoutes_RLWC_MemoryFix_Colab.ipynb',as_version=4))
    nb=nbformat.read(repo/'notebooks/CEG_WM_AngleSync_C0_C1_LimitedLoop_Colab.ipynb',as_version=4);new=unpack(nb)
    assert all(new['frozen/'+name]==text for name,text in old.items())
    assert new['run_loop.py']==(HERE/'run_loop.py').read_text(encoding='utf-8')
    assert next(c.source.strip() for c in nb.cells if c.cell_type=='code')=="from google.colab import drive\ndrive.mount('/content/drive')"
    for c in nb.cells:
        if c.cell_type=='code':compile(c.source,'notebook-cell','exec')
    nbformat.validate(nb)
