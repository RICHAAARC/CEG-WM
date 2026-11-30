"""Explicit CPU checks; no real-model execution."""
import ast,base64,json,sys,zlib
from pathlib import Path
import pytest
import torch
import nbformat
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import run_joint as x
torch.set_num_threads(2)

def cache():
    z=torch.randn(1,16,64,64)*.15
    return {'z18':z,'z0':z+.003*torch.tanh(z)}

def test_initialization_and_disjoint_training_keys():
    cfg=x.configuration();first=x.fixed_initialization(cfg,'cpu');torch.manual_seed(319)
    assert torch.equal(first,x.fixed_initialization(cfg,'cpu'))
    assert first.shape==(3,16,24,24)
    g,c=x.training_keys(cfg)
    assert len(g)==11 and len(c)==9
    assert not set(g[3:]+c[1:])&(set(x.b.READER_KEYS)|set(x.loop.content_keys(cfg)))
    assert sum(map(len,x.VIEWS.values()))==10

@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
def test_joint_stored_budget(dtype):
    cfg=x.configuration();host=torch.randn(1,16,24,24).to(dtype)
    patches,metadata=x.joint_patches(x.fixed_initialization(cfg,'cpu'),host,cfg)
    assert all(v<=.012*(1+1e-6) for v in metadata['actual_relative_l2'].values())
    assert metadata['no_independent_component_renormalization']

def test_split_backprop_matches_direct_gradient():
    cfg=x.configuration();rt=x.m.ToyRuntime(cfg);data=cache();banks=x.training_banks(cfg,'cpu')
    clean=rt.decode(rt.tail(data['z18'],data)).detach()
    split=torch.nn.Parameter(x.fixed_initialization(cfg,'cpu'))
    logs=x.accumulate_update(rt,data,split,banks,cfg,clean)
    direct=torch.nn.Parameter(split.detach().clone());loss=0
    for arm,views in x.VIEWS.items():
        patches,_=x.joint_patches(direct,x.core.crop(data['z18'],24),cfg)
        rgb=x.core.quantize_ste(rt.decode(rt.tail(x.core.insert(data['z18'],patches[arm]),data)))
        for angles in views:
            patch=x.core.crop(rt.encode(x.view_rgb(rgb,angles)),24)
            g,c=(bank(patch)[0] for bank in banks)
            loss=loss+x.view_loss(g,c,arm,angles,cfg)[0]/10
        loss=loss+(100*(rgb-clean).square().mean()+100*x.core.crop(rgb-clean,192).square().mean())/4
    loss.backward()
    torch.testing.assert_close(split.grad,direct.grad,atol=2e-8,rtol=2e-4)
    assert all(v>0 for v in split.grad.flatten(1).norm(dim=1)) and len(logs)==14

def test_exactly_sixteen_total_updates_and_resume(tmp_path,monkeypatch):
    cfg=x.configuration();rt=x.m.ToyRuntime(cfg);data=cache();calls=[]
    def cheap(rt,cache,param,banks,cfg,clean):
        calls.append(1);param.square().mean().backward();return {'fixture':True}
    monkeypatch.setattr(x,'accumulate_update',cheap)
    x.optimize(rt,data,cfg,tmp_path,())
    assert len(calls)==16 and x.a.read(tmp_path/'optimization.json')['completed_updates']==16
    before=(tmp_path/'checkpoint.pt').read_bytes();x.optimize(rt,data,cfg,tmp_path,())
    assert len(calls)==16 and (tmp_path/'checkpoint.pt').read_bytes()==before

def test_reserved_interrupted_update_cannot_be_replaced(tmp_path,monkeypatch):
    x.a.atomic_json(tmp_path/'attempts.json',{'reserved':1,'limit':16})
    def forbidden(*args):raise AssertionError('Replacement update attempted')
    monkeypatch.setattr(x,'accumulate_update',forbidden)
    cfg=x.configuration()
    with pytest.raises(ValueError,match='Interrupted update'):x.optimize(x.m.ToyRuntime(cfg),cache(),cfg,tmp_path,())
    assert x.a.read(tmp_path/'attempts.json')['reserved']==1

def test_C0_blocks_C1_before_model(tmp_path,monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('Loaded C1 model')
    monkeypatch.setattr(x.m,'Runtime',forbidden)
    x.a.atomic_json(tmp_path/'precheck.json',{'gate_pass':False})
    x.loop.run_blind(tmp_path,x.configuration())
    assert x.a.read(tmp_path/'blind_status.json')['status']=='skipped_by_precheck'

def unpack(path):
    nb=nbformat.read(path,as_version=4)
    cell=next(c.source for c in nb.cells if c.cell_type=='code' and c.source.startswith('raw=zlib.decompress'))
    value=next(n.value for n in ast.walk(ast.parse(cell)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    return nb,json.loads(zlib.decompress(base64.b64decode(value)))

def test_frozen_evaluation_payload():
    repo=HERE.parents[1]
    _,old=unpack(repo/'notebooks/CEG_WM_AngleSync_C0_C1_LimitedLoop_Colab.ipynb')
    nb,new=unpack(repo/'notebooks/CEG_WM_AngleSync_Joint16_C0_C1_Colab.ipynb')
    assert all(new['baseline/'+name]==text for name,text in old.items())
    assert new['run_joint.py']==(HERE/'run_joint.py').read_text(encoding='utf-8')
    assert next(c.source.strip() for c in nb.cells if c.cell_type=='code')=="from google.colab import drive\ndrive.mount('/content/drive')"
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type=='code':compile(cell.source,'cell','exec')
