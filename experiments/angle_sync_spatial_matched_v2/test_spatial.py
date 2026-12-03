import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import spatial_bootstrap
import pytest,torch
from common import m,f
import run_coordinate as frozen
from matched_assets import Assets
from readers import TracedDetector
from phase_reader import PhaseScanner
from original_reader import OriginalViewScanner
from spatial_reader import ObjectiveScanner
from spatial_writer import loss_update,spatial_loss,score_margins,CountedRuntime
import run_spatial as w
torch.set_num_threads(2)

@pytest.mark.parametrize('variant',['ABC','AB_reference'])
def test_local_objective_exactly_preserves_old_loss_gradient_and_budget(variant):
    rt=m.ToyRuntime(f.configuration(),transformer=True);assets=Assets('cpu',variant,training=True)
    cache={'z18':torch.randn((1,16,64,64),generator=torch.Generator().manual_seed(51))*.15}
    assignment=frozen.assignments()[1]
    p=torch.nn.Parameter(frozen.initialization(assets,assignment));q=torch.nn.Parameter(p.detach().clone())
    expected=frozen.loss_update(rt,cache,p,assets,assignment)
    counted=CountedRuntime(rt);actual=loss_update(counted,cache,q,assets,assignment,'local',w.design())
    assert actual['local_view_losses']==expected
    torch.testing.assert_close(q.grad,p.grad,atol=0,rtol=0)
    assert counted.counts=={'encode':10,'decode':4,'tail':4}
    _,budget=frozen.make_fields(q,cache['z18'],assets,assignment)
    assert budget['union_pixels']==1088 and max(budget['relative_l2'].values())<=.048*(1+1e-6)

def test_spatial_term_has_gradient_and_never_uses_eval_bank():
    assets=Assets('cpu','ABC',training=True)
    field=torch.randn((1,16,48,48),generator=torch.Generator().manual_seed(3)).requires_grad_(True)
    loss,info=spatial_loss(field,assets,(192,192),0)
    loss.backward()
    assert torch.isfinite(field.grad).all() and field.grad.abs().sum()>0
    assert info['highest_false_margin']>=0
    with pytest.raises(ValueError,match='TRAIN'):
        spatial_loss(field,Assets('cpu','ABC',training=False),(192,192),0)

def test_candidate_score_is_winner_runner_margin_not_absolute_correlation():
    scores=torch.tensor([[.8,.7,.1],[.4,.1,.9],[.2,.2,.1]])
    margin,legal=score_margins(scores,2)
    torch.testing.assert_close(margin,torch.tensor([.1,.5,0]))
    assert legal.tolist()==[True,False,True]

@pytest.mark.parametrize('variant',['ABC','AB_reference'])
def test_frozen_route_scan_proposals_and_scores_unchanged(variant):
    rt=m.ToyRuntime(f.configuration());assets=Assets('cpu',variant)
    import copy
    frozen_assets=copy.deepcopy(assets)
    if variant=='AB_reference':
        frozen_assets.identities=[{**x,'channel':0} for x in frozen_assets.identities]
    rgb=torch.rand((1,3,224,240),generator=torch.Generator().manual_seed(13))
    if variant=='ABC':expected,_=OriginalViewScanner(rt,frozen_assets).scan(rgb)
    else:
        tracer=TracedDetector(rt,frozen_assets);tracer.encodes=0;tracer.scan(rgb)
        expected=PhaseScanner(rt,frozen_assets).scan(rgb,tracer.candidates)
    actual,_=ObjectiveScanner(rt,assets).scan(rgb)
    assert [{k:v for k,v in c.items() if k!='code_label'} for c in actual['proposals']]==expected['proposals']
    assert actual['raw_candidate_count']==expected['raw_candidate_count']
    assert actual['phase_counts']==expected['phase_counts']
    assert actual['cost']['vae_encodes']==(16 if variant=='ABC' else 48)

def test_each_config_gate_is_independent_and_requires_all_120(monkeypatch,tmp_path):
    def result(root,stage,c):
        r={**w.meta(c),'status':'completed','audit':{'top2':True}}
        if c[0]['id']=='ABC_spatial' and c[1]['source']=='confirm04' and c[2]=='combined' and c[4]=='main':
            r['audit']['top2']=False
        return r
    monkeypatch.setattr(w,'record',result)
    g=w.gates(tmp_path)
    assert all(g[k]['pass'] for k in ('AB_local','AB_spatial','ABC_local'))
    assert not g['ABC_spatial']['pass'] and g['ABC_spatial']['primary_top2']['combined']==3
    assert len(w.cases())==480 and all(x['completed']==120 for x in g.values())

def test_failed_all_gates_never_load_backend(monkeypatch,tmp_path):
    def forbidden(*args,**kwargs):raise AssertionError('Blocked backend ran')
    monkeypatch.setattr(w.m,'ToyRuntime',forbidden)
    w.refine(tmp_path,True)
    assert not (tmp_path/'readout').exists()

def test_missing_rows_and_gated_content_are_not_zero_success(tmp_path):
    root=tmp_path/'out';root.mkdir();source=tmp_path/'source';source.mkdir()
    s=w.report(root,source,{'mode':'synthetic_engineering_only','input_manifest':{}})
    assert s['planned_acquisition_conditions']==480 and s['completed_acquisition_conditions']==0
    assert s['completed_optimizer_updates']==0 and s['status']=='incomplete'
    assert all(g['content_accept'] is None for g in s['comparison'])
    assert len(s['missing_or_failed'])==480

def test_backend_only_runs_pending_cases_of_eligible_configuration(monkeypatch,tmp_path):
    monkeypatch.setattr(w,'gates',lambda root:{c['id']:{'pass':c['id']=='AB_local'} for c in w.configurations()})
    eligible=[c for c in w.cases() if c[0]['id']=='AB_local'];target=eligible[0]
    for c in eligible[1:]:
        w.a.atomic_json(w.path_for(tmp_path,'readout',c),{'status':'completed'})
    image=w.image_path(tmp_path,target[0]['id'],target[1]['source'],target[2]);image.parent.mkdir(parents=True,exist_ok=True);image.write_bytes(b'fixture')
    w.a.atomic_json(w.path_for(tmp_path,'acquisition',target),{'status':'completed','image_sha256':w.a.sha(image),
        'scan':{'proposals':[],'raw_candidate_count':0,'cost':{'seconds':1.,'vae_encodes':48}}})
    class Runtime:
        device='cpu'
        def __init__(self,*args,**kwargs):assert kwargs=={'transformer':False}
        def close(self):pass
    calls=[]
    class Detector:
        def __init__(self,rt,assets,scan):assert assets.variant=='AB_reference' and scan==([],0)
        def detect(self,rgb):
            calls.append(True)
            return {'pose':None,'proposals':[],'content_accept':False,'cost':{'seconds':2.,'vae_encodes':0}}
    monkeypatch.setattr(w.m,'ToyRuntime',Runtime);monkeypatch.setattr(w,'JointReferenceDetector',Detector)
    monkeypatch.setattr(w,'observed',lambda *args:torch.zeros(1,3,32,32))
    w.refine(tmp_path,True)
    rr=w.record(tmp_path,'readout',target)
    assert calls==[True] and rr['status']=='completed' and rr['result']['standalone_cost']['vae_encodes']==48
    w.refine(tmp_path,True)
    assert calls==[True]
