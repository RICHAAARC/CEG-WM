import sys,inspect,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bootstrap
import torch,pytest
from common import core,m,f
import geometry as geo
from assets import Assets
from blind import Detector
from readers import TracedDetector,JointReferenceDetector,crop_geometry,acquisition_audit
import run_check as w
torch.set_num_threads(2)

def test_trace_matches_original_exactly_and_no_extra_models():
    rt=m.ToyRuntime(f.configuration());assets=Assets('cpu','ABC')
    image=torch.rand(1,3,480,496)
    original=Detector(rt,assets).detect(image);traced=TracedDetector(rt,assets);copy=traced.detect(image)
    assert w.replay_compare(copy,original)['pass']
    assert copy['cost']['vae_encodes']==original['cost']['vae_encodes']
    assert len(traced.lattice)==5 and list(inspect.signature(traced.detect).parameters)==['rgb']

def test_nominal_circle_survives_but_square_may_clip():
    rows=[crop_geometry(x,p) for x in w.old.assignments() for p in w.old.design()['poses']]
    assert all(r['marker']['disk84_edge_clearance']>0 and r['origin']['disk84_edge_clearance']>0 for r in rows)
    assert all(not r['origin_equals_observed_center'] for r in rows)
    assert any(not r['marker']['full_192_square_inside'] for r in rows)

def test_each_angle_polished_before_selection(monkeypatch):
    assets=Assets('cpu','AB_reference');d=JointReferenceDetector(m.ToyRuntime(f.configuration()),assets,([],0));d.encodes=0
    current={'angle':0,'t':None,'phase':'coarse','count':0}
    def rectify(rgb,angle,t):current.update(angle=angle,t=t);return rgb
    monkeypatch.setattr(geo,'rectify',rectify)
    def encode(rgb):
        current['phase']='coarse' if current['count']%26==0 else 'polished';current['count']+=1;d.encodes+=1
        return torch.zeros(1,16,64,64)
    monkeypatch.setattr(d,'encode',encode)
    # Coarse latent comparison prefers +1 degree; only after xy polishing is 0 best.
    def scores(field,point,bank):
        angle=current['angle'];t=current['t'];xy=(t[0]**2+t[1]**2)*1e-4
        target=(.8-abs(angle-1)*.2) if current['phase']=='coarse' else (1-abs(angle)*.2-xy)
        return torch.tensor([target,0.,-.1])
    monkeypatch.setattr(assets,'scores',scores)
    p={'site':0,'channel':0,'observed_point':[128.,128.],'coarse_angle':0}
    result,field=d.refine(torch.zeros(1,3,512,512),p)
    assert d.encodes==9*26 and result['angle']==0 and result['status']=='unique'
    assert len(result['reference_curve'])==9

def test_no_content_scores_used_in_joint_refinement(monkeypatch):
    assets=Assets('cpu','ABC');d=JointReferenceDetector(m.ToyRuntime(f.configuration()),assets,([],0));d.encodes=0
    original=assets.scores
    def guarded(field,point,bank):
        assert bank is assets.reference_bank
        return original(field,point,bank)
    monkeypatch.setattr(assets,'scores',guarded)
    p={'site':0,'channel':10,'observed_point':[104.,136.],'coarse_angle':10}
    d.refine(torch.rand(1,3,496,480),p)

def test_replay_exposes_numeric_and_decision_changes():
    original={'status':'selected','pose':{'angle':10},'reference':{'margin':.1},'content':{'rank':1},'content_accept':True,'proposals':[],'raw_candidate_count':0,'refinements':[]}
    changed={**original,'reference':{'margin':.1002}}
    result=w.replay_compare(changed,original)
    assert not result['pass'] and result['decision_equal']
    assert not w.replay_compare({**original,'content_accept':False},original)['decision_equal']

def test_truth_diagnostic_is_after_blind_results():
    source=inspect.getsource(w.read_saved)
    assert source.index('joint_reader.detect')<source.index('acquisition_audit(')<source.index('old.diagnostic(')
    assert 'load_tensor' not in source and 'transformer=False' in source

def test_truth_phase_probe_translates_toward_selected_grid_center():
    assets=Assets('cpu','AB_reference');assignment=w.old.assignments()[0];pose=w.old.design()['poses'][1]
    h,wid=496,480;point=geo.move(geo.SITES[assignment['site']],10,(0,-16))
    xy=geo.grid(h,wid,'cpu');gauss=torch.exp(-((xy-xy.new_tensor(point))**2).sum(-1)/32)
    image=(128/255+.3*gauss)[None,None].repeat(1,3,1,1);captured=[]
    class Runtime:
        def encode(self,rgb):
            captured.append(rgb);return torch.zeros(1,16,rgb.shape[-2]//8,rgb.shape[-1]//8)
    d=TracedDetector(Runtime(),assets);d.candidates=[]
    cols=(wid+64)//8-23;rows=(h+64)//8-23
    d.lattice=[{'angle':10,'cols':cols,'rows':rows,'scores':torch.zeros(rows*cols,34)}]
    audit=acquisition_audit(d,image,assignment,pose,True)
    vp=geo.move(point,-10,origin=(wid/2,h/2));vp=[x+32 for x in vp]
    expected=[vp[i]-audit['phase_translation'][i] for i in range(2)]
    value=(captured[0][0,0]-128/255).clamp_min(0);grid=geo.grid(*value.shape,'cpu')
    actual=(grid*value[...,None]).sum((0,1))/value.sum()
    assert math.hypot(*audit['phase_translation'])>.5
    # Two bicubic resamplings plus 8-bit rounding shift the Gaussian centroid slightly.
    assert actual.tolist()==pytest.approx(expected,abs=.1)

def test_missing_denominators_and_source_change(tmp_path):
    root=tmp_path/'out';root.mkdir();source=tmp_path/'source';source.mkdir();(source/'input').write_text('new')
    result=w.report(root,source,{'mode':'synthetic_engineering_only','source_files':{'input':'old'}})
    assert result['completed_conditions']==0 and len(result['missing_or_failed'])==240
    assert not result['source_integrity']['unchanged'] and not result['baseline_replay_pass']
