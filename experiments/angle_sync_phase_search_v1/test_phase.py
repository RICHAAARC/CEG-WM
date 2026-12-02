import sys,inspect
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import phase_bootstrap
import pytest,torch
from common import core,m,f
import geometry as geo
from assets import Assets
from readers import TracedDetector,JointReferenceDetector
from phase_reader import PhaseScanner,PHASES,typed_replay
import run_phase as w
torch.set_num_threads(2)

@pytest.mark.parametrize('angle',[0,10])
def test_phase_offset_added_before_inverse_rotation(angle):
    assets=Assets('cpu','AB_reference');assets.scan_angles=(angle,)
    class Runtime:
        calls=0
        def encode(self,rgb):
            phase=PHASES[1:][self.calls];self.calls+=1
            field=torch.zeros(1,16,64,64)
            if phase==(2,4):field=geo.insert(field,assets.carrier(assets.keys[1]),(192,192))
            return field
    rt=Runtime();result=PhaseScanner(rt,assets).scan(torch.zeros(1,3,480,496),[])
    best=result['proposals'][0]
    assert best['sampling_phase']==[2,4]
    assert best['observed_point']==pytest.approx(geo.move((162,164),angle,origin=(248,240)))
    assert best['site']==1 and rt.calls==15

def test_all_public_phases_and_top2_are_fixed():
    assert len(PHASES)==len(set(PHASES))==16
    assert set(PHASES)=={(x,y) for x in (0,2,4,6) for y in (0,2,4,6)}
    assets=Assets('cpu','ABC')
    class Runtime:
        def encode(self,rgb):return torch.zeros(1,16,24,24)
    result=PhaseScanner(Runtime(),assets).scan(torch.zeros(1,3,480,496),[])
    assert result['incremental_cost']['vae_encodes']==75 and len(result['phase_counts'])==80
    assert result['proposals']==[] and result['raw_candidate_count']==0

def test_zero_phase_candidates_are_reused_without_reselection():
    assets=Assets('cpu','AB_reference');assets.scan_angles=(0,)
    class Runtime:
        def encode(self,rgb):return torch.zeros(1,16,24,24)
    proposal={'site':0,'channel':0,'marker_index':0,'observed_point':[128,128],'coarse_angle':0,'scan_view_angle':0,'marker_margin':.8}
    result=PhaseScanner(Runtime(),assets).scan(torch.zeros(1,3,480,496),[proposal])
    assert result['proposals']==[{**proposal,'sampling_phase':[0,0]}]
    assert 'sampling_phase' not in proposal

def test_replay_units_and_bool_are_not_confused():
    base={'status':'selected','pose':{'site':0,'channel':0,'angle':0,'translation':[0.,0.]},'reference':{'scores':[.2,.1]},
        'content':{'scores':[.3,.1]},'content_accept':False,'proposals':[],'raw_candidate_count':0,'refinements':[]}
    changed={**base,'pose':{**base['pose'],'translation':[302.,0.]},'reference':{'scores':[.2002,.1]}}
    r=typed_replay(changed,base)
    assert r['content_accept_equal'] and not r['selected_pose_equal'] and not r['all_fields_within_tolerance']
    assert r['max_coordinate_field_change_px']==302 and r['max_score_field_change']==pytest.approx(.0002)
    assert r['same_pose_selected_score_max_abs_error'] is None
    assert typed_replay(base,base)['all_fields_within_tolerance']
    nan={**base,'reference':{'scores':[float('nan'),.1]}}
    assert not typed_replay(nan,base)['all_fields_within_tolerance']
    assert typed_replay(nan,base)['same_pose_selected_score_max_abs_error'] is None

def test_blind_inputs_and_after_only_truth_boundary():
    assert list(inspect.signature(PhaseScanner.scan).parameters)==['self','rgb','zero_phase_candidates']
    source=inspect.getsource(w.read_images)
    assert source.index('phase=JointReferenceDetector')<source.index('old.assess(')
    assert 'load_tensor' not in source and 'transformer=False' in source
    assert source.count('JointReferenceDetector(rt,assets,')==2

def test_missing_and_changed_inputs_stay_visible(tmp_path):
    root=tmp_path/'out';root.mkdir();src=tmp_path/'source';src.mkdir();prev=tmp_path/'previous';prev.mkdir()
    (src/'file').write_text('changed')
    s=w.report(root,src,prev,{'mode':'synthetic_engineering_only','input_manifest':{'images':{'file':'old'},'previous':{}}})
    assert s['completed_conditions']==0 and len(s['missing_or_failed'])==240
    assert not s['source_integrity']['unchanged'] and not s['replay']['all_fields_within_tolerance']
