import sys,copy,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import spatial_bootstrap
import torch,pytest
from common import m,f
from assets import Assets as OldAssets
from matched_assets import Assets,annotate_selected_identity
from spatial_reader import ObjectiveScanner,audit
from response_diagnostics import candidate_metrics,audit_scopes,pair_values,build_pairs,comparison_table
import geometry as geo
torch.set_num_threads(2)


@pytest.mark.parametrize('training',[True,False])
def test_shared_codebook_all_banks_match_and_codes_are_distinct(training):
    ab,abc=Assets('cpu','AB_reference',training=training),Assets('cpu','ABC',training=training)
    old=OldAssets('cpu','ABC',training=training)
    assert len(ab.identities)==len(abc.identities)==4 and ab.keys==abc.keys
    for bank in ('marker_bank','reference_bank','content_bank'):
        torch.testing.assert_close(getattr(ab,bank).carriers,getattr(abc,bank).carriers,atol=0,rtol=0)
        torch.testing.assert_close(getattr(abc,bank).carriers,getattr(old,bank).carriers,atol=0,rtol=0)
    assert len({tuple(v.flatten().tolist()) for v in ab.marker_bank.carriers[:4]})==4
    assert ab.identity_index(0,-10)!=ab.identity_index(0,10)


def test_gaps_have_consistent_units_and_failed_identity_keeps_response():
    assets=Assets('cpu','ABC');assignment={'site':0,'channel':10};pose={'angle':10,'crop':[0,0,512,512]}
    point=geo.move(geo.SITES[0],10)
    true={'marker_index':1,'coarse_angle':10,'observed_point':point,'marker_margin':.03,'winner_score':.4}
    false={'marker_index':0,'coarse_angle':-10,'observed_point':[400,400],'marker_margin':.08,'winner_score':.6}
    wrong={'marker_index':0,'coarse_angle':-10,'observed_point':point,'marker_margin':.09,'winner_score':.7}
    local=[{'phase':[0,0],'target_margin':-.02,'target_score':.2,'identity_rank':2}]
    r=candidate_metrics([true,false,wrong],assignment,pose,assets,local)
    assert r['candidate_margin_gap']==pytest.approx(-.05)
    assert r['diagnostic_margin_gap']==pytest.approx(-.10)
    assert r['diagnostic_raw_score_gap']==pytest.approx(-.4)
    assert r['highest_wrong_identity_near_true_margin']==.09
    missing=candidate_metrics([false,wrong],assignment,pose,assets,local)
    assert missing['true_candidate_margin'] is None and missing['candidate_margin_gap'] is None
    assert missing['diagnostic_target_margin']==-.02
    empty=candidate_metrics([],assignment,pose,assets,local)
    assert empty['highest_false_location_margin'] is None and empty['diagnostic_margin_gap'] is None


def test_equal_domain_windows_without_truth_entering_blind_proposals():
    rt=m.ToyRuntime(f.configuration());rgb=torch.rand((1,3,256,272),generator=torch.Generator().manual_seed(17))
    assignment={'site':0,'channel':10};pose={'angle':10,'crop':[0,0,272,256]};results={}
    for variant in ('AB_reference','ABC'):
        assets=Assets('cpu',variant);scan,fields=ObjectiveScanner(rt,assets).scan(rgb);unchanged=copy.deepcopy(scan)
        diag=audit(scan,fields,assignment,pose,assets)
        results[variant]=audit_scopes(scan,fields,assignment,pose,assets,diag)
        assert scan==unchanged
    for scope in ('common_original_view','common_aligned_view'):
        a,b=results['AB_reference'][scope],results['ABC'][scope]
        assert a['lattice_windows']==b['lattice_windows']>0
        assert a['scores_per_window']==b['scores_per_window']==36
    assert results['AB_reference']['common_aligned_view']['view_angle']==10
    assert results['ABC']['common_aligned_view']['view_angle']==0


def test_paired_decomposition_and_missingness():
    old={'diagnostic_target_margin':.04,'highest_false_location_margin':.08,'diagnostic_margin_gap':-.04}
    new={'diagnostic_target_margin':.09,'highest_false_location_margin':.06,'diagnostic_margin_gap':.03}
    d=pair_values(old,new,'delta')
    assert d['delta_diagnostic_margin_gap']==pytest.approx(.07)
    assert abs(d['delta_gap_decomposition_residual'])<1e-10
    assert pair_values({},new,'delta')['delta_diagnostic_margin_gap'] is None
    base=dict(source='s1',arm='combined',pose_id='p',detector_key='main',response_scope='deployment_full',primary=True,variant='ABC')
    pairs=build_pairs([{**base,'config':'ABC_local','objective':'local',**old},{**base,'config':'ABC_spatial','objective':'spatial',**new}])
    assert len(pairs)==1 and '+0.0700 (1/1)' in comparison_table(pairs,'spatial_minus_local')


def test_selected_identity_is_reference_only():
    result={'pose':{},'refinements':[
        {'status':'unique','reference':{'margin':.1},'proposal':{'marker_index':1,'code_label':10}},
        {'status':'unique','reference':{'margin':.2},'proposal':{'marker_index':2,'code_label':-10}}]}
    annotate_selected_identity(result)
    assert result['pose']=={'marker_index':2,'code_label':-10}
