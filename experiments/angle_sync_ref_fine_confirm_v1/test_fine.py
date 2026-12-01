"""Decision-interface and geometry tests, no pretrained weights."""
import importlib.util
from pathlib import Path
import pytest
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('fine_test_worker', HERE / 'run_fine.py')
f = importlib.util.module_from_spec(spec); spec.loader.exec_module(f)

def geometry(margin):
    values = [0.] * 35; values[1] = margin
    return f.loop.geometry_info(values)

def coarse(center=10, margin=2):
    return {'selection_status': 'unique', 'selected_angle': center,
            'candidates': [{'angle': center, 'reference': geometry(margin)}]}

def test_sign_original_input_and_cached_center():
    original = object(); calls = []
    def rotate(image, angle):
        assert image is original
        calls.append(angle); return -angle
    result, selected = f.select_fine(original, coarse(margin=1), lambda angle: geometry(2 - (angle - 11)**2),
                                     f.design()['offsets'], rotate=rotate)
    assert result['selected_angle'] == selected == 11
    assert len(result['candidates']) == 9 and len(calls) == 9
    assert -10 not in calls and calls[-1] == -11  # Center reuses existing geometry, final image resampled from original.

@pytest.mark.parametrize('status', ['rejected', 'ambiguous'])
def test_coarse_reject_does_not_search(status):
    def forbidden(*args): raise AssertionError('Unexpected lookup')
    result, image = f.select_fine(None, {'selection_status': status}, forbidden, f.design()['offsets'], rotate=forbidden)
    assert image is None and result['selection_status'] == 'coarse_' + status and not result['candidates']

@pytest.mark.parametrize('kind', ['boundary', 'tie', 'reference'])
def test_nonunique_boundary_and_reference_fail_reject(kind):
    if kind == 'boundary': fn = lambda angle: geometry(angle); center = 10
    elif kind == 'tie': fn = lambda angle: geometry(2); center = 2
    else: fn = lambda angle: geometry(-1 - (angle - 10)**2); center = -1
    result, image = f.select_fine(None, coarse(margin=center), fn, f.design()['offsets'], rotate=lambda image, angle: -angle)
    assert image is None and result['selected_angle'] is None
    assert result['selection_status'] == {'boundary': 'fine_boundary_peak', 'tie': 'fine_tied_peak', 'reference': 'fine_reference_rejected'}[kind]

def test_zero_angle_selected_is_not_falsey():
    result, image = f.select_fine(None, coarse(center=0, margin=2), lambda angle: geometry(2-angle**2),
                                 f.design()['offsets'], rotate=lambda image, angle: -angle)
    assert result['selection_status'] == 'unique' and result['selected_angle'] == image == 0

def test_no_content_interface_and_no_truth_in_blind_pair():
    import inspect
    assert list(inspect.signature(f.select_fine).parameters) == ['image','coarse','read_geometry','offsets','tie_atol','rotate']
    assert list(inspect.signature(f.blind_pair).parameters) == ['image','reader','policy']
    assert f.design()['tie_atol'] == 0

def test_content_callback_only_after_decisions(monkeypatch):
    calls=[]
    class Reader:
        def geometry(self, angle): calls.append(('geometry',angle));return geometry(2-(angle-11)**2)
        def content(self, angle): calls.append(('content',angle));return {'rank_pass':False,'margin':-999}
    # The coarse comparison's content can have arbitrary values, never used by refinement.
    def old(image, read_geometry, read_content):
        result=coarse(margin=1);result['content']=read_content(10);result['content_rank_accept']=False
        return result,None
    monkeypatch.setattr(f.loop,'blind_read',old)
    monkeypatch.setattr(f.b,'attack',lambda image,angle:-angle)
    c, refined, _, costs=f.blind_pair(object(),Reader(),f.design())
    assert refined['selected_angle']==11 and not refined['content_rank_accept']
    assert [x for x in calls if x[0]=='content']==[('content',10),('content',11)]
    assert calls[-1]==('content',11) and costs['fine_additional_vae_encodes']==9

def test_output_cannot_be_inside_source(tmp_path):
    with pytest.raises(ValueError,match='overlaps'): f.initialize(tmp_path/'out',tmp_path,True)
    assert not (tmp_path/'out').exists()

def test_failed_and_missing_conditions_keep_all_denominators(tmp_path):
    root=tmp_path/'results';source=tmp_path/'source';source.mkdir()
    sid,arm,angle=f.cases()[0]
    f.a.atomic_json(f.result_path(root,sid,arm,angle),{'status':'failed','message':'injected read failure'})
    summary=f.report(root,source,{'input_manifest':{},'mode':'synthetic_engineering_only'})
    assert summary['completed_conditions']==0 and len(summary['missing_or_failed'])==480
    assert summary['missing_or_failed'][0]['status']=='failed'
    assert summary['status']=='incomplete' and not summary['development_candidate_checks_pass']
    assert all(x['planned']==12 and x['completed']==0 for x in summary['comparison'])

def test_source_change_is_reported(tmp_path):
    source=tmp_path/'source';source.mkdir();path=source/'input.txt';path.write_text('before')
    identity={'input_manifest':{'input.txt':f.a.sha(path)},'mode':'synthetic_engineering_only'}
    path.write_text('after')
    summary=f.report(tmp_path/'results',source,identity)
    assert summary['source_integrity']=={'unchanged':False,'changed_paths':['input.txt']}


def test_float_angle_paths_do_not_collide():
    paths=[f.result_path(Path('/unused'),'s','a',x) for x in f.design()['attack_angles']]
    assert len(set(paths))==8 and len(f.cases())==480
    assert f.design()['legacy_angles']==[0,10,9,11]
    assert f.design()['attack_angles'][4:]==[8.7,9.3,10.7,11.3]

def test_only_legacy_attacks_are_source_inputs(tmp_path):
    paths=f.source_paths(tmp_path)
    assert len(paths)==842
    assert sum(p.name=='attacked.png' for p in paths)==240
    assert not any('8.7' in str(p) for p in paths)
