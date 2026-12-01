"""Meaningful selector / tolerance boundary checks; no pretrained models."""
import importlib.util
import inspect
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('probe_tests', HERE / 'run_probe.py')
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def geometry(margin):
    scores = [0.] * 35
    scores[1] = margin
    return p.loop.geometry_info(scores)


def test_reference_route_equal_budget_no_content_until_selected(monkeypatch):
    calls = []
    original = object()
    def rotate(image, angle):
        assert image is original
        return -angle
    monkeypatch.setattr(p.b, 'attack', rotate)
    class Reader:
        def geometry(self, angle):
            calls.append(('geometry', angle))
            return geometry(2 - (angle - 11) ** 2)
        def content(self, image):
            calls.append(('content', image))
            return {'rank_pass': False}
    r = p.blind_route(original, Reader(), p.ROUTES[1], p.f.design())
    assert r['fine']['selected_angle'] == 11
    assert r['cost']['geometry_encodes'] == 11 and r['cost']['content_encodes'] == 1
    assert calls[-1] == ('content', 11) and len(calls) == 12
    assert not r['content_accept']  # Geometry success cannot create positive evidence.


@pytest.mark.parametrize('margin,status', [(2, 'ambiguous'), (-1, 'rejected')])
def test_reference_coarse_ambiguity_rejects_without_content(monkeypatch, margin, status):
    monkeypatch.setattr(p.b, 'attack', lambda image, angle: image)
    class Reader:
        def geometry(self, image): return geometry(margin)
        def content(self, image): raise AssertionError('Must not read content')
    r = p.blind_route(object(), Reader(), p.ROUTES[1], p.f.design())
    assert r['coarse']['selection_status'] == status
    assert r['fine']['selection_status'] == 'coarse_' + status
    assert r['cost']['total_encodes'] == 3 and not r['content_accept']


def test_direction_selector_preserves_original_geometry_and_final_content(monkeypatch):
    original = object()
    monkeypatch.setattr(p.b, 'attack', lambda image, angle: -angle)
    class Reader:
        def geometry(self, image):
            if image is original:
                scores = [-1., 0., 2.] + [-2.] * 32
                return p.loop.geometry_info(scores)
            return geometry(2 - (image - 11) ** 2)
        def content(self, image): return {'rank_pass': True, 'rank33': 1, 'margin': image}
    old_coarse, old_fine, _, _ = p.f.blind_pair(original, Reader(), p.f.design())
    result = p.blind_route(original, Reader(), p.ROUTES[0], p.f.design())
    assert result['coarse']['selected_angle'] == old_coarse['selected_angle']
    assert result['fine']['selected_angle'] == old_fine['selected_angle'] == 11
    assert result['content'] == old_fine['content']
    assert result['cost']['total_encodes'] == 12


def probes(values):
    return [{'residual': angle, 'content': {'rank_pass': passed}} for angle, passed in values.items()]


def test_tolerance_stops_at_first_failure_not_later_recovery():
    result = p.sampled_interval(probes({-2: True, -1: False, -.5: True, 0: True, .5: True, 1: True, 2: False, 3: True}))
    assert result['negative_sampled_radius'] == .5 and result['negative_first_fail'] == 1
    assert result['positive_sampled_radius'] == 1 and result['positive_first_fail'] == 2
    assert result['symmetric_sampled_radius'] == .5


def test_no_failure_is_censored_and_zero_failure_has_no_window():
    result = p.sampled_interval(probes({-1: True, 0: True, 1: True}))
    assert result['positive_first_fail'] is None and result['negative_first_fail'] is None
    result = p.sampled_interval(probes({-1: True, 0: False, 1: True}))
    assert result['symmetric_sampled_radius'] is None and not result['zero_pass']


def test_truth_not_in_selector_interface_and_denominators():
    assert list(inspect.signature(p.blind_route).parameters) == ['image', 'reader', 'route', 'policy']
    assert len(p.f.cases()) == 480 and len(p.tolerance_cases()) == 120
    assert len(p.f.design()['residual_angles']) == 17


def test_missing_and_failed_remain_in_denominators(tmp_path):
    source = tmp_path / 'source'; source.mkdir()
    root = tmp_path / 'results'
    sid, arm, theta = p.f.cases()[0]
    p.a.atomic_json(p.f.result_path(root, sid, arm, theta), {'status': 'failed', 'message': 'injected'})
    s = p.report(root, source, {'mode': 'synthetic_engineering_only', 'input_manifest': {}})
    assert s['status'] == 'incomplete' and len(s['missing_or_failed']) == 600
    assert s['completed_comparison_conditions'] == s['completed_tolerance_readouts'] == 0
    assert s['planned_comparison_conditions'] == 480 and s['planned_tolerance_readouts'] == 2040
