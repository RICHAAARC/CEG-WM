import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import original_bootstrap
import pytest, torch
from common import core
import geometry as geo
from assets import Assets
from readers import TracedDetector
from phase_reader import PhaseScanner, PHASES
from original_reader import OriginalViewScanner
import run_original as w
torch.set_num_threads(2)

def test_exact_prior_zero_view_arithmetic_and_all_phases():
    assets = Assets('cpu', 'ABC'); assets.scan_angles = (0,)
    class Runtime:
        def __init__(self): self.calls = 0
        def encode(self, rgb):
            pi = self.calls; self.calls += 1
            field = torch.zeros(1, 16, 64, 64)
            if PHASES[pi] == (2, 4):
                field = geo.insert(field, assets.carrier(assets.keys[3]), (192, 192))
            return field
    rgb = torch.zeros(1, 3, 480, 496)
    rt = Runtime(); tracer = TracedDetector(rt, assets); tracer.encodes = 0; tracer.scan(rgb)
    prior = PhaseScanner(rt, assets).scan(rgb, tracer.candidates)
    new_rt = Runtime(); new, scores = OriginalViewScanner(new_rt, assets).scan(rgb)
    assert prior['proposals'] == new['proposals']
    assert prior['raw_candidate_count'] == new['raw_candidate_count']
    assert prior['phase_counts'] == new['phase_counts']
    best = new['proposals'][0]
    assert best['observed_point'] == [162, 164] and best['sampling_phase'] == [2, 4]
    assert best['site'] == 1 and best['coarse_angle'] == 10
    assert new_rt.calls == 16 and len(scores) == 32

def fixture_records():
    return [{**w.metadata(c), 'status': 'completed', 'audit': {
        'exact_cancellation': c[3]['angle'] == c[1]['channel'], 'top2_pose_coverage': True}}
        for c in w.cases()]

def test_global_gate_fixed_denominator_and_both_arms():
    records = fixture_records()
    gate = w.localization_gate(records)
    assert gate['pass'] and gate['exact_cancellation_top2'] == {'marker_only': 4, 'combined': 4}
    assert not w.localization_gate(records[:-1])['pass']
    assert not w.localization_gate(records, source_ok=False)['pass']
    r = next(r for r in records if r['arm'] == 'marker_only' and r['detector_key'] == 'main' and r['audit']['exact_cancellation'])
    r['audit']['top2_pose_coverage'] = False
    assert not w.localization_gate(records)['pass']

def test_failed_gate_never_loads_model_or_reads_content(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs): raise AssertionError('Backend must not run')
    monkeypatch.setattr(w.m, 'ToyRuntime', forbidden)
    monkeypatch.setattr(w, 'JointReferenceDetector', forbidden)
    w.refine(tmp_path, tmp_path/'source', {}, True)
    assert not (tmp_path/'readout').exists()

def test_passed_gate_runs_only_pending_refinement_with_saved_blind_proposals(monkeypatch, tmp_path):
    records = fixture_records(); all_cases = w.cases(); target = all_cases[0]
    for c in all_cases[1:]:
        p = w.path_for(tmp_path, 'readout', c); p.parent.mkdir(parents=True, exist_ok=True); p.write_text('{}')
    record_map = {str(w.path_for(tmp_path, 'acquisition', c)): r for c, r in zip(all_cases, records)}
    monkeypatch.setattr(w, 'read_record', lambda root, stage, c: record_map[str(w.path_for(root, stage, c))])
    monkeypatch.setattr(w, 'verify_scan', lambda *args: True)
    ap = w.path_for(tmp_path, 'acquisition', target); ap.parent.mkdir(parents=True, exist_ok=True)
    w.a.atomic_json(ap, {'scan': {'proposals': [], 'raw_candidate_count': 0, 'cost': {'seconds': 1., 'vae_encodes': 16}}})
    class Runtime:
        device = 'cpu'
        def __init__(self, *args, **kwargs): assert kwargs == {'transformer': False}
        def close(self): pass
    calls = []
    class Refiner:
        def __init__(self, rt, assets, scan): assert scan == ([], 0)
        def detect(self, rgb):
            calls.append(True)
            return {'pose': None, 'proposals': [], 'content': None, 'content_accept': False,
                    'cost': {'seconds': 2., 'vae_encodes': 0}}
    monkeypatch.setattr(w.m, 'ToyRuntime', Runtime)
    monkeypatch.setattr(w, 'observed_image', lambda *args: torch.zeros(1, 3, 16, 16))
    monkeypatch.setattr(w, 'JointReferenceDetector', Refiner)
    w.refine(tmp_path, tmp_path/'source', {}, True)
    result = w.a.read(w.path_for(tmp_path, 'readout', target))
    assert calls == [True] and result['status'] == 'completed'
    assert result['result']['standalone_cost'] == {'seconds': 3., 'vae_encodes': 16}
    w.refine(tmp_path, tmp_path/'source', {}, True)
    assert calls == [True]

def test_scanner_cannot_consume_assignment_or_pose():
    import inspect
    assert list(inspect.signature(OriginalViewScanner.scan).parameters) == ['self', 'rgb']
    source = inspect.getsource(OriginalViewScanner)
    assert 'scan_angles' not in source and 'assignment' not in source and 'truth' not in source.split('return')[0]

def test_all_condition_keys_unique_and_exact_cancellation_denominators():
    cases = w.cases()
    assert len(cases) == len({str(w.path_for(Path('/x'), 'acquisition', c)) for c in cases}) == 120
    for arm in ('marker_only', 'combined'):
        cc = [c for c in cases if c[2] == arm and c[4] == 'main' and c[3]['angle'] == c[1]['channel']]
        assert len(cc) == 4 and len({c[1]['source'] for c in cc}) == 4

def test_nonfinite_scores_are_failed_not_silently_filtered():
    assets = Assets('cpu', 'ABC')
    class Runtime:
        def encode(self, rgb): return torch.full((1, 16, 24, 24), float('nan'))
    with pytest.raises(ValueError, match='Nonfinite'):
        OriginalViewScanner(Runtime(), assets).scan(torch.zeros(1, 3, 192, 192))

def test_unresolved_units_are_not_retried_and_block_gate(monkeypatch, tmp_path):
    for c in w.cases():
        w.a.atomic_json(w.path_for(tmp_path, 'acquisition', c), {**w.metadata(c), 'status': 'started_unresolved'})
    def forbidden(*args, **kwargs): raise AssertionError('Unresolved unit was silently retried')
    monkeypatch.setattr(w.m, 'ToyRuntime', forbidden)
    w.acquire(tmp_path, tmp_path/'source', True)
    records = [w.read_record(tmp_path, 'acquisition', c) for c in w.cases()]
    assert not w.localization_gate(records)['pass']
