"""Small CPU checks for frozen acceptance and confirmation bookkeeping."""
import ast,base64,collections,importlib,json,sys,zlib
from pathlib import Path
import nbformat
import pytest

@pytest.fixture(scope='module')
def worker(tmp_path_factory):
    repo=Path(__file__).resolve().parents[2]
    nb=nbformat.read(repo/'notebooks/CEG_WM_MatchedSpatial_Calibrated12_Confirmation_Colab.ipynb',4)
    encoded=next(n.value for n in ast.walk(ast.parse(nb.cells[4].source)) if isinstance(n,ast.Constant) and isinstance(n.value,str) and len(n.value)>1000)
    root=tmp_path_factory.mktemp('confirmation_worker')
    for name,value in json.loads(zlib.decompress(base64.b64decode(encoded))).items():
        p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value)
    sys.path.insert(0,str(root))
    return importlib.import_module('run_confirmation')

def test_balanced_roster_and_null_denominators(worker):
    w=worker
    assert len({w.case_id(c) for c in w.cases()})==720
    assert sum(w.meta(c)['is_null'] for c in w.cases())==576
    assert collections.Counter((x['site'],x['channel']) for x in w.assignments())=={(0,-10):3,(0,10):3,(1,-10):3,(1,10):3}
    old=w.a.read(w.HERE/'excluded_sources.json')+w.cal.sources()
    assert all(not {x[f] for x in w.sources()}&{x.get(f) for x in old} for f in ('seed','prompt'))

def test_strict_boundary_and_rank(worker):
    t=worker.design()['threshold']
    assert not worker.accept({'content':{'rank':1,'margin':t}},t)
    assert worker.accept({'content':{'rank':1,'margin':t+1e-6}},t)
    assert not worker.accept({'content':{'rank':2,'margin':t+1}},t)
    assert not worker.accept({'content':None},t)

def test_missing_cases_are_not_success(worker,tmp_path):
    w=worker;root=tmp_path/'out';root.mkdir();cal=tmp_path/'cal';cal.mkdir()
    identity={'mode':'synthetic_engineering_only','calibration_inputs':{}}
    w.report(root,cal,identity)
    s=w.a.read(root/'summary.json')
    assert s['status']=='incomplete' and len(s['missing_or_failed'])==720
    assert all(not r['numerical_gate'] for r in s['route_gates'].values())
    assert s['frozen_threshold']==w.design()['threshold']

def test_changed_cal_asset_rejected(worker,tmp_path):
    w=worker;cal=tmp_path/'cal';cal.mkdir();p=cal/'frozen_acceptance.json';p.write_text('{}')
    identity={'calibration_inputs':{'frozen_acceptance.json':w.a.sha(p)}}
    assert w.integrity(cal,identity)
    p.write_text('{"threshold":0}')
    assert not w.integrity(cal,identity)
    with pytest.raises(ValueError,match='Wrong calibration'):
        w.inspect(tmp_path,cal,identity,False)

def test_frozen_method_mutation_rejected(worker,tmp_path):
    w=worker;p=w.HERE/'acceptance.py';original=p.read_bytes()
    try:
        p.write_bytes(original+b'\n# altered\n')
        with pytest.raises(ValueError,match='Frozen code/assets changed'):
            w.inspect(tmp_path,tmp_path,{'calibration_inputs':{}},True)
    finally:p.write_bytes(original)
