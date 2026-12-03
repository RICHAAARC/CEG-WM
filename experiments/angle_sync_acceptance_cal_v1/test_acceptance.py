import importlib.util, math, sys
from pathlib import Path
import pytest
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('cal_acceptance',HERE/'acceptance.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def record(i,margin=None,rank=1,**extra):
    return {'case_id':str(i),'status':'completed','split':'calibration_null',
        'result':{'content':None if margin is None else {'margin':margin,'rank':rank}},**extra}


def test_maximum_null_and_strict_boundary_with_rejections():
    rows=[record(1,.03),record(2,.04),record(3,None),record(4,-.2,5)]
    result=module.calibrate(rows,['1','2','3','4'])
    assert result['threshold']==.04 and result['calibration_accepts_by_construction']==0
    assert not module.accept(record(0,.04)['result'],.04)
    assert module.accept(record(0,math.nextafter(.04,math.inf))['result'],.04)
    assert not module.accept(record(0,.9,2)['result'],.04)


@pytest.mark.parametrize('rows',[
    [record(1,.1)], [record(1,.1),record(1,.2)],
    [record(1,.1),record(2,.2,status='failed')],
    [record(1,.1),record(2,.2,split='development')],
    [record(1,.1),record(2,float('nan'))]])
def test_missing_duplicates_failures_development_and_nonfinite_block_freeze(rows):
    with pytest.raises(ValueError):module.calibrate(rows,['1','2'])


def test_truth_and_reference_scores_cannot_change_content_decision():
    a=record(1,.1)['result'];b={**a,'pose':{'truth_error':999},'reference':{'margin':-999}}
    assert module.accept(a,.05)==module.accept(b,.05)
    assert not module.accept({'content':None,'reference':{'margin':999}},0)


def test_all_geometry_reject_is_not_a_failure_or_population_guarantee():
    result=module.calibrate([record(1),record(2)],['1','2'])
    assert result['threshold']==0 and result['selected_content_reads']==0
    assert 'no target-FPR' in result['claim']
