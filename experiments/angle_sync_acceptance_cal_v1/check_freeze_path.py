"""Synthetic record-level freeze/recheck integrity test; no real detection evidence."""
import argparse,csv,json,sys,tempfile
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',type=Path,required=True);args=p.parse_args()
    sys.path.insert(0,str(args.worker));import run_calibration as w
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)/'cal';dev=Path(temp)/'dev';dev.mkdir()
        cases=w.cases();assert len(cases)==720
        for c in cases:
            w.a.atomic_json(w.result_path(root,c),{**c,'status':'completed','result':{
                'status':'selected','content':{'rank':1,'margin':.02}}})
        rows=[]
        for config in w.configurations():
            for source in range(4):
                for arm in w.prior.frozen.ARMS:
                    for angle in (-10,0,10):
                        for key in ('main','wrong'):
                            positive=arm=='combined' and key=='main'
                            rows.append({'config':config['id'],'source':str(source),'arm':arm,
                                'detector_key':key,'primary':str(angle==(-10,10)[source%2]),
                                'refinement_status':'completed','content_rank':1,
                                'content_margin':.03 if positive else .01,'joint_pass':str(positive)})
        w.b.write_csv(dev/'readout.csv',rows)
        identity={'mode':'synthetic_engineering_only','development_inputs':{'readout.csv':w.a.sha(dev/'readout.csv')}}
        w.freeze(root,identity);frozen=w.a.sha(root/'frozen_acceptance.json')
        w.recheck_development(root,dev,identity)
        gate=w.a.read(root/'development_gate.json');assert gate['positive_core_accepted']==8 and gate['pass']
        w.freeze(root,identity);assert w.a.sha(root/'frozen_acceptance.json')==frozen
        # Post-freeze positives can fail compatibility, never lower the threshold.
        rows[0]['content_margin']=.9
        w.b.write_csv(dev/'readout.csv',rows)
        try:w.recheck_development(root,dev,identity)
        except ValueError:pass
        else:raise AssertionError('Changed development input accepted')
        first=w.result_path(root,cases[0]);value=w.a.read(first);value['result']['content']['margin']=.9;w.a.atomic_json(first,value)
        try:w.frozen_asset(root,identity)
        except ValueError:pass
        else:raise AssertionError('Changed CAL record accepted')
        assert w.a.sha(root/'frozen_acceptance.json')==frozen
        print(json.dumps({'synthetic_records':720,'development_rows':240,'strict_threshold':.02,
            'frozen_replay_identical':True,'changed_cal_and_development_blocked':True,'real_model_executed':False}))
if __name__=='__main__':main()
