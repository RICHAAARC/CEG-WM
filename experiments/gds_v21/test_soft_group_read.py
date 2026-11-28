"""CPU synthetic software checks; not evidence about actual GDS images."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import soft_group_read as s

CONFIG=json.loads(Path(__file__).with_name('soft_read_config.json').read_text())


def fixture():
    rows=[]
    for source in range(8):
        for arm in ('N','B0','B1','B2','P','P-E'):
            for pair in range(8):
                for method in ('ideal','A','B','C'):
                    value=1.
                    if source==0 and arm=='P' and pair==0 and method=='A':value=-1.
                    rows.append(dict(unit=f'g1-{source:03}_{arm}',source_id=f'g1-{source:03}',
                        arm=arm,pair_id=pair,method=method,margin=value))
    return rows


class ReadoutTests(unittest.TestCase):
    def test_full_candidate_sum_matches_direct(self):
        d=np.random.default_rng(42).uniform(0,8,(7,4096))
        w,lp=s.group_weights(d,.7,2.)
        raw=np.exp(-(d-d.min(1,keepdims=True))/1.4)
        expected=np.stack([raw[:,s.groups()==b].sum(1) for b in range(16)],1)
        expected/=expected.sum(1,keepdims=True)
        np.testing.assert_allclose(w,expected,rtol=1e-13)
        np.testing.assert_allclose(np.exp(lp),w)
        np.testing.assert_allclose(s.group_weights(d+100,.7,2)[0],w,atol=1e-14)
        np.testing.assert_allclose(s.group_weights(d*3,2.1,2)[0],w,atol=1e-14)

    def test_uniform_extreme_and_invalid(self):
        np.testing.assert_allclose(s.group_weights(np.ones((2,4096)),1,1)[0],1/16)
        d=np.full((1,4096),1e6);d[0,0]=0
        w,lp=s.group_weights(d,1e-6,.25)
        self.assertTrue(np.isfinite(lp).all());self.assertAlmostEqual(w.sum(),1)
        for bad in (np.zeros((1,16)),np.full((1,4096),np.nan),-np.ones((1,4096))):
            with self.assertRaises(ValueError):s.group_weights(bad,1,1)

    def test_native_A_and_group_B_differ_B_C_agree(self):
        g=s.groups();d=np.full((1,4096),30.)
        closest=int(np.flatnonzero(g==0)[0]);d[:,g==1]=1.;d[0,closest]=0.
        fields,_=s.fields_from_distances(d,np.array([closest]),1,1)
        self.assertEqual(fields['A'].argmax(1)[0],0)
        self.assertEqual(fields['B'].argmax(1)[0],1)
        np.testing.assert_array_equal(fields['B'].argmax(1),fields['C'].argmax(1))
        with self.assertRaises(ValueError):s.fields_from_distances(d,np.array([4095]),1,1)

    def test_scale_includes_zero_ties(self):
        d=np.full((1024,4096),4,dtype=np.float32);d[:,0]=0;d[:,1]=2;d[:256,1]=0
        scale,details=s.distance_scale([d],1e-12)
        self.assertEqual(scale,2);self.assertEqual(details['zero_gap_positions'],256)
        d[:,1]=0
        with self.assertRaises(ValueError):s.distance_scale([d],1e-12)

    def test_calibration_roster_and_fixed_choice(self):
        records=[dict(source_id=src,arm=arm,unit=src+'_'+arm,target=np.zeros(1024,dtype=int),distances=None)
                 for src in CONFIG['calibration_sources'] for arm in CONFIG['calibration_arms']]
        def fake(d,scale,t):
            loss=1 if t in (.5,1) else 2
            return None,np.full((1024,16),-loss,dtype=float)
        with patch.object(s,'distance_scale',return_value=(1,{})),patch.object(s,'group_weights',side_effect=fake):
            chosen,rows=s.select_temperature(records,CONFIG)
            self.assertEqual(chosen['temperature'],.5)
            self.assertEqual(len(rows),20)
            self.assertFalse(chosen['selection_uses_geometry'])
            records[0]['arm']='P'
            with self.assertRaises(ValueError):s.select_temperature(records,CONFIG)

    def test_progression_and_regression_stop(self):
        rows=fixture();result,_,_=s.progression(rows,CONFIG)
        self.assertEqual(result['decision'],'eligible_for_stage2_review_only')
        self.assertEqual(result['noncalibration_P_reversals_A'],1)
        for row in rows:
            if row['unit']=='g1-005_B0' and row['method']=='C' and row['pair_id']==0:row['margin']=0
        result,_,_=s.progression(rows,CONFIG)
        self.assertEqual(result['decision'],'stop_soft_read_revision_and_review')
        self.assertEqual(result['lost_other_units'],['g1-005_B0'])

    def test_only_calibration_improvement_cannot_pass(self):
        rows=fixture()
        for row in rows:
            row['margin']=1.
            if row['unit']=='g1-003_P' and row['method']=='A':row['margin']=-1.
        result,_,_=s.progression(rows,CONFIG)
        self.assertEqual(result['decision'],'stop_soft_read_revision_and_review')


if __name__=='__main__':unittest.main()
