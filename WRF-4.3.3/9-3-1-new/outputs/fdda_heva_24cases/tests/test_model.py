"""Deterministic scientific invariants and boundary-state tests (unittest)."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from common import config,setup,invert,finite_summary,extended_quantiles,top_masks,require_same_grid
setup(config())
from dynamic_heva.heva import compute_raw_risks
from dynamic_heva.wrf_io import cumulative_to_increments
from dynamic_heva.normalization import fit_minmax,apply_minmax

class ScientificModelTests(unittest.TestCase):
    def test_heva_and_delta_closure(self):
        h=np.array([[.2,.4],[.8,.6]]);e=np.array([.1,.8]);v=np.array([.3,.5]);a=np.array([.2,0])
        r=compute_raw_risks(h,e,v,a)['FRI_HEVA_raw']
        np.testing.assert_allclose(r,h*e*v/np.maximum(a,1e-6),rtol=1e-14)
        np.testing.assert_allclose(r-r[0],(h-h[0])*e*v/np.maximum(a,1e-6),rtol=1e-14)

    def test_inverse_three_states_and_forward(self):
        o=invert(.2,np.array([[1.,.5,.1,0.]]),np.array([.4,0,0,0]),np.array([.2,.2,.2,.2]),
                 np.array([2.,2.,2.,2.]),np.ones(4),np.ones(4),0,10)
        np.testing.assert_array_equal(o['status'],[[1,2,3,3]])
        self.assertEqual(o['delta_density'][0,0],0)
        self.assertAlmostEqual(o['delta_density'][0,1],6)
        self.assertTrue(np.isnan(o['delta_density'][0,2:]).all())
        self.assertAlmostEqual(o['forward_risk'][0,1],.2)

    def test_exact_upper_bound_is_attainable(self):
        o=invert(.5,[[1.]],np.zeros(1),np.zeros(1),np.zeros(1),np.ones(1),np.ones(1),0,10)
        self.assertEqual(o['status'][0,0],2)
        self.assertAlmostEqual(o['entry_density'][0,0],10)

    def test_just_beyond_upper_bound_is_unreachable(self):
        o=invert(.5001,[[1.]],np.zeros(1),np.zeros(1),np.zeros(1),np.ones(1),np.ones(1),0,10)
        self.assertEqual(o['status'][0,0],3)
        self.assertTrue(np.isnan(o['delta_density'][0,0]))

    def test_nonfinite_input_is_invalid(self):
        o=invert(.2,[[np.nan]],np.zeros(1),np.zeros(1),np.zeros(1),np.ones(1),np.ones(1),0,10)
        self.assertEqual(o['status'][0,0],0)
        self.assertTrue(np.isnan(o['delta_density'][0,0]))

    def test_negative_k_unreachable(self):
        o=invert(.2,[[-.1]],np.zeros(1),np.zeros(1),np.zeros(1),np.ones(1),np.ones(1),0,10)
        self.assertEqual(o['status'][0,0],3)

    def test_zero_stock_and_monotonic_inverse(self):
        h=np.array([[.5],[1.],[2.]])
        o=invert(.2,h,np.zeros(1),np.zeros(1),np.zeros(1),np.ones(1),np.ones(1),0,10)
        np.testing.assert_allclose(o['delta_density'].ravel(),[8,4,2])

    def test_conditional_quantiles_keep_zero_and_count(self):
        a=np.array([[0,np.nan],[2,np.nan],[np.nan,np.nan],[6,np.nan]])
        q,n=finite_summary(a)
        np.testing.assert_array_equal(n,[3,0]);self.assertEqual(q['p50'][0],2)
        self.assertTrue(np.isnan(q['p50'][1]))

    def test_extended_quantile_infinity(self):
        a=np.array([[0],[np.nan],[np.nan],[np.nan]])
        q=extended_quantiles(a)
        self.assertEqual(q['p10'][0],0);self.assertTrue(np.isinf(q['p50'][0]))

    def test_grid_coordinate_and_order_rejections(self):
        a=np.array([1.,2.]);b=np.array([3.,4.]);ids=np.array([0,2])
        require_same_grid(a,b,a,b,ids,ids)
        with self.assertRaises(ValueError):require_same_grid(a,b,a+.01,b)
        with self.assertRaises(ValueError):require_same_grid(a,b,a,b,ids,ids[::-1])

    def test_ties_deterministic_and_exact_count(self):
        m=top_masks([[1,1,1,1]],2)
        np.testing.assert_array_equal(m,[[False,False,True,True]])

    def test_rain_restart_and_negative_noise(self):
        x=np.array([[0.],[1.],[.999999],[.2],[.5]])
        inc,reset=cumulative_to_increments(x,negative_tolerance=1e-4)
        np.testing.assert_allclose(inc.ravel(),[0,1,0,.2,.3]);self.assertTrue(reset[3])

    def test_added_member_refits_endpoints(self):
        p=fit_minmax([[0,2],[1,3]]);q=fit_minmax([[0,2],[1,3],[1,6]])
        self.assertEqual(apply_minmax([3],p)[0],1)
        self.assertEqual(apply_minmax([3],q)[0],.5)

if __name__=='__main__':unittest.main(verbosity=2)
