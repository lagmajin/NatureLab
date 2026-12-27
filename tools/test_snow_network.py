import unittest
from collections import Counter
import numpy as np
import snow_network as net
from snow_notch import coupon
from snow_calibration import fit_network,calibration
from snow_recontact import chain


class Network(unittest.TestCase):
    def test_shared_work(self):
        pairs=np.array([[0,1],[1,2],[1,3],[4,5]])
        np.testing.assert_equal(net.neighbors(pairs,6,np.array([1.,2.,4.,8.])),[6.,5.,3.,0.])
        def step(order):
            area=1e-8
            energy=np.array([1.3,6.,1.4,1.3])[order]*area
            state=np.zeros((4,3))
            s=Counter()
            work=net.advance(state,pairs[order],6,np.zeros(4),np.full(4,1e-6),
                             1e-6,1e-7,.0005,np.full(4,np.sqrt(area/np.pi)),energy,s)
            final=energy@((1-state[:,1])*(1-state[:,2]))
            np.testing.assert_allclose(work,energy.sum()-final,atol=1e-22)
            self.assertGreater(s['network_only_area'],0.)
            self.assertGreater(s['neighbor_J'],0.)
            self.assertLessEqual(s['surface_J'],work)
            return state[np.argsort(order)]
        a=step([0,1,2,3])
        self.assertGreater(a[0,1],0.)
        self.assertEqual(a[3,1],0.)
        np.testing.assert_allclose(a,step([2,3,1,0]))

    def test_fixed_grip(self):
        self.assertLess(coupon(0)[0,3],1)
        steps=coupon(6)
        self.assertGreater(steps[0,1],1)
        self.assertLess(steps[0,2],1)
        self.assertTrue((steps[:,3]>1).all())
        self.assertGreater(len(steps),1)

    def test_chain(self):
        with calibration(fit_network()):
            _,s=chain(0,3,160,method='coupled',climate=(-10,3600),max_attempts=2)
        self.assertEqual(s['initial'],s['held']+s['chips']+s['remaining'])
        self.assertTrue(0<=s['neighbor_J']<=s['micro_J']<=s['fracture_J'])
        self.assertLess(s['abs_J']/s['input_J'],.003)
