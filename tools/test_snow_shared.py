import unittest
from types import SimpleNamespace
from collections import Counter
import numpy as np
from snow_calibration import fit_network, calibration, law, R
from snow_shared_grips import geometry, potential
from snow_grips import specimen
import snow_rheology as rheo
import snow_network as net
from snow_ice_impact import sphere, CASES
from snow_recontact import chain


class Shared(unittest.TestCase):
    def test_work_gradient(self):
        params=fit_network()
        with calibration(params):
            x,pairs,B,k,r,_=specimen(1,300,params)
            i,j=pairs.T
            n=(x[j]-x[i])/(2*R)
            rng=np.random.default_rng(51)
            u=rng.normal(size=6*len(x))*law.START
            q,_,gradient=geometry(B,u,n,r)
            state=SimpleNamespace(peak=.7*q,memory=np.column_stack((.1*q,.05*q)))
            t=rheo.ratio(q,state.memory,law.START)*law.retained(q)
            f=B.T@((k*t)[:,None]*gradient).ravel()
            direction=rng.normal(size=len(u))
            h=1e-5*law.START
            def energy(y):
                return k@potential(geometry(B,y,n,r)[0],state)
            np.testing.assert_allclose((energy(u+h*direction)-energy(u-h*direction))/(2*h),
                                       direction@f,rtol=1e-6)

    def test_same_history(self):
        with calibration(fit_network()):
            a=SimpleNamespace(peak=np.zeros(1),radius=np.array([.25*R]),memory=np.zeros((1,2)),
                flaws=np.zeros((1,4)),stats=Counter(),rate=True,cracking=True,shared=True,
                pairs=np.array([[0,1]]),angle=np.zeros((1,3)),shear=np.zeros((1,3)))
            from copy import deepcopy
            b=deepcopy(a)
            for scale in [.2,2.,70.,25.,60.,250.]:
                x=np.array([[0.,0.,0.],[2*R+scale*law.START,0.,0.]])
                law.finish(a,x,2e-6)
                law.advance_material(b,np.array([x[1,0]-2*R]),2e-6,2)
            for field in ('peak','memory','flaws'):
                np.testing.assert_allclose(getattr(a,field),getattr(b,field))
            self.assertEqual(a.stats,b.stats)
            self.assertGreater(a.stats['micro_J'],0.)
            self.assertLessEqual(a.stats['surface_J']+a.stats['shield_J'],a.stats['micro_J'])

    def test_ice_restores(self):
        old=law.R,law.K,law.GC,law.STRENGTH
        row=sphere((CASES[0],0,2,640,'shared',fit_network()))
        self.assertEqual(old,(law.R,law.K,law.GC,law.STRENGTH))
        self.assertLess(row[-2],1e-3)

    def test_limits(self):
        self.assertAlmostEqual(net.resistance(0.,0.,1.,1.,24.),24.)
        self.assertAlmostEqual(net.resistance(0.,1.,1.,1.,24.),net.ice.G_ICE)
        with calibration(fit_network()):
            _,s=chain(0,3,160,method='shared',climate=(-10,3600),max_attempts=2)
        self.assertEqual(s['initial'],s['held']+s['chips']+s['remaining'])
        self.assertLess(s['abs_J']/s['input_J'],.003)
