import unittest
from types import SimpleNamespace
import numpy as np
from snow_tip_gnn import Graph, MODEL


class TipGraphTest(unittest.TestCase):
    def test_messages(self):
        c=SimpleNamespace(pairs=np.array([[0,1],[0,2],[0,3]]),
                          radius=np.ones(3),peak=np.arange(3)/4,flaws=np.zeros((3,4)))
        law=SimpleNamespace(R=1.,END=1.)
        def sample(order,rotation,coef=None):
            g=Graph(coef)
            t=np.array([.5,.1,.2])[order]
            y=g.correct(c,order,rotation[order],np.ones(3),rotation[0],t,law)
            self.assertLessEqual(np.max(abs(y-t)),.002)
            g.event([[2,0]])
            return g
        a=sample(np.arange(3),np.eye(3))
        b=sample(np.array([2,1,0]),np.roll(np.eye(3),1,1))
        np.testing.assert_allclose(a.xx,b.xx,atol=1e-13)
        np.testing.assert_allclose(a.xy,b.xy,atol=1e-13)
        self.assertEqual(a.xy[0,1],1)
        with np.load(MODEL) as data:
            g=sample(np.arange(3),np.eye(3),data['coef'])
        self.assertEqual(g.metrics[1],1)
