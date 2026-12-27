import unittest

import numpy as np

from snow_recontact import Contacts, Ice, D, DT, R, chain


def pair(distance, bonded=False):
    return Ice(np.array([[0., 0., 0.], [distance, 0., 0.]]),
               np.array([[0, 1]]) if bonded else np.empty((0, 2), int),
               np.array([.2*R]) if bonded else np.empty(0))


class Recontact(unittest.TestCase):
    def test_spin_exchange(self):
        ice = pair(.97*D)
        c = Contacts(ice)
        speed = np.array([[0., 1., 0.], [0., 0., 0.]])
        f, t = c.forces(ice.x, speed, speed*0, DT, .1, -9)
        self.assertGreater(np.linalg.norm(t), 0.)
        np.testing.assert_allclose(f.sum(0), 0., atol=1e-16)
        np.testing.assert_allclose((np.cross(ice.x, f)+t).sum(0), 0., atol=1e-16)

    def test_rebuild_break_heal_break(self):
        for heal in (True, False):
            ice = pair(D, True)
            c = Contacts(ice)
            zero = ice.x*0
            def step(d, v=0.):
                ice.x[1, 0] = d*D
                c.forces(ice.x, np.array([[0., 0., 0.], [v, 0., 0.]]),
                         zero, DT, .2, -9, heal)
            step(1.25)
            step(2.)
            step(.999, -.1)
            for _ in range(40):
                step(.999)
            self.assertEqual(c.stats['interfragment'], 1)
            self.assertEqual(c.stats['joins'], int(heal))
            step(1.3)
            self.assertEqual(c.stats['broken'], 1+int(heal))
            self.assertEqual(c.stats['split_after_hit'], int(heal))

    def test_slip_or_short_contacts_do_not_join(self):
        ice = pair(.999*D)
        c = Contacts(ice)
        for i in range(80):
            v = np.zeros_like(ice.x)
            if i % 10 == 0:
                v[1, 1] = 1.
            c.forces(ice.x, v, v*0, DT, .2, -9)
        self.assertEqual(c.stats['new_necks'], 0)

    def test_mass(self):
        _, s = chain(0, 6)
        self.assertEqual(s['initial'], s['held']+s['chips']+s['remaining'])
        self.assertGreater(s['interfragment'], 0)


    def test_midpoint_spin_balance(self):
        ice = pair(.98*D, True)
        c = Contacts(ice)
        speed = np.array([[0., .1, 0.], [0., 0., 0.]])
        f, t = c.forces(ice.x, speed, speed*0, DT, .1, -9, midpoint=True)
        np.testing.assert_allclose((np.cross(ice.x, f)+t).sum(0), 0., atol=1e-16)
        np.testing.assert_allclose(c.shear[0, 1], -.1*DT)
        self.assertAlmostEqual(c.age[0], DT)

    def test_adaptive_replay(self):
        from snow_recontact import impact
        saved = []
        rows, s = chain(0, 6, method='adaptive', snapshots=saved)
        self.assertGreater(s['steps'], 160*s['attempts'])
        self.assertLess(s['steps'], 640*s['attempts'])
        self.assertEqual(s['initial'], s['held']+s['chips']+s['remaining'])
        self.assertEqual(len(rows), len(saved))
        self.assertTrue(rows)
        ice, normal, speed, wet, spin = saved[-1]
        _, _, group, _, _ = impact(ice, normal, speed, wet, spin.copy(), method='adaptive')
        a, b, c = np.bincount(group, minlength=3)
        np.testing.assert_equal(rows[-1][2:4], (a/len(group), b/(b+c)))

    def test_rupture_bracket_and_rollback(self):
        from snow_recontact import locate_rupture, K
        ice = pair(D, True)
        original = Contacts(ice)
        original.rebuild(ice.x)
        threshold = 3.8e5*np.pi*(.25*R)**2/K
        crossing = .367*DT

        def trial(h):
            c = original.fork()
            c.age += h
            c.stats['trial'] += 1
            x = ice.x.copy()
            x[1, 0] += h*threshold/crossing
            return x, c

        used, (_, result), calls = locate_rupture(trial, DT, DT/256)
        self.assertTrue(crossing <= used <= crossing+DT/256)
        self.assertIn(calls, (9, 10))  # roundoff may require one extra bisection
        self.assertEqual(result.stats['broken'], 1)
        self.assertEqual(result.stats['trial'], 1)
        self.assertEqual(original.stats['trial'], 0)
        self.assertEqual(original.age[0], 0)
        self.assertGreater(original.radius[0], 0)
        used, (_, result), calls = locate_rupture(trial, DT/4, DT/256)
        self.assertEqual(calls, 1)
        self.assertEqual(result.age[0], DT/4)

    def test_event_chain(self):
        rows, s = chain(0, 6, method='event')
        self.assertTrue(rows)
        self.assertGreater(s['inside'], 0)
        self.assertGreaterEqual(s['broken'], s['events'])
        self.assertGreater(s['evaluations'], s['steps'])
        self.assertEqual(s['initial'], s['held']+s['chips']+s['remaining'])

    def test_swept_intervals(self):
        from snow_recontact import contact_window
        x = D*np.array([[1.,0,0],[1.,0,0],[0,0,0],[0,1.,0],[2.,0,0],[.9,0,0]])
        dx = D*np.array([[-1.,0,0],[1.,0,0],[4.,0,0],[2.,0,0],[0,0,0],[0,0,0]])
        a,b = contact_window(x,dx)
        np.testing.assert_allclose(a,[.5,0,.25,0,0,0])
        np.testing.assert_allclose(b,[1,.5,.75,0,0,1])

    def test_partial_contact_and_birth(self):
        ice = pair(D)
        c = Contacts(ice)
        speed = np.array([[0.,0,0],[-.05,0,0]])
        def advance(h):
            c.forces(ice.x, speed, speed*0, h, .2, -9, True, True, True, speed)
        advance(20e-6)
        self.assertAlmostEqual(c.age[0], 10e-6, places=12)
        self.assertEqual(c.radius[0], 0.)
        ice.x[1,0] -= 2e-6
        advance(25e-6)
        self.assertEqual(c.stats['birth_inside'], 1)
        self.assertGreater(c.radius[0], 0.)
        speed[1,0] = .05
        ice.x[1,0] = D
        advance(20e-6)
        self.assertFalse(c.touch[0])
        self.assertEqual(c.age[0], 0.)

    def test_partitions(self):
        from snow_paths import distances, partition, spectrum, jaccard
        ids = np.arange(5)
        group = np.array([1,1,1,2,0])
        a = partition((ids, group, [0,0,1,2,3]))
        b = partition((ids, group, [2,1,1,4,0]))
        self.assertNotEqual(a,b)
        self.assertEqual(jaccard(a,b), 1.)
        np.testing.assert_allclose(distances(spectrum([a]),spectrum([b])), 0.)
        np.testing.assert_allclose(distances(np.array([1,1]),np.array([1,3])), [1,1.5])

    def test_curved_window(self):
        from snow_recontact import contact_window, curved_window
        # Touch only around the midpoint: a chord through the endpoints misses it.
        center = np.array([[.99*D,0.,0.]])
        zero = np.zeros_like(center)
        enter, leave, duration = curved_window(center, zero, np.array([[.02*D,0.,0.]]))
        np.testing.assert_allclose([enter,leave,duration], [[.25],[.75],[.5]])
        rng = np.random.default_rng(19)
        p, dx = rng.normal(size=(2,200,3))*D
        lo, hi = contact_window(p, dx)
        a,b,d = curved_window(p,dx,np.zeros_like(p))
        np.testing.assert_allclose(d, hi-lo, atol=1e-12)
        np.testing.assert_allclose(a[d>0], lo[d>0], atol=1e-12)
        np.testing.assert_allclose(b[d>0], hi[d>0], atol=1e-12)

    def test_histogram_bootstrap(self):
        from snow_paths import spectrum_bootstrap, distances
        rng = np.random.default_rng(91)
        data = [[rng.integers(1,20,size=4+s) for s in range(5)] for _ in range(3)]
        draws = rng.integers(0,5,size=(8,5))
        expected = []
        for seeds in draws:
            a,b,c = (np.concatenate([v[i] for i in seeds]) for v in data)
            expected.append([distances(a,b), distances(b,c)])
        np.testing.assert_allclose(spectrum_bootstrap(data, draws), np.swapaxes(expected,0,1))

    def test_predictor_does_not_append_history(self):
        from snow_recontact import impact
        ice = pair(D, True)
        _, _, _, _, stats = impact(ice, np.array([0., 1., 0.]), 0., .1,
                                   ice.x*0, method='accelerated')
        self.assertEqual(stats['steps'], 160)
        self.assertEqual(stats['broken'], 0)
        self.assertEqual(stats['rebuilds'], 1)


    def test_wall_against_analytic_solution(self):
        from snow_rebound import rebound, probe
        exact = rebound()
        coarse = abs(probe('accelerated', 160)-exact)
        fine = abs(probe('accelerated', 640)-exact)
        self.assertLess(fine, coarse)
        self.assertLess(fine, 1e-8)
