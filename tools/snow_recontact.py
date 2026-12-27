"""Short-window rotating spherical DEM for the snow_bonds CPU experiment."""
import argparse
import snow_cohesion as cohesive
import time
import tracemalloc
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from snow_bonds import R, M, K, DT, Ice, grow, observe, evaluate

I = .4*M*R**2
D = 2*R
C = np.sqrt(K*M)


def dot(a, b):
    return np.einsum('ij,ij->i', a, b)


def labels(n, pairs):
    return connected_components(coo_matrix((np.ones(len(pairs)), pairs.T),
                                           shape=(n, n)), directed=False)[1]


def scatter(n, index, values):
    return np.stack([np.bincount(index, w, n) for w in values.T], 1)


def contact_window(arm, travel):
    """Inside |arm+(t-.5)*travel| <= D, t in [0,1]."""
    a = dot(travel, travel)
    b = dot(arm, travel)
    c = dot(arm, arm)-D**2
    moving = a > 1e-36
    root = np.sqrt(np.maximum(0., b*b-a*c))
    # Stable second root near contact.
    q = -b-np.copysign(root, b)
    u = q/np.where(moving, a, 1.)
    w = np.divide(c, q, out=u.copy(), where=q != 0)
    lo = np.clip(.5+np.minimum(u, w), 0., 1.)
    hi = np.clip(.5+np.maximum(u, w), 0., 1.)
    valid = moving & (b*b > a*c)
    return np.where(valid, lo, 0.), np.where(valid, hi, (~moving & (c <= 0)).astype(float))


def curved_window(arm, travel, bend):
    """Two chords about the predicted midpoint, bend = mean(endpoints)-mid."""
    left = contact_window(arm-.25*travel+.5*bend, .5*travel-bend)
    right = contact_window(arm+.25*travel+.5*bend, .5*travel+bend)
    first, second = left[1]-left[0], right[1]-right[0]
    duration = .5*(first+second)
    enter = np.where(first > 0, .5*left[0], .5*(1+right[0]))
    leave = np.where(second > 0, .5*(1+right[1]), .5*left[1])
    return enter, leave, duration


LIMIT = 3.8e5*np.pi*(.25*R)**2/K


def section(gap, curvature):
    """Unilateral tension on four equal-weight disk samples at r/sqrt(2).
    Orient the first pair along the bending gradient. The other pair is neutral.
    """
    plus = np.maximum(gap+curvature, 0.)
    minus = np.maximum(gap-curvature, 0.)
    return .25*(plus+minus+2*np.maximum(gap, 0.)), .25*(plus-minus)


class Contacts:
    """Sparse pair state. Keep every live neck across neighbor rebuilds."""
    def __init__(self, ice):
        self.n = len(ice.x)
        self.keys = ice.edges @ [self.n, 1]
        self.radius = ice.neck.copy()
        self.shear = np.zeros((len(self.keys), 3))
        self.age = np.zeros(len(self.keys))
        self.touch = np.ones(len(self.keys), bool)
        self.ref = None
        self.damage = False
        self.rate = self.cracking = self.wave = False
        self.local = False
        self.uniform = False
        self.stats = Counter()
        self.component = labels(self.n, ice.edges)
        self.hit = np.zeros(self.n, bool)

    def rebuild(self, x):
        # Skin R/2, so two motions strictly below R/4 cannot miss contact.
        if self.ref is not None and dot(x-self.ref, x-self.ref).max() < (R/4)**2:
            return
        self.ref = x.copy()
        pairs = cKDTree(x).query_pairs(D+R/2, output_type='ndarray')
        keys = np.union1d(pairs @ [self.n, 1], self.keys[self.radius > 0])
        _, src, dst = np.intersect1d(self.keys, keys, return_indices=True, assume_unique=True)
        for name in ('radius', 'shear', 'age', 'touch') + (('angle','warned') if self.local else ()) + (('angle','peak') if self.damage else ()) + (('memory',) if self.rate else ()) + (('flaws',) if self.cracking else ()):
            old = getattr(self, name)
            new = np.zeros((len(keys), *old.shape[1:]), old.dtype)
            new[dst] = old[src]
            setattr(self, name, new)
        self.keys = keys
        self.pairs = np.stack(divmod(keys, self.n), 1)
        self.stats['rebuilds'] += 1

    def fork(self):
        # Pair indices and rebuild reference are immutable until replaced.
        from copy import copy
        other = copy(self)
        for key in ('radius', 'age', 'shear', 'stats', 'hit'):
            setattr(other, key, getattr(self, key).copy())
        if self.damage:
            other.angle = self.angle.copy()
            other.peak = self.peak.copy()
            if self.rate:
                other.memory = self.memory.copy()
                if self.cracking:
                    other.flaws = self.flaws.copy()
        return other

    def refine(self, normal, gap, shear, spin, vt, vn, dt, active, born, live, k, tensile):
        # Persistent rotations are local to a single impact, like shear.
        i,j = self.pairs.T
        change = (spin[j]-spin[i])*(dt*active[:, None])
        self.angle = self.angle+change
        self.angle[~live] = 0.
        self.angle -= normal*dot(self.angle, normal)[:, None]
        self.warned = self.warned & live & ~born
        self.previous = self.warned.copy()
        self.offset = self.radius*np.sqrt(.5*dot(self.angle, self.angle))
        # Upper envelope of trial end strain. No knowledge of subsequent splits.
        predicted = np.maximum(0., gap+.5*dt*vn+self.offset)
        risk = predicted**2+.45*dot(self.shear,self.shear)
        hot = live & ((risk >= (.75*LIMIT)**2) | self.uniform) & ~born
        self.stats['alarms'] += int((hot & ~self.warned).sum())
        self.warned |= hot
        self.stats['eligible'] += int(live.sum())
        self.stats['fine'] += int(hot.sum())
        self.half_fail = None
        if not hot.any():
            return None
        a,b = i[hot], j[hot]
        # Two local half intervals; velocities frozen at the predicted midpoint.
        r = self.radius[hot]/np.sqrt(2.)
        axis = normal[hot]
        delta = change[hot]
        delta -= axis*dot(delta,axis)[:,None]
        angle = self.angle[hot]-.5*delta
        dh = .25*dt*vn[hot]
        t0,t1 = angle-.25*delta,angle+.25*delta
        d0,d1 = np.sqrt(dot(t0,t0)),np.sqrt(dot(t1,t1))
        f0,m0 = section(gap[hot]-dh,r*d0)
        f1,m1 = section(gap[hot]+dh,r*d1)
        tensile[hot] = .5*(f0+f1)
        moment = (.5*k[hot]*r)[:,None]*(
            t0*(m0/np.maximum(1e-25,d0))[:,None]+t1*(m1/np.maximum(1e-25,d1))[:,None])
        self.half_fail = np.zeros_like(live)
        self.half_fail[hot] = (np.maximum(0., gap[hot]+r*np.sqrt(dot(angle,angle)))**2
                               +.45*dot(shear[hot],shear[hot])) > LIMIT**2
        return a,b,moment

    def failed(self, x):
        if self.damage:
            return (self.radius>0) & (self.peak >= cohesive.END)
        i, j = self.pairs.T
        arm = x[j]-x[i]
        extension = np.maximum(np.sqrt(dot(arm, arm))-D, 0)
        if self.local:
            outer = np.maximum(0.,np.sqrt(dot(arm,arm))-D+self.offset)
            fail = (self.radius>0) & (outer**2+.45*dot(self.shear,self.shear)>LIMIT**2)
            return fail if self.half_fail is None else fail | self.half_fail
        # Radius squared cancels in strength/stiffness for live bonds.
        limit = 3.8e5*np.pi*(.25*R)**2/K
        return (self.radius > 0) & (extension**2+.45*dot(self.shear, self.shear) > limit**2)

    def rupture(self, broken):
        self.topology(self.radius > 0, np.zeros_like(broken), broken)
        if self.damage:
            self.peak[broken] = 0.
            if self.rate:
                self.memory[broken] = 0.
                if self.cracking:
                    self.flaws[broken] = 0.
            self.angle[broken] = 0.
        if self.local:
            self.stats['prior_hot'] += int(self.previous[broken].sum())
            ends = self.component[self.pairs[broken]]
            sizes = np.bincount(self.component)
            large = (ends[:,0] != ends[:,1]) & (sizes[ends].min(axis=1) >= 10)
            self.stats['large_cuts'] += int(large.sum())
            self.stats['large_warned'] += int(self.previous[broken][large].sum())
            self.warned[broken] = False

    def topology(self, live, born, broken):
        if broken.any() or born.any():
            self.stats['broken'] += int(broken.sum())
            self.stats['new_necks'] += int(born.sum())
            self.radius[broken] = self.age[broken] = 0
            live &= ~broken
            # Remove failed edges before accounting for simultaneous joining.
            mid = labels(self.n, self.pairs[live & ~born])
            old = self.component
            parent = old[np.unique(mid, return_index=True)[1]]
            counts = np.bincount(parent, minlength=self.n)
            self.stats['split_after_hit'] += int(np.maximum(counts[self.hit]-1, 0).sum())
            self.component = labels(self.n, self.pairs[live]) if born.any() else mid
            self.stats['joins'] += int(mid.max()-self.component.max())
            hit = np.zeros_like(self.hit)
            hit[self.component[self.hit[old]]] = True
            self.hit = hit
        self.shear[~live] = 0

    def forces(self, x, v, spin, dt, wet, temp, heal=True, midpoint=False, defer=False, drift=None, bend=None):
        self.rebuild(x)
        i, j = self.pairs.T
        arm = x[j]-x[i]
        dist = np.sqrt(dot(arm, arm))
        normal = arm/dist[:, None]
        half = .5*arm
        relative = v[j]-v[i]-np.cross(spin[i]+spin[j], half)
        vn = dot(relative, normal)
        vt = relative-vn[:, None]*normal
        touching = dist <= D
        live = self.radius > 0
        if drift is not None:
            travel = dt*(drift[j]-drift[i])
            if bend is None:
                enter, leave = contact_window(arm, travel)
                duration = leave-enter
            else:
                sag = bend[j]-bend[i]
                enter, leave, duration = curved_window(arm, travel, sag)
            touching = duration > 0
            started = touching & (~self.touch | (enter > 0))
            ended = (touching & (leave < 1)) | (self.touch & ~touching)
            self.stats['starts'] += int(started.sum())
            self.stats['ends'] += int(ended.sum())
            self.age[started] = 0
            self.touch = self.touch & ~started
        collision = touching & ~self.touch & ~live & (vn < 0)
        cross = collision & (self.component[i] != self.component[j])
        if cross.any():
            self.stats['interfragment'] += int(cross.sum())
            self.hit[np.unique(self.component[self.pairs[cross]])] = True
        self.touch = touching
        # Effective wet contact neck. Extrapolation at microsecond scales.
        close = touching & (dot(relative, relative) < .35**2)
        if drift is not None:
            self.touch = touching & (leave == 1)
            # Local event time for contact-age threshold, including contacts
            # that begin and end during the same global interval.
            onset = enter+np.maximum(0., 3e-5-self.age)/dt
            self.age = np.where(close, self.age+dt*duration, 0.)
        else:
            self.age = np.where(close, self.age+dt, 0.)
        if heal:
            ratio = (.028+.065*wet)*np.exp(.025*temp)*(self.age/3e-5)**.18
            candidate = np.where(self.age >= 3e-5, R*np.minimum(.15, ratio), 0.)
            if self.damage:
                candidate[live] = 0.  # keep the reference area fixed after nucleation
            self.radius = np.maximum(self.radius, candidate)
        born = ~live & (self.radius > 0)
        live |= born
        if drift is not None:
            self.stats['birth_inside'] += int((born & (onset > 0) & (onset < 1)).sum())
            self.age[~self.touch] = 0
            active = np.where(born, np.clip(1.-onset, 0., 1.), 1.)
            self.shear += vt*(dt*active[:, None])
        else:
            self.shear += vt*dt
        self.shear -= normal*dot(self.shear, normal)[:, None]
        shear = self.shear-.5*dt*vt if midpoint else self.shear
        if drift is not None:
            shear = self.shear-.5*dt*active[:, None]*vt
        k = K*(self.radius/(.25*R))**2
        tensile = np.maximum(dist-D, 0)
        stress = k*np.sqrt(tensile**2+.45*dot(shear, shear))
        broken = live & (stress > 3.8e5*np.pi*self.radius**2)
        if defer:
            broken.fill(False)
        self.topology(live, born, broken)
        # Compression survives neck rupture. Opposite contact forces share
        # the same midpoint, so orbital and spin torques cancel.
        pressure = np.where(touching, np.maximum(0, K*(D-dist)-.42*C*vn), 0)
        if drift is not None:
            cm = arm+(.5*(enter+leave-1))[:, None]*travel
            if bend is not None:
                cm += np.abs(enter+leave-1)[:, None]*sag
            pressure = duration*np.maximum(0, K*(D-np.sqrt(dot(cm, cm)))-.42*C*vn)
            k *= active
            tensile = np.where(born, np.maximum(0, dist-D+.5*(1-active)*dt*vn), tensile)
        drag = np.minimum(.18*C, .38*pressure/np.maximum(1e-12, np.sqrt(dot(vt, vt))))
        if drift is not None:
            drag = np.minimum(.18*C*duration, drag)
        couple = None
        if self.local and bend is not None:
            couple = self.refine(normal, dist-D, shear, spin, vt, vn, dt, active, born, live, k, tensile)
        force = ((k*live*tensile-pressure)[:, None]*normal +
                 (.45*k*live)[:, None]*shear+drag[:, None]*vt)
        if self.damage:
            k = cohesive.stiffness(self.radius)*active
            internal,couple = cohesive.bond_force(self,normal,dist-D,shear,spin,vt,vn,dt,active,live,k)
            force = drag[:,None]*vt-pressure[:,None]*normal
            force[live] += internal
            # Net contact work minus reversible compression, including clamp.
            visc = pressure-duration*K*np.maximum(0., D-np.sqrt(dot(cm,cm)))
            self.stats['pair_J'] += float(dt*(drag@dot(vt,vt)-visc@vn))
        torque = np.cross(half, force)
        angular = scatter(self.n, i, torque)+scatter(self.n, j, torque)
        if couple is not None:
            a,b,moment = couple
            np.add.at(angular, a, moment)
            np.add.at(angular, b, -moment)
        return scatter(self.n, i, force)-scatter(self.n, j, force), angular


def locate_rupture(trial, remaining, tolerance):
    """Return the upper endpoint with at most tolerance of bracket width.

    A transient threshold excursion invisible at the endpoint can be missed.
    Each trial advances from the same accepted snapshot.
    """
    if not 0 < tolerance or not 0 < remaining:
        raise ValueError("positive interval and tolerance required")
    state = trial(remaining)
    calls = 1
    failed = state[-1].failed(state[0])
    used = remaining
    if failed.any():
        # Earliest bracketed crossing, with no history from rejected trials.
        lo = 0.
        while used-lo > tolerance:
            h = (lo+used)*.5
            candidate = trial(h)
            calls += 1
            broken = candidate[-1].failed(candidate[0])
            if broken.any():
                used, state, failed = h, candidate, broken
            else:
                lo = h
        if getattr(state[-1],'tip',False):
            from snow_tip import transfer
            transfer(state[-1],state[0],failed,cohesive)
        state[-1].rupture(failed)
        state[-1].stats['events'] += 1
        if used < remaining:
            state[-1].stats['inside'] += 1
    return used, state, calls


def impact(ice, normal, speed, wet, spin, steps=160, heal=True, method="legacy", components=None, temp=-9, tangent=None):
    dt = DT*160/steps
    x = ice.x.copy()
    plane = (x@normal).min()
    if method == "shared":
        from snow_tip import predictor
        if predictor.get() is not None:
            predictor.get().event([])
    v = np.tile(-speed*normal, (len(x), 1))
    if tangent is not None:
        if not np.isclose(np.dot(normal,tangent),0.):
            raise ValueError('incident drift must be tangential')
        v += tangent
    contacts = Contacts(ice)
    contacts.shared = method == 'shared'
    contacts.tip = method == "tip" or contacts.shared
    contacts.coupled = method == "coupled" or contacts.tip
    contacts.wave = method == "wave" or contacts.coupled
    contacts.cracking = method == "crack" or contacts.wave
    contacts.rate = method == "rate" or contacts.cracking
    if contacts.cracking:
        contacts.flaws = getattr(ice,'flaws',np.zeros((len(contacts.radius),4 if contacts.tip else 3 if contacts.coupled else 2))).copy()
        if contacts.flaws.shape[1] != (4 if contacts.tip else 3 if contacts.coupled else 2):
            raise ValueError('material change within chain')
    damage = method == "damage" or contacts.rate
    if contacts.rate:
        contacts.memory = getattr(ice,'memory',np.zeros((len(contacts.radius),2))).copy()
    if damage:
        method = "accelerated"
        contacts.damage = True
        contacts.angle = getattr(ice,'angle',np.zeros_like(contacts.shear)).copy()
        contacts.peak = getattr(ice,'peak',np.zeros_like(contacts.radius)).copy()
        if hasattr(ice,'shear'):
            contacts.shear[:] = ice.shear
        contacts.rebuild(x)
        contacts.stats['input_J'] = cohesive.energy(contacts,x,v,spin,plane,normal)
    if method == "uniform":
        contacts.uniform = True
        method = "local"
    if method == "local":
        contacts.local = True
        contacts.angle = np.zeros_like(contacts.shear)
        contacts.warned = np.zeros_like(contacts.touch)
    touched = np.zeros(len(x), bool)
    if method not in ("legacy", "midpoint", "adaptive", "event", "contact", "accelerated", "local") or steps < 1:
        raise ValueError("invalid integration parameters")
    mid = method != "legacy"
    # Integer ticks avoid overshooting the common observation time.
    ticks = steps*4
    cap = dt
    acc = np.zeros_like(v)
    alpha = np.zeros_like(spin)
    recent = 0
    def advance(x, v, spin, acc, alpha, touched, contacts, dt, defer, correct=False):
        contacts.stats['steps'] += 1
        if mid:
            x += .5*dt*v
            vm = v+.5*dt*acc
            wm = spin+.5*dt*alpha
        else:
            vm, wm = v, spin
        bend = None
        drift = v if method in ("contact", "accelerated", "local") else None
        if correct:
            # Quarter-step acceleration predicts the center and endpoint chord.
            bend = (.125*dt*dt)*acc
            x += bend
            drift = vm
        force, torque = contacts.forces(x, vm, wm, dt, wet, temp, heal, mid, defer, drift, bend)
        depth = plane-x@normal
        touched |= depth > 0
        wall_v = vm-R*np.cross(wm, normal)
        vn = wall_v@normal
        vt = wall_v-vn[:, None]*normal
        p = np.where(depth > 0, np.maximum(0, K*depth-.8*C*vn), 0)
        wall_fraction = 1.
        if drift is not None:
            center = depth if not correct else depth-bend@normal
            start = center+.5*dt*(drift@normal)
            end = 2*center-start
            high, low = np.maximum(start,end), np.minimum(start,end)
            wall_fraction = np.where(low >= 0, 1., np.clip(high/np.maximum(high-low,1e-30),0.,1.))
            wall_fraction = np.where(high > 0, wall_fraction, 0.)
            touched |= high > 0
            contacts.stats['wall_start'] += int(((start <= 0) & (end > 0)).sum())
            contacts.stats['wall_end'] += int(((start > 0) & (end <= 0)).sum())
            p = wall_fraction*np.maximum(0, K*.5*(high+np.maximum(low,0))-.8*C*vn)
        if correct:
            # Integrate each half-chord independently, including turnarounds.
            wall_fraction, p, elastic_p = 0., 0., 0.
            for a,b in ((start,depth),(depth,end)):
                high, low = np.maximum(a,b), np.minimum(a,b)
                fraction = .5*np.where(high > 0, np.where(low >= 0, 1.,
                    high/np.maximum(high-low,1e-30)), 0.)
                wall_fraction += fraction
                if damage:
                    elastic_p += fraction*K*.5*(high+np.maximum(low,0))
                p += fraction*np.maximum(0, K*.5*(high+np.maximum(low,0))-.8*C*vn)
        friction = -np.minimum(.2*C*wall_fraction, .4*p/np.maximum(1e-12, np.sqrt(dot(vt, vt))))[:, None]*vt
        if damage and correct:
            contacts.stats["wall_J"] += float(dt*(-(p-elastic_p)@vn-dot(friction,vt).sum()))
        if mid:
            acc = (force+p[:, None]*normal+friction)/M
            alpha = (torque-R*np.cross(normal, friction))/I
            v += dt*acc
            spin += dt*alpha
            x += .5*dt*v
            if correct:
                # Linear acceleration from predicted quarter to corrected midpoint.
                x -= bend+(dt*dt*acc-8*bend)/3.
        else:
            v += dt/M*(force+p[:, None]*normal+friction)
            spin += dt/I*(torque-R*np.cross(normal, friction))
            x += dt*v
        if damage and correct:
            cohesive.finish(contacts,x,dt)
        return x, v, spin, acc, alpha, touched, contacts

    while ticks:
        stride = 4
        if method in ("adaptive", "event", "contact", "accelerated", "local"):
            # Bound predicted displacement and the acceleration correction.
            speed2 = max(dot(v, v).max(), R**2*dot(spin, spin).max())
            accel2 = max(dot(acc, acc).max(), R**2*dot(alpha, alpha).max())
            severity = max(np.sqrt(speed2)*DT/(.025*R), np.sqrt(accel2)*DT/.25)
            stride = 1 if severity > 2 else 2 if severity > 1 or recent else 4
        stride = min(stride, ticks)
        ticks -= stride
        dt = cap*stride/4
        remaining = dt
        before = contacts.stats['broken']+contacts.stats['joins']
        while remaining > 0:
            if method in ("event", "contact", "accelerated", "local"):
                def trial(h):
                    if method in ("accelerated", "local"):
                        pred = advance(x.copy(), v.copy(), spin.copy(), acc, alpha,
                                       touched.copy(), contacts.fork(), h*.5, True)
                        return advance(x.copy(), v.copy(), spin.copy(), pred[3], pred[4],
                                       touched.copy(), contacts.fork(), h, True, True)
                    return advance(x.copy(), v.copy(), spin.copy(), acc, alpha,
                                   touched.copy(), contacts.fork(), h, True)

                used, state, calls = locate_rupture(trial, remaining, cap/256)
                x, v, spin, acc, alpha, touched, contacts = state
                contacts.stats['evaluations'] += calls
                remaining -= used
            else:
                x, v, spin, acc, alpha, touched, contacts = advance(
                    x, v, spin, acc, alpha, touched, contacts, remaining, False)
                remaining = 0.
        if contacts.stats['broken']+contacts.stats['joins'] != before:
            recent = 8
        else:
            recent = max(0, recent-stride)
    comp = contacts.component
    if components is not None:
        components.append(comp.copy())
    count = np.bincount(comp)
    momentum = scatter(len(count), comp, v)
    energy = .5*M*dot(momentum, momentum)/count
    work = np.bincount(comp, touched)*(.04+.35*wet)*np.pi*R**2
    held = energy < work
    keep = ~held[comp] & (comp == np.where(held, 0, count).argmax())
    group = np.where(held[comp], 0, np.where(keep, 2, 1))
    live = contacts.radius > 0
    rem = Ice(x, contacts.pairs[live], contacts.radius[live]).subset(keep)
    if damage:
        inside = live & keep[contacts.pairs].all(axis=1)
        if contacts.rate:
            rem.memory = contacts.memory[inside]
            if contacts.cracking:
                rem.flaws = contacts.flaws[inside]
        rem.peak, rem.shear, rem.angle = contacts.peak[inside], contacts.shear[inside], contacts.angle[inside]
        contacts.rebuild(x)
        s = contacts.stats
        s['output_J'] = cohesive.energy(contacts,x,v,spin,plane,normal)
        s['residual_J'] = s['input_J']-s['output_J']-s['fracture_J']-s['wall_J']-s['pair_J']-s['visc_J']-s['plastic_J']
        s['abs_J'] = abs(s['residual_J'])
    return rem, spin[keep], group, x, contacts.stats


def chain(seed, size, steps=160, heal=True, method="legacy", snapshots=None, history=None, climate=None, max_attempts=24, checkpoint=None):
    rng = np.random.default_rng(seed)
    camera = np.random.default_rng(seed+100000)
    age, temp = rng.uniform(300, 7200), -9
    if climate is not None:
        temp, age = climate
    ice = grow(rng, size, age, temp, rng.uniform(.38, .54))
    spin = np.zeros_like(ice.x)
    ids = np.arange(len(ice.x))
    stats = Counter(initial=len(ice.x))
    wet = rng.uniform(.03, .5)
    rows = []
    for _ in range(max_attempts):
        if len(ice.x) < 3 or len(rows) == 8:
            break
        normal = rng.normal(size=3)
        normal /= np.linalg.norm(normal)
        speed = rng.uniform(1.2, 3.5)
        if snapshots is not None:
            state = ice, normal, speed, wet, spin.copy()
        parts = [] if history is not None else None
        ice, spin, group, x, events = impact(ice, normal, speed, wet, spin, steps, heal, method, parts, temp)
        if history is not None:
            if np.any(group == 1):
                history.append((ids.copy(), group.copy(), parts[0]))
            ids = ids[group == 2]
        stats.update(events)
        stats['attempts'] += 1
        held, chips, main = np.bincount(group, minlength=3)
        stats.update(held=int(held), chips=int(chips))
        if checkpoint and stats['attempts'] == checkpoint:
            for field in ('held','chips','broken','fracture_J'):
                stats['early_'+field] = stats[field]
        assert stats['held']+stats['chips']+len(ice.x) == stats['initial']
        if chips:
            if snapshots is not None:
                snapshots.append(state)
            rows.append((seed, len(rows)+1, held/len(group), chips/(chips+main),
                         len(group), observe(x, group, camera)))
    stats['remaining'] = len(ice.x)
    return rows, stats


def benchmark(n, size, steps, heal):
    start = time.perf_counter()
    runs = [chain(seed, size, steps, heal) for seed in range(n)]
    elapsed = time.perf_counter()-start
    total = sum((s for _, s in runs), Counter())
    print('size,steps,heal,chains,reached', size, steps, heal, n,
          [sum(len(r) >= g for r, _ in runs) for g in (6, 7, 8)])
    print(total, 'kg residual', M*(total['initial']-total['held']-total['chips']-total['remaining']))
    print('mass kg', M*total['initial'], 'ms/impact', 1000*elapsed/total['attempts'])
    evaluate([r for rows, _ in runs for r in rows])
    tracemalloc.start()
    chain(0, size, steps, heal)
    print('traced peak MiB seed0', tracemalloc.get_traced_memory()[1]/2**20)
    tracemalloc.stop()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--chains', type=int, default=32)
    parser.add_argument('--size', type=int, default=7)
    parser.add_argument('--steps', type=int, default=160)
    parser.add_argument('--no-heal', action='store_true')
    parser.add_argument('--refine', type=int, default=0,
                        help='compare this many seeds with 2x and 4x substeps')
    args = parser.parse_args()
    if args.size < 5 or args.chains < 4 or args.steps < 160:
        parser.error('minimum size 5, 4 chains and 160 steps')
    if args.refine > 0:
        results = [[chain(seed, args.size, args.steps*k, not args.no_heal)[0]
                    for k in (1, 2, 4)] for seed in range(args.refine)]
        for j in (0, 1):
            diff = [np.subtract(a[2:4], b[2:4]) for run in results
                    for a, b in zip(run[j][5:], run[j+1][5:])]
            print('steps,matched deep events,MAE pp', args.steps*2**j, len(diff),
                  100*np.abs(diff).mean(0) if diff else None)
    else:
        benchmark(args.chains, args.size, args.steps, not args.no_heal)
