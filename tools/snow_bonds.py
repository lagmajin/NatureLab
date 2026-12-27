"""Reduced bonded ice lattice. SI units, no scene or image buffers."""
from dataclasses import dataclass
import argparse
import time
import tracemalloc

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from snow_multiview import CAM

R = .00025
M = 917*4*np.pi*R**3/3
K = 400.  # effective compliance includes bending of the neck
DT = .12*np.sqrt(M/K)


@dataclass
class Ice:
    x: np.ndarray
    edges: np.ndarray
    neck: np.ndarray

    def subset(self, keep):
        remap = np.cumsum(keep)-1
        inside = keep[self.edges].all(axis=1)
        return Ice(self.x[keep], remap[self.edges[inside]], self.neck[inside])

    def labels(self):
        n = len(self.x)
        graph = coo_matrix((np.ones(len(self.edges)), self.edges.T), shape=(n, n))
        return connected_components(graph, directed=False)[1]


def grow(rng, size, age, temp, fill):
    # Site-diluted, randomly oriented FCC sphere. Vacancies are explicit.
    a = np.indices((2*size+1,)*3).reshape(3, -1).T-size
    a = a[(a.sum(1)%2 == 0) & ((a*a).sum(1) <= size**2)]
    a = a[rng.random(len(a)) < fill]
    x = (a @ np.linalg.qr(rng.normal(size=(3, 3)))[0])*(R*np.sqrt(2))
    edges = cKDTree(x).query_pairs(2.00001*R, output_type='ndarray')
    ratio = .105*(1+age*np.exp(.07*min(temp, 0))/60)**.18
    neck = R*np.clip(ratio*rng.uniform(.65, 1.35, len(edges)), .03, .5)
    ice = Ice(x, edges, neck)
    labels = ice.labels()
    return ice.subset(labels == np.bincount(labels).argmax())


def impact(ice, normal, speed, wet, steps=128):
    """Small-displacement vector springs, irreversible tensile/shear failure."""
    dt = DT*128/steps
    x, edges, neck = ice.x, ice.edges, ice.neck
    gap = x @ normal
    gap -= gap.min()
    u = np.zeros_like(x)
    v = np.tile(-normal*speed, (len(x), 1))
    i, j = edges.T
    axis = (x[j]-x[i])/(2*R)
    area = np.pi*neck**2
    k = K*(neck/(.25*R))**2
    limit = 1.6e5*area
    live = np.ones(len(i), bool)
    touched = np.zeros(len(x), bool)
    for _ in range(steps):
        delta = u[j]-u[i]
        axial = np.einsum('ij,ij->i', delta, axis)
        shear = delta-axial[:, None]*axis
        load2 = np.maximum(axial, 0)**2+.45*np.einsum('ij,ij->i', shear, shear)
        live &= k*k*load2 < limit**2
        f = (k*live)[:, None]*(delta-.45*shear)
        force = np.column_stack([
            np.bincount(i, w, len(x))-np.bincount(j, w, len(x)) for w in f.T])
        penetration = np.maximum(0, -gap-u@normal)
        touched |= penetration > 0
        wall = K*penetration-.8*np.sqrt(K*M)*np.minimum(v@normal, 0)*(penetration > 0)
        v += dt/M*(force+wall[:, None]*normal)
        u += dt*v
    damaged = Ice(x, edges[live], neck[live])
    labels = damaged.labels()
    count = np.bincount(labels)
    # Wall adhesion work competes with translational escape energy.
    momentum = np.stack([np.bincount(labels, w) for w in v.T], 1)
    energy = .5*M*(momentum**2).sum(1)/count
    work = np.bincount(labels, touched)*(.04+.35*wet)*np.pi*R**2
    held = energy < work
    free = np.where(held, 0, count)
    main = free.argmax()
    keep = (labels == main) & ~held[labels]
    groups = np.where(held[labels], 0, np.where(keep, 2, 1))
    return damaged.subset(keep), groups, (~live).sum(), x+u


def observe(y, groups, rng):
    # Six point-cloud projections, nearest exposed grain per detector bin.
    # Assume category tracking after separation, never expose counts to fit.

    seen = []
    for camera in CAM:
        uv = np.floor(y @ camera.T/(1.6*R)+rng.random(2)).astype(int)
        order = np.argsort(y @ np.cross(*camera))
        key = uv[:, 0]*(np.ptp(uv[:, 1])+1)+uv[:, 1]
        unique = np.unique(key[order], return_index=True)[1]
        seen.append(np.bincount(groups[order[unique]], minlength=3))
    seen = np.array(seen)
    return np.r_[np.log1p(seen.mean(0)), np.log1p(seen.std(0)), (seen == 0).mean(0)]


def chain(seed, size, record=True, steps=128):
    rng = np.random.default_rng(seed)
    camera = np.random.default_rng(seed+100000)
    ice = grow(rng, size, rng.uniform(300, 7200), -9, rng.uniform(.38, .54))
    initial = len(ice.x)
    wet = rng.uniform(.03, .5)
    rows = []
    losses = 0
    broken = 0
    attempts = 0
    for _ in range(24):
        if len(ice.x) < 3 or len(rows) == 8:
            break
        attempts += 1
        normal = rng.normal(size=3)
        normal /= np.linalg.norm(normal)
        rem, group, snaps, positions = impact(ice, normal, rng.uniform(1.2, 3.5), wet, steps)
        broken += snaps
        held, chips, main = np.bincount(group, minlength=3)
        losses += held+chips
        assert losses+len(rem.x) == initial
        if chips > 0:
            features = observe(positions, group, camera) if record else None
            rows.append((seed, len(rows)+1, held/len(group), chips/(chips+main),
                         len(group), features))
        ice = rem
    return rows, initial, broken, attempts



def evaluate(rows):
    rows = [r for r in rows if r[1] >= 6]
    if not rows:
        print('No deep events')
        return
    y = np.array([r[2:4] for r in rows])
    gen = np.array([r[1] for r in rows])
    train = np.array([r[0]%2 == 0 for r in rows])
    if not train.any() or train.all():
        print('No independent split')
        return
    features = np.stack([r[-1] for r in rows])
    x = np.column_stack((features, gen))
    x = (x-x[train].mean(0))/np.maximum(x[train].std(0), .1)
    center = y[train].mean(0)
    coef = np.linalg.solve(x[train].T@x[train]+3*np.eye(x.shape[1]),
                           x[train].T@(y[train]-center))
    pred = np.clip(center+x@coef, 0, 1)
    prior = np.zeros_like(y)
    for g in (6, 7, 8):
        samples = y[train & (gen == g)]
        prior[gen == g] = samples.mean(0) if len(samples) else center
    for g in (6, 7, 8, 0):
        mask = ~train & ((gen == g) if g else True)
        if not mask.any():
            continue
        print('generation,test n,truth mean %,prior MAE pp,fit MAE pp', g, mask.sum(),
              *(np.round(100*a[mask].mean(0), 4) for a in (y, abs(y-prior), abs(y-pred))))
    for positive in (True, False):
        mask = ~train & ((y[:, 0] > 0) == positive)
        if mask.any():
            print('positive adhesion, n, true %, predicted %, MAE pp', positive,
                  mask.sum(), *(round(100*z[mask,0].mean(), 5)
                                for z in (y,pred,abs(y-pred))))
    print('test zero adhesion %, missing chip all views %',
          100*(y[~train, 0] == 0).mean(), 100*(features[~train, 7] == 1).mean())


def benchmark(n, size):
    start = time.perf_counter()
    runs = [chain(seed, size) for seed in range(n)]
    elapsed = time.perf_counter()-start
    rows = [row for run in runs for row in run[0]]
    print('size,mean grains,bonds broken,chains reaching 6/7/8', size,
          np.mean([r[1] for r in runs]), np.mean([r[2] for r in runs]),
          [sum(len(r[0]) >= g for r in runs) for g in (6, 7, 8)])
    print('ms/impact incl observations', 1000*elapsed/sum(r[3] for r in runs))
    evaluate(rows)
    tracemalloc.start()
    chain(0, size)
    print('traced peak MiB single chain', tracemalloc.get_traced_memory()[1]/2**20)
    tracemalloc.stop()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--chains', type=int, default=64)
    parser.add_argument('--size', type=int, default=10)
    args = parser.parse_args()
    if args.chains < 4 or args.size < 5:
        parser.error('need at least four chains and size >= 5')
    benchmark(args.chains, args.size)
    pairs = []
    for seed in range(min(12, args.chains)):
        coarse, fine = (chain(seed, args.size, False, steps)[0] for steps in (128, 256))
        pairs.extend([np.subtract(a[2:4], b[2:4]) for a, b in zip(coarse[5:], fine[5:])])
    print('matched deep events, time-step MAE pp', len(pairs), 100*np.abs(pairs).mean(0))
