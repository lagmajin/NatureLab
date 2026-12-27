"""Analytic virtual silhouettes only. No image buffers or camera rendering.
Run after python tools/check_snow_limbs.py --save-impacts.
"""
import argparse
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Radius of the sphere giving 1000 px^2 at 1 gram for unit magnification.
R = np.sqrt(1000 / np.pi)
MIN_AREA = 9
IDX = np.triu_indices(3)
BASIS = np.zeros((6, 3, 3))
BASIS[np.arange(6), *IDX] = 1
BASIS[np.arange(6), IDX[1], IDX[0]] = 1


def planes():
    # Three orthogonal normals, then three oblique ones.
    frames = []
    for v in np.vstack((np.eye(3), [[1, 1, 1], [-1, 1, 1], [1, -1, 1]])):
        v = v / np.linalg.norm(v)
        a = np.cross(v, np.eye(3)[np.argmin(abs(v))])
        a /= np.linalg.norm(a)
        frames.append([a, np.cross(a, v)])
    return np.array(frames)


CAM = planes()
# Each calibrated orthographic ellipse gives three linear constraints on Q.
DESIGN = np.einsum('vai,kij,vbj->vabk', CAM, BASIS, CAM)[:, [0, 0, 1], [0, 1, 1]]


def bodies(masses, rng):
    # Random triaxial axes. Flatten the adhered component at fixed volume.
    shape = rng.normal(0, .30, masses.shape+(3,))
    shape[:, 1, 2] -= .65
    axes = np.exp(shape-shape.mean(axis=-1, keepdims=True))
    axes *= R*np.cbrt(masses[..., None]/.001)
    rot, _ = np.linalg.qr(rng.normal(size=masses.shape+(3, 3)))
    return (rot*axes[..., None, :]**2) @ rot.swapaxes(-2, -1)


def observe(q, rng, noise=.03):
    # Perturb projected major/minor axes independently. Relative area
    # standard deviation approximately noise; slight uncertainty in tilt.
    shape = CAM @ q[..., None, :, :] @ CAM.swapaxes(-2, -1)
    return perturb(shape, rng, noise)


def perturb(shape, rng, noise=.03):
    vals, vec = np.linalg.eigh(shape)
    angle = rng.normal(0, noise/2, vals.shape[:-1])
    c, s = np.cos(angle), np.sin(angle)
    twist = np.stack((c, -s, s, c), -1).reshape(vec.shape)
    vec = twist @ vec
    vals *= (1+rng.normal(0, noise/np.sqrt(2), vals.shape))**2
    return (vec*vals[..., None, :]) @ vec.swapaxes(-1, -2)


def reconstruct(obs, zoom, threshold=MIN_AREA):
    """Return estimated mass, recovered Q and number of usable silhouettes.
    Missing components are NaN. No access to true axes or masses.
    """
    views = obs.shape[-3]
    area = np.pi*np.sqrt(np.maximum(0, np.linalg.det(obs)))*zoom**2
    pixels = np.rint(area) if threshold else area
    valid = (pixels >= threshold) & (area > 0)
    scale = np.divide(pixels, area, out=np.zeros_like(area), where=valid)
    flat = (obs*scale[..., None, None]).reshape(-1, views, 2, 2)
    flags = valid.reshape(-1, views)
    result = np.full((len(flat), 3, 3), np.nan)
    masks = flags @ (1 << np.arange(views))
    for mask in np.unique(masks):
        chosen = masks == mask
        use = flags[np.argmax(chosen)]
        if not mask:
            continue
        if views == 1:
            r2 = np.sqrt(np.linalg.det(flat[chosen, 0]))
            result[chosen] = r2[:, None, None]*np.eye(3)
            continue
        a = DESIGN[:views][use].reshape(-1, 6)
        if np.linalg.matrix_rank(a) < 6:
            continue
        b = flat[chosen][:, use][:, :, [0, 0, 1], [0, 1, 1]].reshape(chosen.sum(), -1)
        coeff = b @ np.linalg.pinv(a).T
        q = np.einsum('nk,kij->nij', coeff, BASIS)
        q[np.linalg.eigvalsh(q)[:, 0] <= 0] = np.nan
        result[chosen] = q
    result = result.reshape(obs.shape[:-3]+(3, 3))
    with np.errstate(invalid='ignore'):
        mass = .001*np.sqrt(np.linalg.det(result))/R**3
    return mass, result, valid.sum(axis=-1)


def rates(m):
    # Fragmentation conditional on non-adhering mass. No closure normalization.
    with np.errstate(invalid='ignore', divide='ignore'):
        out = np.column_stack((m[:, 1]/m[:, 0], m[:, 2]/(m[:, 0]-m[:, 1])))
    out[m[:, 0] <= m[:, 1], 1] = np.nan
    return out


def correct(m, visible, generation, train, training_rates):
    """Conditional imputation. Never use a held-out mass, velocity or rate.
    Training rows and measured rows share visibility and scale conventions.
    """
    estimated = rates(m)
    known = np.isfinite(estimated)
    # Prior-only predictions must be identifiable in the report.
    prior = np.zeros_like(estimated)
    blended = np.zeros_like(estimated)
    for g in np.unique(generation):
        ref = np.where(train & (generation == g))[0]
        if not len(ref):
            raise ValueError("no training events for generation")
        group = np.where(generation == g)[0]
        prior[group] = training_rates[ref].mean(axis=0)
        # Fit one shrinkage weight per generation and rate using training
        # errors only. Incomplete observations retain their conditional guess.
        for k in range(2):
            ok = ref[known[ref, k]]
            weight = 0.
            if len(ok) >= 3:
                delta = estimated[ok, k]-prior[ok, k]
                residual = training_rates[ok, k]-prior[ok, k]
                weight = np.clip(delta @ residual/max(1e-20, delta @ delta), 0., 1.)
            blended[group, k] = prior[group, k]+weight*(estimated[group, k]-prior[group, k])
        test = group[~train[group] & ~known[group].all(axis=1)]
        if not len(test):
            continue
        # Condition on censoring pattern and log incident mass when available.
        dist = abs(visible[test, None]-visible[ref]).sum(axis=-1).astype(float)
        size = np.log(np.where(np.isfinite(m[:, 0]), m[:, 0], 1))
        usable = np.isfinite(m[test, 0])[:, None] & np.isfinite(m[ref, 0])
        dist += np.where(usable, abs(size[test, None]-size[ref]), 0)
        weight = np.exp(-dist)
        weight /= weight.sum(axis=1, keepdims=True)
        guess = weight @ training_rates[ref]
        estimated[test] = np.where(known[test], estimated[test], guess)
    return estimated, known, prior, np.where(known, blended, estimated)


def solve(obs, zoom, generation, train, labels):
    m, q, visible = reconstruct(obs, zoom)
    y, known, prior, blended = correct(m, visible, generation, train, labels)
    return y, known, prior, m, q, visible, blended


def benchmark(args):
    times = []
    for _ in range(7):
        t = time.perf_counter()
        solve(*args)
        times.append(1000*(time.perf_counter()-t))
    tracemalloc.start()
    out = solve(*args)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return dict(ms=round(float(np.median(times)), 3), peakKiB=round(peak/1024),
                inputKiB=round(args[0].nbytes/1024)), out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', nargs='?', type=Path, default=ROOT/'preview/snow-impacts.json')
    parser.add_argument('--seeds', type=int, default=12)
    args = parser.parse_args()
    scene = next(s for s in json.loads(args.source.read_text()) if s['deep'])
    # At generation >=6 each incident parcel can produce one distinct daughter.
    rows = np.array([r for r in scene['rows'] if r[0] >= 6 and r[7]], float)
    generation = rows[:, 0].astype(int)
    train = rows[:, 8].astype(int) % 2 == 0
    test = ~train
    masses = rows[:, 1:5]
    truth = rates(masses)
    labels = np.where(train[:, None], truth, np.nan)
    if not np.isfinite(truth).all() or not np.allclose(masses[:, 1:].sum(axis=1), masses[:, 0], atol=0):
        raise ValueError("invalid mass ledger")
    print('eligible train/test', train.sum(), test.sum(), 'test by generation',
          np.unique(generation[test], return_counts=True))
    scores = {}
    for seed in range(args.seeds):
        rng = np.random.default_rng(801+seed)
        q = bodies(masses, rng)
        if seed == 0:
            ideal, recovered, _ = reconstruct(observe(q, np.random.default_rng(0), 0), 1, 0)
            assert np.allclose(recovered, q, rtol=1e-9, atol=1e-14)
            assert np.allclose(ideal, masses, rtol=1e-9, atol=0)
        obs = observe(q, rng)
        for zoom in (1, 16, 64, 256):
            for v in (1, 3, 6):
                inputs = (obs[..., :v, :, :], zoom, generation, train, labels)
                if seed == 0:
                    timing, out = benchmark(inputs)
                    print('cost', zoom, v, timing)
                else:
                    out = solve(*inputs)
                y, known, prior, m, shape, visible, blended = out
                assert np.isfinite(y[test]).all() and np.isfinite(blended[test]).all()
                bad = ~np.isfinite(m)
                # Same population for all three predictors. Fallback replaces
                # missing rates by the unconditional generation mean.
                base = np.where(known, y, prior)
                zero = np.where(known, y, 0.)
                complete = ~bad.any(axis=1)
                good = ~bad & (masses > 0)
                shape_error = np.linalg.norm(shape-q, axis=(-2, -1))/np.maximum(1e-30, np.linalg.norm(q, axis=(-2, -1)))
                for g in (0, 6, 7, 8):
                    use = test & ((generation == g) if g else True)
                    if not use.any():
                        continue
                    def mae(a):
                        return (100*abs(a[use]-truth[use]).mean(axis=0)).tolist()
                    key = (zoom, v, g)
                    scores.setdefault(key, []).append([100*complete[use].mean(),
                        100*(visible[use].sum(axis=1)==0).mean(),
                        *mae(zero), *mae(base), *mae(y), *mae(prior),
                        *mae(blended), 100*shape_error[use][good[use]].mean() if good[use].any() else -1])
    print('zoom views generation : complete%, invisible%, zero MAEs, fallback MAEs, corrected MAEs, prior MAEs, blended MAEs (pp), Q relative error % (-1 unavailable)')
    for key, values in scores.items():
        if key[2] == 0 or key[:2] == (64, 6):
            print(key, np.round(np.mean(values, axis=0), 4).tolist())


if __name__ == '__main__':
    main()
