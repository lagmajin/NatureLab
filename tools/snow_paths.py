"""Paired path and empirical mass spectrum convergence for snow_recontact."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import tracemalloc

import numpy as np
from scipy.stats import wasserstein_distance
from snow_recontact import M, chain, evaluate


def partition(item):
    ids, group, labels = item
    blocks = {}
    for grain, kind, label in zip(ids, group, labels):
        blocks.setdefault((int(kind), int(label)), []).append(int(grain))
    return sorted((k, members) for (k, _), members in blocks.items())


def run(job):
    seed, steps, method = job
    history = []
    start = time.process_time()
    rows, stats = chain(seed, 7, steps, method=method, history=history)
    elapsed = time.process_time()-start
    return dict(method=method, seed=seed, steps=steps, cpu=elapsed, stats=dict(stats),
                rows=[list(r[:-1])+[r[-1].tolist()] for r in rows],
                paths=[partition(h) for h in history])


def spectrum(paths):
    # Include all detached free pieces, including singletons, no main/held.
    return np.array([len(ids) for path in paths for k, ids in path if k == 1])


def jaccard(a, b):
    def fragments(path):
        return {i for k, ids in path if k == 1 for i in ids}
    left, right = fragments(a), fragments(b)
    return len(left & right)/len(left | right)


def distances(a, b):
    return np.array([wasserstein_distance(a, b), wasserstein_distance(a, b, a, b)])


def spectrum_bootstrap(data, draws):
    """On unit lattice W1 equals L1 distance between cumulative probabilities."""
    bins = 1+max(int(a.max()) for level in data for a in level)
    # One row per seed; resample each seed as a block at all resolutions.
    hist = np.array([[np.bincount(a, minlength=bins) for a in level] for level in data])
    multiplicity = np.stack([np.bincount(row, minlength=hist.shape[1]) for row in draws])
    counts = multiplicity @ hist
    output = []
    for weights in (counts, counts*np.arange(bins)):
        cumulative = np.cumsum(weights, axis=-1)
        cdf = cumulative/cumulative[..., -1:]
        output.append(np.abs(np.diff(cdf, axis=0)).sum(-1))
    return np.stack(output, -1)


def path_stats(a, b):
    p = list(zip(a["paths"][5:], b["paths"][5:]))
    diff = np.abs(np.subtract(np.array([r[2:4] for r in a["rows"][5:]]),
                              np.array([r[2:4] for r in b["rows"][5:]])))
    return [float(a["paths"] == b["paths"]), np.mean([x == y for x,y in p]),
            np.mean([jaccard(x, y) for x,y in p]), *100*diff.mean(0)]


def report(runs):
    grid = {}
    for r in runs:
        grid.setdefault(r['steps'], {})[r['seed']] = r
    for steps in (160, 320, 640):
        batch = list(grid[steps].values())
        s = Counter()
        for r in batch:
            s.update(r['stats'])  # Counter addition discards signed residuals
        residual = s['initial']-s['held']-s['chips']-s['remaining']
        print(steps, s, 'residual kg', residual*M,
              'ms/impact', 1000*sum(r['cpu'] for r in batch)/s['attempts'])
        if s['input_J']:
            # Independent recomputation on the aggregate, with signs retained.
            loss = sum(s[k] for k in ('fracture_J','pair_J','wall_J','visc_J','plastic_J'))
            if s['micro_J']:
                print('microcracks mJ (included in fracture)',1000*s['micro_J'])
            if s["plastic_J"] or s["visc_J"]:
                print("viscous, plastic mJ",1000*s["visc_J"],1000*s["plastic_J"])
            balance = s['input_J']-s['output_J']-loss
            if not np.isclose(balance,s['residual_J'],rtol=1e-8,atol=1e-14):
                raise ValueError("inconsistent energy ledger")
            print("input,output,fracture,pair,wall,residual,absolute mJ",
                  [1000*s[k+'_J'] for k in ('input','output','fracture','pair','wall','residual','abs')])
            print("signed %,absolute %,worst seed absolute %,refined %",
                  100*balance/s['input_J'], 100*s['abs_J']/s['input_J'],
                  max(100*r['stats']['abs_J']/r['stats']['input_J'] for r in batch),
                  100*s['fine']/s['eligible'])
        if s['eligible'] and s['large_cuts']:
            print('local % / previously flagged large cuts % / large-cut precision %',
                  100*s['fine']/s['eligible'],
                  100*s['large_warned']/max(s['large_cuts'],1),
                  100*s['large_warned']/max(s['alarms'],1))
        print('reached', [sum(len(r['rows']) >= g for r in batch) for g in (6,7,8)])
        pieces = spectrum([p for r in batch for p in r['paths'][5:]])
        if pieces.size:
            print('N pieces,mean grains,max,singleton %,mass in >=10 grain %', len(pieces),
                  pieces.mean(), pieces.max(), 100*(pieces == 1).mean(),
                  100*pieces[pieces >= 10].sum()/pieces.sum())
        if steps == 640:
            evaluate([row for r in batch for row in r['rows']])
    print('grain mass micrograms', M*1e9)
    for n in (160, 320):
        pairs = [(a, grid[2*n][s]) for s, a in grid[n].items()]
        print(n, 'identical paths through 8', sum(len(a['paths']) == len(b['paths']) == 8
                                                   and a['paths'] == b['paths'] for a, b in pairs))
        for gen in (6,7,8,0):
            obs = [(a['paths'][i], b['paths'][i],
                    np.subtract(a['rows'][i][2:4], b['rows'][i][2:4]))
                   for a,b in pairs for i in range(5,min(len(a['paths']),len(b['paths'])))
                   if not gen or i+1 == gen]
            if not obs:
                continue
            left, right, diff = zip(*obs)
            print('gen,n,identical,chip Jaccard,MAE pp,W1 grains (count,mass)', gen, len(obs),
                  sum(a == b for a,b,_ in obs), np.mean([jaccard(a,b) for a,b,_ in obs]),
                  100*np.abs(diff).mean(0), distances(spectrum(left), spectrum(right)))
    # Diagnostic only: retain every seed in the primary result.
    for n in (160,320):
        paired = [(s, spectrum(grid[n][s]['paths'][5:8]), spectrum(grid[2*n][s]['paths'][5:8]))
                  for s in grid[n] if min(len(grid[k][s]['paths']) for k in (n,2*n)) == 8]
        if len(paired) > 1:
            sensitivity = []
            for skip, _, _ in paired:
                a,b = (np.concatenate([item[j] for item in paired if item[0] != skip])
                       for j in (1,2))
                sensitivity.append((distances(a,b)[1], skip))
            print(n, 'leave-one-out mass W1 (distance, seed removed), min/max',
                  min(sensitivity), max(sensitivity))
    # Resample entire seed triplets to preserve correlated generations.
    seeds = [s for s in grid[160] if all(len(grid[n][s]['paths']) == 8 for n in grid)]
    if not seeds:
        return
    data = [[spectrum(grid[n][s]['paths'][5:]) for s in seeds] for n in (160,320,640)]
    # Bootstrap and paired changes use a single common cohort. Keep the
    # pairwise estimates above to expose attrition instead of hiding it.
    print('complete seeds', len(seeds))
    for level, n in enumerate((160,320)):
        print(n, 'complete-cohort W1', distances(
              np.concatenate(data[level]), np.concatenate(data[level+1])))
    draws = np.random.default_rng(421).integers(len(seeds), size=(1000,len(seeds)))
    w = spectrum_bootstrap(data, draws)
    q = [2.5,50,97.5]
    print('complete chains, bootstrap W1 change 2.5/50/97.5%', len(seeds),
          np.percentile(w[1]-w[0], q, axis=0))
    metrics = np.array([[path_stats(grid[n][s], grid[2*n][s]) for s in seeds]
                        for n in (160,320)])
    print('paired change: path,partition,Jaccard,adhesion MAE,split MAE',
          np.percentile((metrics[1]-metrics[0])[draws].mean(1), q, axis=0))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--chains', type=int, default=24)
    cli.add_argument('--workers', type=int, default=12)
    cli.add_argument('--file', type=Path, default=Path('preview/contact-paths.jsonl'))
    cli.add_argument('--method', choices=['contact','accelerated','local','damage'], default='contact')
    cli.add_argument('--report', action='store_true')
    cli.add_argument('--first', type=int, help='Report only the first N seeds')
    args = cli.parse_args()
    if args.method != 'contact' and args.file == Path('preview/contact-paths.jsonl'):
        args.file = Path('preview')/(args.method+'-paths.jsonl')
    if not args.report:
        args.file.parent.mkdir(exist_ok=True, parents=True)
        jobs = [(s, n, args.method) for n in (640,320,160) for s in range(args.chains)]
        with ProcessPoolExecutor(args.workers) as pool, args.file.open('w') as f:
            for result in pool.map(run, jobs):
                print(json.dumps(result), file=f, flush=True)
        for n in (160,320,640):
            tracemalloc.start()
            chain(0, 7, n, method=args.method)
            print(n, 'peak MiB', tracemalloc.get_traced_memory()[1]/2**20, flush=True)
            tracemalloc.stop()
    runs = [json.loads(line) for line in args.file.read_text().splitlines()]
    if any(r.get("method", "contact") != args.method for r in runs):
        cli.error("Input method differs from --method")
    report([r for r in runs if args.first is None or r['seed'] < args.first])
