"""Independent, paired climate trials on identical snow aggregates."""
import argparse
import json
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from snow_calibration import calibration, fit, fit_network, REFERENCE
from snow_paths import chain, partition, report, spectrum, evaluate


def run(job):
    seed, steps, climate, *limit = job
    method = limit.pop() if len(limit)>2 else 'damage'
    history = []
    params = limit[1] if len(limit)>1 else fit()
    with calibration(params):
        start = time.process_time()
        rows, stats = chain(seed, 7, steps, method=method, history=history, climate=climate, max_attempts=limit[0] if limit else 24, checkpoint=3 if len(limit)>1 else None)
        elapsed = time.process_time()-start
    return dict(method=method,seed=seed, steps=steps, climate=climate, params=list(params), cpu=elapsed, stats=dict(stats),
                rows=[list(r[:-1])+[r[-1].tolist()] for r in rows],
                paths=[partition(h) for h in history])


def climate_report(data):
    """Compare equal seed weights. The cap is 24 trials or eight splits."""
    if len({r.get('method','damage') for r in data}) != 1:
        raise ValueError('mixed material laws')
    if len({tuple(r.get('params', ())) for r in data}) != 1:
        raise ValueError('mixed calibrations')
    if 'params' not in data[0]:
        print('Legacy data: calibration parameters not recorded')
    keys = {(tuple(r['climate']),r['steps'],r['seed']) for r in data}
    if len(keys) != len(data):
        raise ValueError('duplicate climate, resolution and seed')
    for r in data:
        s = r['stats']
        if s['initial'] != sum(s.get(k,0) for k in ('held','chips','remaining')):
            raise ValueError('mass ledger mismatch')
        if not 0 <= s.get('surface_J',0)+s.get('shield_J',0) <= s.get('micro_J',0)+1e-16:
            raise ValueError('surface energy exceeds released work')
        if not 0 <= s.get('micro_J',0) <= s.get('fracture_J',0)+1e-16:
            raise ValueError('microcrack loss outside fracture ledger')
        balance = s['input_J']-sum(s.get(k+'_J',0) for k in ('output','pair','wall','fracture','visc','plastic'))
        if not np.isclose(balance,s['residual_J'],rtol=1e-8,atol=1e-14):
            raise ValueError('energy ledger mismatch')
    groups = {}
    early = any("early_chips" in r["stats"] for r in data)
    for r in data:
        if r['steps'] == 320:
            groups.setdefault(tuple(r['climate']),{})[r['seed']] = r
    if len(groups) != 4:
        raise ValueError('expected a two by two climate matrix')
    seeds = sorted(set.intersection(*(set(v) for v in groups.values())))
    if not seeds or any(len(group)!=len(seeds) for group in groups.values()):
        raise ValueError('incomplete matched seeds')
    for n in {r['steps'] for r in data}:
        if sorted(r['seed'] for r in data if r['steps']==n and tuple(r['climate'])==REFERENCE) != seeds:
            raise ValueError('unmatched reference resolution')
    effects = {}
    for seed in seeds:
        assert len({v[seed]['stats']['initial'] for v in groups.values()}) == 1
    for key,group in sorted(groups.items()):
        rows = [group[s] for s in seeds]
        stats = [r['stats'] for r in rows]
        def total(k):
            return sum(s.get(k,0) for s in stats)
        assert all(s['initial']==s['chips']+s['held']+s['remaining'] for s in stats)
        def metrics(s):
            if early:
                return [100*s["early_chips"]/s["initial"],100*s["early_held"]/s["initial"],
                        s["early_broken"], 1e6*s["early_fracture_J"]]
            return [100*s['chips']/s['initial'], 100*s['held']/s['initial'],
                    100*s['chips']/s['initial']/s['attempts'], s['attempts'],
                    s['broken']/s['attempts']]
        effects[key] = np.array([metrics(s) for s in stats])
        pieces = spectrum([p for r in rows for p in r['paths'][5:]])
        if early:
            print(key, 'first 3 trials: chips %, held %, broken, fracture microJ',
                  effects[key].mean(0).round(5))
            if key != REFERENCE:
                print('3-trial energy abs %, ms/impact', 100*total('abs_J')/total('input_J'),
                      1000*sum(r['cpu'] for r in rows)/total('attempts'))
            continue
        print(key, 'reach', [sum(len(r['rows'])>=g for r in rows) for g in (6,7,8)],
              'chips %, held %, chips pp/attempt, attempts, broken/attempt',
              effects[key].mean(0).round(5), 'deep N,mean,max',
              (len(pieces),pieces.mean(),pieces.max()) if pieces.size else None)
        print('mass', [total(k) for k in ('initial','held','chips','remaining')],
              'energy mJ', [round(1000*total(k+'_J'),7) for k in
              ('input','output','fracture','pair','wall','residual','abs')],
              'abs %', 100*total('abs_J')/total('input_J'),
              'ms/impact', 1000*sum(r['cpu'] for r in rows)/total('attempts'))
        evaluate([row for r in rows for row in r['rows']])
    draws = np.random.default_rng(312).integers(len(seeds),size=(2000,len(seeds)))
    for a,b in [((-10,600),(-3,600)),((-10,3600),(-3,3600)),
                ((-10,600),(-10,3600)),((-3,600),(-3,3600))]:
        diff = effects[b]-effects[a]
        print('paired',a,'to',b,'mean',diff.mean(0).round(5),'bootstrap 95%',
              np.percentile(diff[draws].mean(1),[2.5,97.5],axis=0).round(5))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--chains',type=int,default=16)
    cli.add_argument('--workers',type=int,default=16)
    cli.add_argument('--file',type=Path,default=Path('preview/calibrated.jsonl'))
    cli.add_argument('--report',action='store_true')
    cli.add_argument('--memory',action='store_true')
    cli.add_argument('--fixed',action='store_true',help='Three matched impacts, 320 substeps')
    cli.add_argument('--network',action='store_true')
    cli.add_argument('--rate',action='store_true')
    cli.add_argument('--crack',action='store_true')
    cli.add_argument('--wave',action='store_true')
    cli.add_argument('--coupled',action='store_true')
    cli.add_argument('--tip',action='store_true')
    cli.add_argument('--shared',action='store_true')
    args = cli.parse_args()
    if args.shared:
        args.tip=True
        if args.file == Path('preview/calibrated.jsonl'):
            args.file=Path('preview/shared.jsonl')
    if args.tip:
        args.coupled=True
        if args.file == Path('preview/calibrated.jsonl'):
            args.file=Path('preview/tip.jsonl')
    if args.coupled:
        args.wave=True
        if args.file == Path('preview/calibrated.jsonl'):
            args.file=Path('preview/coupled.jsonl')
    if args.wave:
        args.crack = True
        if args.file == Path('preview/calibrated.jsonl'):
            args.file = Path('preview/wave.jsonl')
    if args.crack:
        args.rate = True
        if args.file == Path('preview/calibrated.jsonl'):
            args.file = Path('preview/crack.jsonl')
    selected = 'shared' if args.shared else 'tip' if args.tip else 'coupled' if args.coupled else 'wave' if args.wave else 'crack' if args.crack else ('rate' if args.rate else 'damage')
    if args.rate:
        args.network = True
        if args.file == Path('preview/calibrated.jsonl'):
            args.file = Path('preview/rate.jsonl')
    if args.network and args.file == Path('preview/calibrated.jsonl'):
        args.file = Path('preview/network.jsonl')
    if args.fixed and args.network:
        cli.error('network jobs already include a 3-impact checkpoint')
    if args.fixed and args.file == Path('preview/calibrated.jsonl'):
        args.file = Path('preview/calibrated-fixed.jsonl')
    if args.memory:
        with calibration(fit_network() if args.network else fit()):
            for n in (160,320,640):
                tracemalloc.start()
                chain(0,7,n,method=selected,climate=REFERENCE)
                print(n,'MiB',tracemalloc.get_traced_memory()[1]/2**20,flush=True)
                tracemalloc.stop()
    elif args.report:
        data = [json.loads(l) for l in args.file.read_text().splitlines()]
        if any(r.get('method','damage') != selected for r in data):
            cli.error('material law does not match input file')
        if not args.fixed and {r['steps'] for r in data} != {160,320,640}:
            cli.error('expected three reference resolutions')
        climate_report(data)
        if not args.fixed:
            report([r for r in data if tuple(r['climate'])==REFERENCE])
    else:
        tasks = [(s,n,c) for n,c in [(160,REFERENCE),(320,REFERENCE),(640,REFERENCE),
                 (320,(-10,600)),(320,(-3,600)),(320,(-3,3600))] for s in range(args.chains)]
        if args.fixed:
            tasks = [(s,n,c,3) for s,n,c in tasks if n == 320]
        if args.network:
            params = fit_network()
            tasks = [(s,n,c,24 if c==REFERENCE else 3,params,selected) for s,n,c,*_ in tasks]
        args.file.parent.mkdir(exist_ok=True,parents=True)
        with ProcessPoolExecutor(args.workers) as pool,args.file.open('w') as f:
            for r in pool.map(run,tasks):
                print(json.dumps(r),file=f,flush=True)
