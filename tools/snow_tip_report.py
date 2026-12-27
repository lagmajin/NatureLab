"""Paired tip GNN audit, errors in percentage points."""
import json
from pathlib import Path
import numpy as np
from snow_paths import spectrum, distances, jaccard


def main():
    rows=[json.loads(s) for s in Path('preview/tip-bench.jsonl').read_text().splitlines()]
    full,net=rows[::2],rows[1::2]
    assert len(full)==len(net)>0 and len(rows)%6==0
    for a,b in zip(full,net):
        assert (a['mode'],b['mode'])==('full','gnn')
        if 'impact' in a:
            assert a['impact'][:8]==b['impact'][:8]
        else:
            for key in ('seed','steps','climate','params'):
                assert a[key]==b[key]
    for speed in (None,36.,11.):
        groups=[[r for r in data if r.get('impact',[None,None])[1]==speed]
                for data in (full,net)]
        n,pos,brier,tp,total,mae,accepted,corrected=np.sum([r['metrics'] for r in groups[1]],0)
        if n:
            print(speed,'edges, positives, accepted',n,pos,accepted,'transfer MAE raw/corrected',
                  mae/n,corrected/n,'Brier vs constant',brier/n,(pos/n)*(1-pos/n))
        if speed:
            for group in groups:
                print(speed,'lost, energy residual',np.mean([r['impact'][8:11:2] for r in group],0))
            continue
        for group in groups:
            s=[r['stats'] for r in group]
            print('cpu sum, peak MiB',sum(r['cpu'] for r in group),max(r['rss'] for r in group)/2**20,
                  'mass residual grains',max(abs(t['initial']-sum(t.get(k,0) for k in ('held','chips','remaining'))) for t in s),
                  'abs energy %',100*sum(t['abs_J'] for t in s)/sum(t['input_J'] for t in s))
        for gen in (6,7,8):
            pairs=[(a,b) for a,b in zip(*groups) if min(len(a['rows']),len(b['rows']))>=gen]
            if not pairs:
                print(gen,'no matched events')
                continue
            paths=[(a['paths'][gen-1],b['paths'][gen-1]) for a,b in pairs]
            print(gen,len(pairs),'same',sum(a==b for a,b in paths),
                  'J',np.mean([jaccard(a,b) for a,b in paths]),
                  'W1',distances(*(spectrum(side) for side in zip(*paths))),
                  'rate MAE',100*np.mean([np.abs(np.subtract(a['rows'][gen-1][2:4],b['rows'][gen-1][2:4])) for a,b in pairs],0))
        # Fit virtual-observation estimator on even full seeds only.
        def deep(group,parity):
            return [r for a in group if a['seed']%2==parity for r in a['rows'][5:]]
        def xy(batch):
            return np.array([r[-1]+[r[1]] for r in batch]),np.array([r[2:4] for r in batch])
        train=deep(groups[0],0)
        if train:
            x,y=xy(train)
            mu,sd=x.mean(0),x.std(0).clip(.1)
            x=(x-mu)/sd
            w=np.linalg.solve(x.T@x+3*np.eye(x.shape[1]),x.T@(y-y.mean(0)))
            for group in groups:
                test=deep(group,1)
                if test:
                    u,v=xy(test)
                    pred=np.clip(y.mean(0)+(u-mu)/sd@w,0,1)
                    print('observation MAE pp',len(v),100*np.mean(abs(pred-v),0))


if __name__=='__main__':
    main()
