"""One-hop random-feature GNN on the line graph of each crack-tip star."""
import argparse
import time
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import psutil
from snow_tip import predictor
from snow_climate import run, REFERENCE, fit_network
from snow_ice_impact import sphere, CASES

MODEL=Path(__file__).with_suffix('.npz')
rng=np.random.default_rng(51)
W=rng.normal(size=(8,16))
V=rng.normal(size=(40,48))*.45


class Graph:
    def __init__(self,weights=None,tol=.002):
        self.weights=weights
        self.tol=tol
        self.pending=[]
        self.xx=np.zeros((57,57))
        self.xy=np.zeros((57,2))
        self.metrics=np.zeros(8)

    def event(self,broken):
        cuts={tuple(sorted(pair)) for pair in broken}
        for pairs,x,t,p in self.pending:
            y=np.array([tuple(sorted(pair)) in cuts for pair in pairs],float)
            if self.weights is None:
                self.xx+=x.T@x
                self.xy+=x.T@np.column_stack((t,y))
            else:
                self.metrics[:5]+=[len(y),y.sum(),((p-y)**2).sum(),p@y,p.sum()]
        self.pending.clear()

    def correct(self,c,ids,n,k,load,t,law):
        # Edge -> shared grain -> edge. Angular messages are rotation invariant.
        a=np.column_stack((np.ones(len(k)),n@load,k/max(k.sum(),1e-30),
                           c.peak[ids]/law.END,c.radius[ids]/law.R,c.flaws[ids,1:4]))
        h=np.tanh(a@W)
        context=np.broadcast_to(h.mean(0),h.shape)
        angular=n@(n.T@h)/len(k)
        x=np.column_stack((a,np.tanh(np.column_stack((a,context,angular))@V),
                           np.minimum(n@load,0.)))
        if self.weights is None:
            self.pending.append((c.pairs[ids],x,t,None))
            return t
        guess,prob=np.clip(x@self.weights,0.,1.).T
        self.pending.append((c.pairs[ids],None,None,prob))
        # Preserve the physical upper bound. Large residuals and likely
        # secondary failures use the full solution without approximation.
        err=np.abs(guess-t)
        accept=(err<=self.tol)&(prob<.1)&(t>0)&(guess>0)
        result=np.where(accept,guess,t)
        self.metrics[5:]+=[err.sum(),accept.sum(),np.abs(result-t).sum()]
        return result


def job(args):
    seed,case,mode,params,steps=args
    graph=Graph(np.load(MODEL)['coef'] if mode=='gnn' else None)
    token=predictor.set(None if mode=='full' else graph)
    try:
        if case is None:
            row=run((seed,steps,REFERENCE,24,params,'shared'))
        else:
            start=time.process_time()
            row=dict(impact=sphere((case,seed,3,steps,'shared',params)))
            row['cpu']=time.process_time()-start
        graph.event([])
        if mode=='teacher':
            return graph.xx,graph.xy
        mem=psutil.Process().memory_info()
        row.update(mode=mode,metrics=graph.metrics.tolist(),
                   rss=getattr(mem,'peak_wset',mem.rss))
        return row
    finally:
        predictor.reset(token)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=['train','full','gnn','bench','fast'])
    cli.add_argument('--steps',type=int,default=160)
    cli.add_argument('--seeds',type=int,default=4)
    args=cli.parse_args()
    params=fit_network()
    train=args.mode=='train'
    modes=['teacher'] if train else ['full','gnn'] if args.mode in ('bench','fast') else [args.mode]
    jobs=[(seed,case,m,params,args.steps) for case in ((CASES[-1],CASES[-2]) if args.mode=='fast' else (None,CASES[-1],CASES[-2]))
          for seed in (range(100,104) if train else range(args.seeds)) for m in modes]
    Path('preview').mkdir(exist_ok=True)
    with ProcessPoolExecutor(8,max_tasks_per_child=1) as pool:
        if train:
            xx,xy=map(sum,zip(*pool.map(job,jobs)))
            print(xx[0,0],xy[0,1])
            np.savez(MODEL,coef=np.linalg.solve(xx+.01*np.eye(len(xx)),xy))
        else:
            with open('preview/tip-'+args.mode+'.jsonl','w') as out:
                for row in pool.map(job,jobs):
                    print(json.dumps(row),file=out,flush=True)
