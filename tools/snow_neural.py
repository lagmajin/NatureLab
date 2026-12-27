"""Neural extrapolation of six-DOF grip displacements, followed by the original solver."""
from pathlib import Path
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import minimize
from snow_shared_grips import pull,calibration,fit_network,law

MODEL=Path(__file__).with_name('snow_grip_net.npz')
TRAIN_SEEDS=range(100,108)


class Predictor:
    def __init__(self,mode,model=None):
        self.mode=mode
        self.model=model
        self.history=[]
        self.cuts=[]
        self.rejected=self.tried=0
        self.examples=[]
        self.trace=[]
        self.pending=None
        self.inference=self.maxload=0.

    def propose(self,base,eps,rate,c,load,C):
        self.pending=None
        if self.mode=='full' or len(self.history)<2:
            return None
        begin=time.process_time()
        u0,s0,l0=self.history[-2]
        u1,s1,l1=self.history[-1]
        step=eps-s1
        linear=step*(u1-u0)/(s1-s0)
        self.tried+=1
        if self.mode=="linear":
            self.inference+=time.process_time()-begin
            return base+linear
        secant=step*u1/s1
        curvature=np.zeros_like(linear)
        if len(self.history)>2:
            um,sm,_=self.history[-3]
            curvature=linear-step*(u0-um)/(s0-sm)
        ref=max(np.linalg.norm(linear),1e-20)
        peak=c.peak[c.radius>0]
        features=np.array([np.log10(eps),np.log10(rate),step/s1,
                           np.clip((l1-l0)/max(abs(l0),1e-10),-1,1),
                           np.clip(l1/max(self.maxload,1e-10),-1,1),
                           np.log1p(np.linalg.norm(curvature)/ref),
                           np.log1p(np.linalg.norm(secant-linear)/ref),
                           np.mean(peak>law.START) if peak.size else 0.,
                           np.log1p(peak.max(initial=0.)/1e-6),
                           float(bool(self.cuts))])
        basis=np.column_stack((linear,curvature,secant-linear))
        if self.mode=='teacher':
            self.pending=(features,base.copy(),basis,C)
            return None
        mu,sd,w,b,v,d=self.model
        coeff=np.tanh((features-mu)/sd@w+b)@v+d
        guess=basis@np.clip(coeff,[-.1,-.5,-.5],[1.5,1.2,1.])
        self.inference+=time.process_time()-begin
        return base+guess

    def commit(self,u,eps,load,force,units):
        if self.pending is not None:
            f,base,basis,C=self.pending
            vectors=C@np.column_stack((basis,u-base))
            gram=vectors.T@vectors
            self.examples.append((f,gram/max(gram[-1,-1],gram[0,0],1e-30)))
        self.maxload=max(self.maxload,abs(load))
        self.trace.append((eps,load*units,np.linalg.norm(force)*units))
        self.history=(self.history+[(u.copy(),eps,load)])[-3:]


def sample(job):
    seed,rho,rate,count,params=job
    pred=Predictor('teacher')
    with calibration(params):
        pull(seed,rho,rate,count,params,pred)
    return pred.examples


def dataset():
    p=fit_network()
    jobs=[(s,rho,10.**(-6+(s+j)%4),64 if s%2==0 else 96,p)
          for s in TRAIN_SEEDS for j,rho in enumerate((300,330))]
    with ProcessPoolExecutor(8) as pool:
        samples=[row for batch in pool.map(sample,jobs) for row in batch]
    x,g=map(np.array,zip(*samples))
    Path('preview').mkdir(exist_ok=True)
    np.savez('preview/grip-teacher.npz',x=x,g=g)
    print(len(x),'training increments')



def fit():
    with np.load('preview/grip-teacher.npz') as data:
        x,g=data['x'],data['g']
    mu,sd=x.mean(0),np.maximum(x.std(0),.02)
    x=(x-mu)/sd
    rng=np.random.default_rng(271)
    def unpack(a):
        w,b,v,d=np.split(a,[120,132,168])
        return w.reshape(10,12),b,v.reshape(12,3),d
    def objective(a):
        w,b,v,d=unpack(a)
        h=np.tanh(x@w+b)
        z=np.column_stack((h@v+d,-np.ones(len(x))))
        gz=np.einsum('nij,nj->ni',g,z)/len(x)
        dy=2*gz[:,:3]
        dh=(dy@v.T)*(1-h*h)
        penalty=1e-4
        return ((z*gz).sum()+penalty*((w*w).sum()+(v*v).sum()),
                np.r_[(x.T@dh+2*penalty*w).ravel(),dh.sum(0),
                      (h.T@dy+2*penalty*v).ravel(),dy.sum(0)])
    a=np.r_[rng.normal(0,.2,120),np.zeros(12+36),1.,0.,0.]
    result=minimize(objective,a,jac=True,method='L-BFGS-B',options=dict(maxiter=500,ftol=1e-10))
    print(objective(a)[0],result.fun,result.message)
    if not result.fun<objective(a)[0]:
        raise RuntimeError('No improvement')
    w,b,v,d=unpack(result.x)
    np.savez(MODEL,mu=mu,sd=sd,w=w,b=b,v=v,d=d)


def simulate(job):
    seed,rho,rate,count,params,mode=job
    model=None
    if mode=='neural':
        with np.load(MODEL) as net:
            model=[net[k] for k in ('mu','sd','w','b','v','d')]
    pred=Predictor(mode,model)
    with calibration(params):
        row=pull(seed,rho,rate,count,params,pred)
    row.update(mode=mode,events=pred.cuts,trace=pred.trace,inference=pred.inference,
               tried=pred.tried,rejected=pred.rejected)
    return row


MODES=('full','linear','neural')
RESULT=Path('preview/grip-benchmark.jsonl')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['train','fit','bench','run'])
    parser.add_argument('--mode',choices=MODES,default='full')
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--rho',type=float,default=300.)
    parser.add_argument('--rate',type=float,default=.001)
    parser.add_argument('--steps',type=int,default=64)
    args=parser.parse_args()
    if args.action in ('fit','train'):
        if args.action=='train':
            dataset()
        fit()
    elif args.action=='run':
        print(json.dumps(simulate((args.seed,args.rho,args.rate,args.steps,fit_network(),args.mode))))
    else:
        params=fit_network()
        jobs=[(s,r,v,64,params,m) for s in range(4) for r in (300,330)
              for v in (1e-4,1e-3) for m in MODES]
        RESULT.parent.mkdir(exist_ok=True)
        with ProcessPoolExecutor(8) as pool,RESULT.open('w') as output:
            for row in pool.map(simulate,jobs):
                print(json.dumps(row),file=output,flush=True)
