"""Fixed-grip quasi-static driver using the dynamic disk and crack state."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import json
import time
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.sparse import diags
import snow_cohesion as law
import snow_rheology as rheo
from snow_calibration import calibration, fit_network, R
from snow_grips import specimen, connected
from snow_tip import transfer


def potential(q,c):
    # Incremental work primitive along a monotone opening, before time relaxation.
    # Its derivative is the same retained, slider-limited traction used by DEM.
    peak=np.maximum(c.peak,q)
    memory=c.memory.copy()
    damage=rheo.damage_work(c.peak,peak,memory,law.START,law.END)
    _,slide=rheo.evolve(q,memory,0.,law.START,law.END,c.peak,law.retained)
    return law.retained(peak)*rheo.storage(q,memory)+slide+damage


def geometry(B,u,n,r):
    d=(B@u).reshape(-1,6)
    gap=np.einsum('ij,ij->i',d[:,:3],n)
    shear=(d[:,:3]-gap[:,None]*n)/np.sqrt(.45)
    bend=d[:,3:]*(2/r[:,None])
    q,axial,moment=law.disk(gap,shear,bend,r)
    gradient=np.column_stack((axial[:,None]*n+np.sqrt(.45)*shear,moment*(2/r[:,None])))
    return q,gap,gradient


def coupon(job):
    seed,rho,rate,count,params=job
    with calibration(params):
        return pull(seed,rho,rate,count,params)


def pull(seed,rho,rate,count,params,predictor=None):
    begin=time.process_time()
    x,pairs,B,k,r,volume=specimen(seed,rho,params)
    i,j=pairs.T
    axis=(x[j]-x[i])/(2*R)
    c=SimpleNamespace(radius=r.copy(),pairs=pairs,stats=Counter(),memory=np.zeros((len(i),2)),
        peak=np.zeros(len(i)),flaws=np.zeros((len(i),4)),rate=True,cracking=True,shared=True)
    L=x[:,2].max()
    free=np.repeat((x[:,2]>0)&(x[:,2]<L),6)
    top=np.flatnonzero(x[:,2]==L)*6+2
    u=np.zeros(len(free))
    # Precondition the free DOFs with the undegraded stiffness.
    J=B[:,free]
    H=(J.T@diags(np.repeat(k,6))@J).toarray()
    H.flat[::len(H)+1]+=k.max()*1e-8
    C=cholesky(H,check_finite=False)
    def transform(y,t=False):
        return solve_triangular(C,y,trans='T' if t else 'N',check_finite=False)
    scale=1e-5
    history=[]
    previous=load=work=0.
    residuals=[]
    biggest=(0.,0.,0.,0.)
    internal=0.
    previous_q=np.zeros_like(k)
    previous_comp=np.zeros_like(k)
    iterations=0
    retries=0
    def update_factor(q,gap):
        # Secant preconditioner only: stored work and force stay unchanged.
        nonlocal C
        w=weight*law.retained(np.maximum(c.peak,q))
        diagonal=np.repeat(w[:,None],6,axis=1)
        diagonal[:,:3]+=law.CONTACT_K*(gap<=0)[:,None]
        H=(J.T@diags(diagonal.ravel())@J).toarray()
        H.flat[::len(H)+1]+=1e-9*k.max()
        C=cholesky(H,check_finite=False)
    # Geometric loading samples concentrate effort around first damage.
    for eps in np.geomspace(2e-5,.09,count):
        dt=(eps-previous)/rate
        u[top]=eps*L
        base=u[free].copy()
        live=c.radius>0
        weight=k*live*np.prod(1-c.flaws[:,1:3],axis=1)
        def evaluate(y,final=False):
            u[free]=base+transform(y)*scale
            q,gap,grad=geometry(B,u,axis,r)
            factor=weight*law.retained(np.maximum(q,c.peak))*rheo.ratio(q,c.memory,law.START)
            comp=np.minimum(gap,0.)
            f=factor[:,None]*grad
            f[:,:3]+=law.CONTACT_K*comp[:,None]*axis
            force=B.T@f.ravel()
            if final:
                return q,comp,force
            energy=weight@potential(q,c)+.5*law.CONTACT_K*(comp@comp)
            return energy/scale**2,transform(force[free],True)/scale
        if predictor is not None:
            proposal=predictor.propose(base,eps,rate,c,load,C)
            if proposal is not None:
                zero=np.zeros(len(base))
                base_energy,base_grad=evaluate(zero)
                original=base
                base=proposal
                guess_energy,guess_grad=evaluate(zero)
                if (not np.isfinite(guess_energy) or guess_energy>base_energy or
                        np.linalg.norm(guess_grad)>np.linalg.norm(base_grad)):
                    predictor.rejected+=1
                    base=original
        for attempt in range(4):
            if attempt:
                retries+=1
                base=u[free].copy()
                update_factor(q,geometry(B,u,axis,r)[1])
            sol=minimize(evaluate,np.zeros(len(base)),jac=True,method='L-BFGS-B',
                         options={'maxiter':120,'ftol':1e-14,'gtol':1e-8,'maxls':40})
            iterations+=sol.nit
            q,comp,force=evaluate(sol.x,True)
            if np.linalg.norm(force[free])*L/volume/1000 < 1.e-4:
                break
        residuals.append(np.linalg.norm(force[free]))
        reaction=force[top].sum()
        dw=.5*(reaction+load)*(eps-previous)*L
        dw_int=weight@(potential(q,c)-potential(previous_q,c))+.5*law.CONTACT_K*(comp@comp-previous_comp@previous_comp)
        previous_q,previous_comp=q,comp
        internal+=dw_int
        if abs(dw-dw_int)>abs(biggest[0]):
            biggest=(dw-dw_int,eps,load*L/volume/1000,reaction*L/volume/1000)
        work+=dw
        if predictor is not None:
            predictor.commit(u[free],eps,reaction,force[free],L/volume/1000)
        previous,load=eps,reaction
        history.append([eps,reaction*L/volume/1000,residuals[-1]*L/volume/1000])
        law.advance_material(c,q,dt,len(x))
        cut=live&(c.peak>=law.END)
        if cut.any():
            if predictor is not None:
                predictor.cuts.append((len(history),np.flatnonzero(cut).tolist()))
            transfer(c,x+u.reshape(-1,6)[:,:3],cut,law)
            c.radius[cut]=0.
            c.flaws[cut]=0.
            if not connected(x,pairs,c.radius):
                break
    peak=max(history,key=lambda row:row[1])
    stored=(law.stiffness(c.radius)*law.retained(c.peak)*np.prod(1-c.flaws[:,1:3],axis=1))@rheo.storage(q,c.memory)+.5*law.CONTACT_K*(comp@comp)
    loss=sum(c.stats[key] for key in ('fracture_J','visc_J','plastic_J'))
    return dict(seed=seed,rho=rho,rate=rate,count=count,peak=peak,steps=len(history),
                last=history[-1],iterations=iterations,work=work,stored=stored,loss=loss,
                internal_residual=internal-stored-loss,biggest=biggest,
                residual=work-stored-loss,force_error=max(residuals)*L/volume/1000,
                retries=retries,cuts=int((c.radius==0).sum()),stats=dict(c.stats),cpu=time.process_time()-begin)


if __name__=='__main__':
    params=fit_network()
    jobs=[(s,rho,v,n,params) for n in (64,128) for s in range(4)
          for rho in (300,330) for v in (1e-6,1e-5,1e-4,1e-3)]
    with ProcessPoolExecutor(8) as pool,open('preview/shared-tensile.jsonl','w') as out:
        for row in pool.map(coupon,jobs):
            print(json.dumps(row),file=out,flush=True)
