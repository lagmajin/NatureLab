"""Small-strain 6-DOF FCC tensile coupon, fixed ends, event-driven Griffith cuts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from snow_tip import operators
from snow_calibration import fit_network, R, M
from snow_cracks import CROSSOVER,G_ICE
from snow_rheology import TAU,VIS


def specimen(seed,rho,params):
    rng=np.random.default_rng(seed)
    # Nominal volume based on the occupied and unoccupied FCC cells.
    lattice=np.indices((7,7,13)).reshape(3,-1).T
    sites=lattice[lattice.sum(1)%2==0]
    volume=len(sites)*(2*R)**3/np.sqrt(2)
    idx=rng.choice(len(sites),round(volume*rho/M),replace=False)
    x=sites[idx]*np.sqrt(2)*R
    edges=cKDTree(x).query_pairs(2.00001*R,output_type='ndarray')
    i,j=edges.T
    n=(x[j]-x[i])/(2*R)
    r=R*.105*(1+60*np.exp(-.7))**.18*rng.uniform(.65,1.35,len(i))
    k=params[0]*(r/(.25*R))**2
    # Isolated components are unstrained. Keep voids and dangling ends.
    dof=(edges[:,:,None]*6+np.arange(6)).reshape(-1,12)
    B=coo_matrix((operators(n,r/R).ravel(),
        (np.repeat(np.arange(6*len(i)),12),np.repeat(dof,6,axis=0).ravel())),
        shape=(6*len(i),6*len(x))).tocsr()
    B.eliminate_zeros()
    return x,edges,B,k,r,volume


def equilibrium(B,k,free,u):
    # Solve only columns in the active patch, holding the exterior fixed.
    if not free.any():
        return u.copy()
    local=B[:,free]
    rows=np.flatnonzero(np.diff(local.indptr))
    local=local[rows]
    w=np.repeat(k,6)[rows]
    mat=local.T@local.multiply(w[:,None])
    rhs=-(local.T@(w*(B@u)[rows]))
    v=u.copy()
    # Pin otherwise free fragment modes relative to their previous pose.
    v[free]+=spsolve(mat+diags(np.full(mat.shape[0],1e-10*k.max())),rhs)
    return v


def connected(x,edges,k):
    i,j=edges[k>0].T
    labels=connected_components(coo_matrix((np.ones(len(i)),(i,j)),shape=(len(x),len(x))),
                                directed=False,return_labels=True)[1]
    return bool(np.intersect1d(labels[x[:,2]==0],labels[x[:,2]==x[:,2].max()]).size)


def extension(B,u):
    q=(B@u).reshape(-1,6)
    return np.linalg.norm(q,axis=1)


def test_curve(job):
    seed,rho,rate,patch,shield,params=job
    start=time.process_time()
    x,edges,B,k,r,volume=specimen(seed,rho,params)
    L=x[:,2].max()
    free=np.repeat((x[:,2]>0)&(x[:,2]<L),6)
    u=np.zeros(len(free))
    u[2::6]=x[:,2]
    u=equilibrium(B,k,free,u)
    # Unit imposed strain. Elastic relaxation multiplier at reference strain.
    t=.001/rate
    modulus=1-VIS+VIS*TAU/t*(-np.expm1(-t/TAU))
    k*=modulus
    eps=peak=peak_strain=diss=work=residual=0.
    path=[]
    cascade=longest=0
    start_energy=.5*k@(extension(B,u)**2)
    first=0
    solves=0
    while connected(x,edges,k):
        q=extension(B,u)
        U=.5*k*q*q
        # Equivalent local opening rate for a proportional reload.
        speed=rate*q/(2*R)
        slip=1/(1+(speed/CROSSOVER)**3)
        # Sensitivity hypothesis: plastic shielding contributes only in slow loading.
        gamma=G_ICE+(params[2]-G_ICE)*slip if shield else np.full(len(q),params[2])
        fee=np.pi*r*r*gamma
        # Damage initiation uses strain energy, permit shear and bending but
        # exclude pure compression from the ranking.
        i,j=edges.T
        axis=(x[j]-x[i])/(2*R)
        du=u.reshape(-1,6)[j,:3]-u.reshape(-1,6)[i,:3]
        comp=np.minimum(0.,np.einsum('ij,ij->i',du,axis))
        score=np.maximum(0.,U-.5*k*comp**2)/fee
        edge=int(score.argmax())
        if score[edge]<1e-14:
            break
        # Re-equilibrate the candidate cut on a ball of neighboring nodes.
        active=free.copy()
        if patch:
            distance=np.linalg.norm(x[:,None,:]-x[edges[edge]],axis=2).min(1)
            active &= np.repeat(distance<=patch*2*R*1.0001,6)
        k[edge]=0
        trial=equilibrium(B,k,active,u)
        solves+=active.sum()//6
        after=.5*k@(extension(B,trial)**2)
        released=U.sum()-after
        if released<=0:
            raise ValueError('nonpositive relaxation')
        threshold=np.sqrt(fee[edge]/released)
        if threshold>eps:
            work+=U.sum()*(threshold**2-eps**2)
            eps=threshold
            cascade=0
        if not path:
            first=eps
        stress=2*U.sum()*eps/volume
        if stress>peak:
            peak,peak_strain=stress,eps
        cascade+=1
        longest=max(longest,cascade)
        diss+=released*eps**2
        path.append([edge,float(eps),float(released/U[edge]),float(r[edge]/R),
                     float(np.linalg.norm(u.reshape(-1,6)[:,3:])*eps/R)])
        u=trial
        residual=work-after*eps**2-diss
    return dict(seed=seed,rho=rho,actual=len(x)*M/volume,rate=rate,patch=patch,shield=shield,
                peak=peak/1000,strain=peak_strain,events=len(path),cascade=longest,path=path,
                closed=not connected(x,edges,k),residual=residual,work=work,diss=diss,
                free_nodes=int(free.sum()//6),node_updates=int(solves),first=first,
                stored=float(.5*k@(extension(B,u)**2)*eps**2),
                initial_modulus=2*start_energy/volume,cpu=time.process_time()-start)


if __name__=='__main__':
    params=fit_network()
    jobs=[(s,rho,rate,p,shield,params) for s in range(4) for rho in (300,330)
          for rate in (1e-6,1e-5,1e-4,1e-3) for p,shield in ((1,True),(2,True),(3,True),(0,True),(0,False),(3,False))]
    with ProcessPoolExecutor(6) as pool,Path('preview/grips.jsonl').open('w') as out:
        for r in pool.map(test_curve,jobs):
            print(json.dumps(r),file=out,flush=True)
