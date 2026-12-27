"""Incremental tip compliance with fixed exterior. Rotations scaled by R."""
import numpy as np
from contextvars import ContextVar

predictor = ContextVar("tip_predictor", default=None)


def cross_matrix(n):
    a,b,c=n.T
    o=np.zeros_like(a)
    return np.stack([o,-c,b,c,o,-a,-b,a,o],1).reshape(-1,3,3)


def operators(n,ratio):
    # relative surface translation u_j-u_i+n cross (R theta_i+R theta_j)
    eye=np.broadcast_to(np.eye(3),(len(n),3,3))
    nn=n[:,:,None]*n[:,None,:]
    w=nn+np.sqrt(.45)*(eye-nn)
    t=w@cross_matrix(n)
    bending=ratio[:,None,None]*(eye-nn)*.5
    z=np.zeros_like(t)
    return np.concatenate((np.concatenate((-w,t,w,t),2),
                           np.concatenate((z,-bending,z,bending),2)),1)


def transfer(c,x,broken,law):
    # Virtual unit opening load on a cut. Only the two endpoints are free.
    # Solve the two uncoupled 6x6 blocks after removing all simultaneous cuts.
    model=predictor.get()
    if model is not None:
        model.event(c.pairs[broken])
    i,j=c.pairs.T
    live=(c.radius>0)&~broken
    for a,b in c.pairs[broken]:
        axis=x[b]-x[a]
        axis=axis/max(np.linalg.norm(axis),1e-30)
        for node,load in ((a,-axis),(b,axis)):
            ids=np.flatnonzero(live&((i==node)|(j==node)))
            if not ids.size:
                continue
            other=np.where(i[ids]==node,j[ids],i[ids])
            n=x[other]-x[node]
            n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
            B=operators(n,c.radius[ids]/law.R)[:,:,:6]
            k=law.stiffness(c.radius[ids])*law.retained(c.peak[ids])
            k*=np.prod(1-c.flaws[ids,1:3],axis=1)
            H=np.einsum('eij,eik,e->jk',B,B,k)
            u=np.linalg.solve(H+np.eye(6)*max(np.trace(H)*1e-10,1e-15),np.r_[load,np.zeros(3)])
            # Tensile part of the perturbation in the neighboring necks.
            tensile=np.clip(-k*(n@u[:3]),0.,1.)
            if model is not None:
                tensile=model.correct(c,ids,n,k,load,tensile,law)
            c.flaws[ids,3]=np.maximum(c.flaws[ids,3],tensile)
            c.stats['tip_solves']+=1
