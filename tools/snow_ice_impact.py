"""Hauk Figs 4-3b to 4-6b. Dense FCC discretization in isolated workers."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import argparse
import numpy as np
from scipy.spatial import cKDTree
import snow_recontact as dem
import snow_cohesion as law
import snow_cracks as ice
import snow_calibration as fit

CASES = [(1200,1.3,0),(1130,5.1,1),(440,11.,2),(960,36.,3)]


@contextmanager
def override(module,**values):
    old = {k:getattr(module,k) for k in values}
    try:
        vars(module).update(values)
        yield
    finally:
        vars(module).update(old)


def sphere(job):
    (um,speed,obs),seed,size,steps,method,*common = job
    diameter = um*1e-6
    volume = np.pi*diameter**3/6
    a = np.indices((2*size+1,)*3).reshape(3,-1).T-size
    a = a[(a.sum(1)%2==0)&((a*a).sum(1)<=size**2)]
    radius = diameter/(2+np.sqrt(2)*np.linalg.norm(a,axis=1).max())
    x = a*(radius*np.sqrt(2))
    edges = cKDTree(x).query_pairs(2.00001*radius,output_type='ndarray')
    # Treat nodes as volume quadrature. Unit projected bond area per cut.
    neck = np.sqrt(volume/(len(edges)*radius*np.pi))
    body = dem.Ice(x,edges,np.full(len(edges),neck))
    mass = ice.RHO*volume/len(x)
    k = ice.E_ICE*volume/(len(edges)*(2*radius)**2*.26)
    params = (k*(.25*radius/neck)**2,1.5e6,ice.G_ICE)
    if method=='shared':
        # Reference radius changes with mesh. Preserve stiffness per physical area.
        ref,strength,gc=common[0]
        params=(ref*(radius/fit.R)**2,strength,gc)
        k=law.CONTACT_K
    normal = np.random.default_rng(seed).normal(size=3)
    normal /= np.linalg.norm(normal)
    window = common[1] if len(common)>1 else 1.
    labels = []
    with (override(dem,R=radius,D=2*radius,M=mass,I=.4*mass*radius**2,K=k,
                   C=np.sqrt(k*mass),DT=window*.12*np.sqrt(mass/k)),
          override(law,R=radius,M=mass,CONTACT_K=k),override(fit,R=radius),
          fit.calibration(params)):
        *_,s = dem.impact(body,normal,speed,0.,np.zeros_like(x),steps,False,method,labels)
    lost = 1-np.bincount(labels[0]).max()/len(x)
    category = int(lost>0)+int(lost>.2)+int(lost>.5)
    return um,speed,obs,seed,size,len(x),steps,method,lost,category,s['abs_J']/s['input_J'],s['micro_J']


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--workers',type=int,default=6)
    cli.add_argument('--seeds',type=int,default=4)
    cli.add_argument('--size',type=int,default=3)
    cli.add_argument('--steps',type=int,default=320)
    args=cli.parse_args()
    jobs=[(case,s,args.size,args.steps,m) for case in CASES for s in range(args.seeds)
          for m in ('crack','wave')]
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(sphere,jobs):
            print(*row,flush=True)
