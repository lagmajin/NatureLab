"""One-ring compliance coupling of cohesive contacts. SI, fixed opening split."""
import numpy as np
import snow_cracks as ice

COUPLING = .20  # fractional stiffness sensitivity per adjacent damaged area fraction


def neighbors(pairs,n,values):
    """Line graph adjacency product without building the line graph."""
    i,j=pairs.T
    sums=np.bincount(i,values,minlength=n)+np.bincount(j,values,minlength=n)
    return np.maximum(0.,sums[i]+sums[j]-2*values)


def resistance(old,peak,dt,length,gc):
    # Same local rate proxy for slow and impact loading. No grip-rate input.
    rate = np.maximum(peak-old,0.)/(length*dt)
    return ice.G_ICE+(gc-ice.G_ICE)/(1+(rate/ice.CROSSOVER)**3)


def advance(state,pairs,n,old,peak,dt,start,length,radius,elastic,stats,gc=None):
    """elastic = energy of unit remaining area fraction, including previous shielding.
    Increment of nonlocal compliance acts once on each donor after local damage.
    """
    density,damage,relaxed=state[:,:3].T
    density += ice.nucleate(old,peak,dt,start,length)
    target=-np.expm1(-ice.GROWTH*density**2)
    possible=np.maximum(target-damage,0.)*(-np.expm1(-dt/ice.INCUBATION))
    area=np.pi*radius**2
    side=lambda x:neighbors(pairs,n,x)
    # Near an existing damaged contact part of the load is diverted to its tip.
    # Retained deficit remembers the process zone after an edge has disappeared.
    beta=COUPLING*(1+relaxed)
    if state.shape[1]==4:
        beta*=state[:,3]
    # For simultaneous growth bound each donor's remaining energy from below.
    # For z>=0, (1-exp(-z))/z >= 1/(1+z).
    upper=side(beta*possible)
    budget=elastic*np.maximum(1-damage-possible,0.)/(1+upper)
    remote=beta*side(budget)
    release=np.divide(elastic+remote,area,out=np.zeros_like(area),where=area>0)
    threshold=ice.G_ICE if gc is None else resistance(old,peak,dt,length,gc)
    velocity=ice.RAYLEIGH*np.maximum(0.,1-threshold/np.maximum(release,threshold))
    travel=velocity*dt/np.maximum(2*radius,1e-30)
    delta=np.where(elastic>0,np.minimum(possible,travel),0.)
    damage += delta
    loss=-np.expm1(-side(beta*delta))
    relaxed += (1-relaxed)*loss*(radius>0)
    shared=float((elastic*(1-damage))@loss)
    direct=float(elastic@delta)
    stats['neighbor_J']+=shared
    stats['network_only_area']+=float(area@(delta*(elastic<threshold*area)))
    stats['advanced_area']+=float(area@delta)
    stats['surface_J']+=float(ice.G_ICE*(area@delta))
    if gc is not None:
        stats['shield_J']+=float(((threshold-ice.G_ICE)*area)@delta)
    return direct+shared
