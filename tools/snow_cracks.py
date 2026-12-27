"""Scalar flaw population and growth under competing plastic accommodation."""
import numpy as np
from snow_rheology import PL, YIELD

CROSSOVER = 2.0e-4  # /s, local effective rate, sensitivity setting
INCUBATION = 50e-6  # s, not resolved by quasi-static tests
ONSET = .12
GROWTH = 5.


def nucleate(old, peak, dt, start, length):
    # Only virgin loading creates sites. Slip can shield the tip at low rate.
    drive = np.maximum(peak-np.maximum(old,ONSET*start),0.)/start
    loading = (peak-old)/(length*dt)
    # Parallel tip accommodation is a subgrid flow partition, not extra work.
    capacity = CROSSOVER*(PL/.12)*(.75/YIELD)
    slip = capacity**3/np.maximum(loading**3+capacity**3,1e-60)
    return drive*(1-slip)


def grow(state,old,peak,dt,start,length):
    # Columns: cumulative unshielded nuclei, lost area fraction.
    # Overlap of growing flaws follows a Poisson coverage approximation.
    state[:,0] += nucleate(old,peak,dt,start,length)
    target = -np.expm1(-GROWTH*state[:,0]**2)
    increment = (target-state[:,1])*(-np.expm1(-dt/INCUBATION))
    state[:,1] += increment
    return increment

# Isotropic dense ice, plane-strain toughness. These are not bulk snow constants.
E_ICE, NU, RHO, K_IC = 8.72e9, .31, 917., 120e3
G_ICE = K_IC**2*(1-NU**2)/E_ICE
CS = np.sqrt(E_ICE/(2*(1+NU)*RHO))
RAYLEIGH = CS*(.862+1.14*NU)/(1+NU)


def speed(release):
    """Approximate dynamic G(v)=G(0)*(1-v/c_R)."""
    return RAYLEIGH*np.maximum(0.,1-G_ICE/np.maximum(release,G_ICE))


def propagate(state,old,peak,dt,start,length,release,radius):
    # Incubation is a kinetic ceiling, not enough by itself to advance.
    state[:,0] += nucleate(old,peak,dt,start,length)
    target = -np.expm1(-GROWTH*state[:,0]**2)
    available = np.maximum(target-state[:,1],0.)
    # Area fraction represented by a straight front over the neck diameter.
    travel = speed(release)*dt/np.maximum(2*radius,1e-30)
    inc = np.minimum(available*(-np.expm1(-dt/INCUBATION)),travel)
    state[:,1] += inc
    return inc
