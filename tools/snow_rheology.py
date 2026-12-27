"""Tension-only parallel branches in effective opening, SI."""
import numpy as np

VIS = .20
PL = .12
TAU = 8.  # s, sensitivity parameters at -10 C
YIELD = .75


def storage(q, state):
    z, p = state.T
    return .5*((1-VIS-PL)*q*q + VIS*np.maximum(q-z,0.)**2 + PL*np.maximum(q-p,0.)**2)


def ratio(q, state, start):
    z,p = state.T
    return 1-(VIS*np.minimum(z,q)+PL*np.maximum(q-YIELD*start,np.minimum(p,q)))/np.maximum(q,1e-30)


def evolve(q, state, dt, start, end, old, retain):
    z,p = state.T
    # Frozen end opening during relaxation. Slack Maxwell element carries no compression.
    dz = np.maximum(q-z,0.)*(-np.expm1(-dt/TAU))
    dp = np.maximum(q-YIELD*start-p,0.)
    visc = VIS*dz*(q-z-.5*dz)
    # Slider flows at constant undamaged traction; integrate damage along the ramp.
    y = YIELD*start
    a = np.clip(old,start,end)
    b = np.clip(q,a,end)
    lo = np.minimum(b,np.maximum(p+y,a))
    plastic = PL*y*(retain(old)*np.maximum(np.minimum(q,a)-p-y,0.) +
        start/(end-start)*(end*np.log1p((b-lo)/lo)-(b-lo)))
    state[:,0] += dz
    state[:,1] += dp
    return visc*retain(np.maximum(old,q)),plastic


def damage_work(old, peak, state, start, end):
    # Integral of -storage(s)*retention'(s) with internal offsets held fixed.
    a,b = np.clip(old,start,end),np.clip(peak,start,end)
    value = (1-VIS-PL)*(b-a)
    for weight,h in zip((VIS,PL),state.T):
        lo = np.minimum(b,np.maximum(h,a))
        top = b
        if weight == PL:
            y = YIELD*start
            top = np.minimum(b,np.maximum(lo,h+y))
            value += weight*y*y*(b-top)/(top*b)
        value += weight*np.maximum(0.,(top-lo)*(1+h*h/(lo*top))-2*h*np.log1p((top-lo)/lo))
    return .5*start*end/(end-start)*value
