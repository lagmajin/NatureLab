"""Bilinear cohesive disk, SI. State is the largest effective opening."""
import numpy as np
import snow_rheology as rheo
import snow_cracks
import snow_network
from snow_bonds import K, M, R

CONTACT_K = K  # unchanged compression and rigid-wall contact
STRENGTH = 3.8e5
GC = 12.0  # J/m², sensitivity parameter, not calibrated ice data
START = STRENGTH*np.pi*(.25*R)**2/K
END = 2*GC/STRENGTH
assert END > START


def sq(v):
    return np.einsum('ij,ij->i', v, v)


def stiffness(r):
    return K*(r/(.25*R))**2


def retained(peak):
    h = np.clip(peak, START, END)
    return START*(END-h)/((END-START)*h)


def dissipated(peak):
    return .5*START*END*np.clip((peak-START)/(END-START), 0., 1.)


def blend(q):
    u = np.clip((q/START-.55)/.30, 0., 1.)
    return u*u*(3-2*u)


def disk(gap, shear, angle, r):
    # Compressed four-point quadrature. Same energy at both time resolutions.
    length = np.sqrt(sq(angle))
    arm = r*np.sqrt(.5)
    b = arm*length
    plus = np.maximum(gap+b,0.)
    minus = np.maximum(gap-b,0.)
    center = np.maximum(gap,0.)
    q = np.sqrt(.25*(plus**2+minus**2+2*center**2)+.45*sq(shear))
    axial = .25*(plus+minus+2*center)
    moment = (.25*arm*(plus-minus)/np.maximum(length,1e-30))[:,None]*angle
    return q, axial, moment


def response(gap, shear, angle, r, peak, dg, ds, da):
    # Forces normalized by undamaged stiffness. Do not blend damage states.
    q, axial, moment = disk(gap, shear, angle, r)
    retention = retained(np.maximum(peak,q))
    f = np.column_stack((axial, .45*shear, moment))*retention[:,None]
    w = blend(q)
    mask = w > 0
    if mask.any():
        a, s, t = gap[mask], shear[mask], angle[mask]
        z = peak[mask]
        fine = np.zeros_like(f[mask])
        for sign in (-.25,.25):
            sh = s+sign*ds[mask]
            h, force, torque = disk(a+sign*dg[mask], sh, t+sign*da[mask], r[mask])
            z = np.maximum(z,h)
            fine += (.5*retained(z))[:,None]*np.column_stack((force,.45*sh,torque))
        f[mask] += w[mask,None]*(fine-f[mask])
    return f, int(mask.sum())


def bond_force(c, normal, gap, shear, spin, vt, vn, dt, active, live, k):
    i,j = c.pairs[live].T
    change = (spin[j]-spin[i])*(dt*active[live,None])
    axis = normal[live]
    change -= axis*np.einsum('ij,ij->i',change,axis)[:,None]
    angle = c.angle[live]+change
    angle -= axis*np.einsum('ij,ij->i',angle,axis)[:,None]
    c.angle[live] = angle
    f,n = response(gap[live],shear[live],angle-.5*change,c.radius[live],
                   c.peak[live],dt*vn[live],dt*vt[live],change)
    if c.rate:
        q = disk(gap[live],shear[live],angle-.5*change,c.radius[live])[0]
        f *= rheo.ratio(q,c.memory[live],START)[:,None]
        if c.cracking:
            f *= 1-c.flaws[live,1:2]
            if c.flaws.shape[1]>=3:
                f *= 1-c.flaws[live,2:3]
    c.stats['fine'] += n
    c.stats['eligible'] += len(i)
    f *= k[live,None]
    return f[:,:1]*axis+f[:,1:4], (i,j,f[:,4:])


def opening(c,x):
    i,j = c.pairs.T
    gap = np.sqrt(sq(x[j]-x[i]))-2*R
    return gap, disk(gap,c.shear,c.angle,c.radius)[0]


def finish(c,x,dt=0.):
    _, q = opening(c,x)
    advance_material(c,q,dt,len(x))


def advance_material(c,q,dt,n):
    """Commit one accepted opening history. Both loading protocols use this."""
    peak = np.where(c.radius>0,np.maximum(q,c.peak),0.)
    if c.rate:
        k = stiffness(c.radius)
        if c.cracking:
            k = k*(1-c.flaws[:,1])
            if c.flaws.shape[1]>=3:
                k *= 1-c.flaws[:,2]
        c.stats['fracture_J'] += float(k@rheo.damage_work(c.peak,peak,c.memory,START,END))
        v,p = rheo.evolve(np.where(c.radius>0,q,0.),c.memory,dt,START,END,c.peak,retained)
        c.stats['visc_J'] += float(k@v)
        c.stats['plastic_J'] += float(k@p)
        if c.cracking:
            stored = retained(peak)*rheo.storage(q,c.memory)
            if c.flaws.shape[1]>=3:
                energy0=stiffness(c.radius)*stored*(1-c.flaws[:,2])
                work=snow_network.advance(c.flaws,c.pairs,n,c.peak,peak,dt,START,2*R,
                                          c.radius,energy0,c.stats,GC if getattr(c,'shared',False) else None)
            elif getattr(c,'wave',False):
                # -dU/dA at fixed opening, before advancing the area front.
                release = K/(np.pi*(.25*R)**2)*stored
                lost = snow_cracks.propagate(c.flaws,c.peak,peak,dt,START,2*R,release,c.radius)
                c.stats['surface_J'] += float(np.pi*snow_cracks.G_ICE*(c.radius**2@lost))
            else:
                lost = snow_cracks.grow(c.flaws,c.peak,peak,dt,START,2*R)
            if c.flaws.shape[1]<3:
                work = float(stiffness(c.radius)@(lost*stored))
            c.stats['micro_J'] += work
            c.stats['fracture_J'] += work
    else:
        c.stats['fracture_J'] += float(stiffness(c.radius)@(dissipated(peak)-dissipated(c.peak)))
    c.peak = peak


def energy(c,x,v,spin,plane,normal):
    gap,q = opening(c,x)
    kinetic = .5*M*(sq(v).sum()+.4*R**2*sq(spin).sum())
    elastic = .5*(stiffness(c.radius)@(retained(c.peak)*q**2))
    if c.rate:
        k = stiffness(c.radius)
        if c.cracking:
            k *= 1-c.flaws[:,1]
            if c.flaws.shape[1]>=3:
                k *= 1-c.flaws[:,2]
        elastic = k@(retained(c.peak)*rheo.storage(q,c.memory))
    compression = .5*CONTACT_K*(np.minimum(gap,0.)**2).sum()
    wall = .5*CONTACT_K*(np.minimum(x@normal-plane,0.)**2).sum()
    return float(kinetic+elastic+compression+wall)
