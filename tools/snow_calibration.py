"""Joint effective calibration from published snow regressions, SI units."""
import numpy as np
from scipy.optimize import least_squares
from contextlib import contextmanager
import snow_cohesion as law
from snow_bonds import R, M, grow

REFERENCE = (-10.,3600.)


def targets(rho):
    # van Herwijnen et al. (2016) Eq.8; Sigrist et al. (2005) Fig.2.
    E = .93*rho**2.8
    strength = 79700*(rho/917)**2.4
    toughness = 21600*(rho/917)**2.1
    return np.column_stack((E,strength,toughness))


def factor(rho):
    # Expected area fraction of bonds cutting a unit plane. Randomly
    # oriented site-diluted FCC, neglect external surface and disconnected sites.
    fill = rho/(917*np.pi/(3*np.sqrt(2)))
    number = rho/(917*4*np.pi*R**3/3)
    temp,age = REFERENCE
    r = R*.105*(1+age*np.exp(.07*temp)/60)**.18
    return number*6*fill*R*np.pi*r*r*(1+.35**2/3)


def predicted(rho, pars):
    k, stress, gc = pars
    area = factor(rho)
    # Parallel equivalent links, gauge length 2R; K_I^2 = E*G.
    E = area*k/(np.pi*(.25*R)**2)*(2*R)
    return np.column_stack((E,area*stress,np.sqrt(E*area*gc)))


def fit():
    rho = np.arange(260.,341.,20.)
    def residual(logpars):
        return np.log(predicted(rho,np.exp(logpars))/targets(rho)).ravel()
    sol = least_squares(residual,np.log([400.,380000.,12.]))
    if not sol.success:
        raise RuntimeError(sol.message)
    return np.exp(sol.x)


@contextmanager
def calibration(params):
    # Isolated single-thread worker; restore even on failed trial.
    original = law.K,law.STRENGTH,law.GC,law.START,law.END
    k,t,g = params
    start = t*np.pi*(.25*R)**2/k
    end = 2*g/t
    if not 0 < start < end:
        raise ValueError('invalid cohesive softening interval')
    try:
        law.K,law.STRENGTH,law.GC,law.START,law.END = k,t,g,start,end
        yield
    finally:
        law.K,law.STRENGTH,law.GC,law.START,law.END = original


def network_check(seed, pars, size=7):
    """Uniform uniaxial strain test on the actual finite aggregates.
    Uses the mean over loading directions and no lateral relaxation.
    """
    rng = np.random.default_rng(seed)
    rng.uniform(300,7200)
    fill = rng.uniform(.38,.54)
    ice = grow(rng,size,REFERENCE[1],REFERENCE[0],fill)
    a = np.indices((2*size+1,)*3).reshape(3,-1).T-size
    sites = np.count_nonzero((a.sum(1)%2 == 0) & ((a*a).sum(1) <= size**2))
    volume = sites*(2*R)**3/np.sqrt(2)
    rho = M*len(ice.x)/volume
    k = pars[0]*(ice.neck/(.25*R))**2
    # <cos^4> = 1/5; <cos² sin²> = 2/15.
    tangent = (2*R)**2*(.2+.45*2/15)*k.sum()/volume
    return rho,tangent,targets(np.array([rho]))[0,0]


def fabric(seed):
    # The tangent and cut-area fraction share sum(A_i)/V. Recover that
    # geometry factor from a unit reference neck stiffness.
    rho, tangent, _ = network_check(seed,[1.])
    phi = tangent*np.pi*(.25*R)**2/(4*R*(.2+.45*2/15))
    return rho,phi


def network_prediction(area, pars):
    """Isotropic orientation average for affine uniaxial extension."""
    k,t,g = pars
    a = t*np.pi*(.25*R)**2/k
    b = 2*g/t
    if b <= a:
        raise ValueError('softening interval')
    mu = (np.arange(256)+.5)/256
    # Effective gap divided by applied elongation along a gauge of length 2R.
    c = mu*np.sqrt(.45+.55*mu**2)
    displacement = np.geomspace(a,b,384)
    opening = displacement[:,None]*c
    traction = t*np.maximum(0,np.minimum(opening/a,(b-opening)/(b-a)))
    strength = 2*area*np.max(np.mean(traction*c,axis=1))
    E = 4*R*area*k*(.2+.45*2/15)/(np.pi*(.25*R)**2)
    return np.column_stack((E,strength,np.sqrt(E*area*g)))


def fit_network():
    # Do not use the validation seeds 0..15 to estimate the coefficients.
    rho,area = np.array([fabric(seed) for seed in range(1000,1128)]).T
    mask = (rho>=260)&(rho<=340)
    def residual(p):
        return np.log(network_prediction(area[mask],np.exp(p))/targets(rho[mask])).ravel()
    sol = least_squares(residual,np.log(fit()))
    if not sol.success:
        raise RuntimeError(sol.message)
    return np.exp(sol.x)


if __name__ == '__main__':
    p = fit()
    print('k, strength, Gc',p)
    for rho in [np.arange(260.,341.,20.),np.array([250.,270.,290.,310.,330.,350.])]:
        print(rho, 'RMS relative %',100*np.sqrt(np.mean((predicted(rho,p)/targets(rho)-1)**2,0)))
    rho = np.array([300.,320.])
    print('E, strength, toughness, in SI',predicted(rho,p))
    print('implied bulk G',factor(rho)*p[2])
    print('independent three-point bending at 320: measured 3500 +/- 700 Pa sqrt(m), relative difference %',
          100*(predicted(rho,p)[1,2]/3500-1))
    network = np.array([network_check(s,p) for s in range(16)])
    print('network density range',network[:,0].min(),network[:,0].max(),
          'affine tangent relative RMS %',100*np.sqrt(np.mean((network[:,1]/network[:,2]-1)**2)))
    print('time factor -3 vs -10 C, model and Arrhenius',
          np.exp(.07*7),np.exp(10.18*4184/8.314*(1/263.15-1/270.15)))
    new = fit_network()
    print('network fit',new)
    for seeds in (range(1000,1128),range(16)):
        d,phi = np.array([fabric(seed) for seed in seeds]).T
        valid = (d>=260)&(d<=340) if seeds.start else np.ones(len(d),bool)
        if seeds.start:
            phi320 = np.exp(np.mean(np.log(phi[valid]*(320/d[valid])**2)))
            bend = network_prediction(np.array([phi320]),new)[0,2]
            print('320 density squared area interpolation, K, difference %',bend,100*(bend/3500-1))
        pred = network_prediction(phi[valid],new)
        print('N, network relative RMS %',valid.sum(),
              100*np.sqrt(np.mean((pred/targets(d[valid])-1)**2,0)))
    with calibration(new):
        print('new start/end um',1e6*law.START,1e6*law.END)
    with calibration(p):
        print('start/end um',1e6*law.START,1e6*law.END)
