"""Single sphere, normal impact against the clamped Kelvin-Voigt wall."""
import numpy as np
from snow_recontact import Ice, DT, K, M, impact


def rebound(speed=2.):
    # Penetration y>0 obeys M y'' + .8 sqrt(K M) y' + K y = 0
    # until the first zero of the reaction, then free flight.
    omega = np.sqrt(K/M)
    decay = .4*omega
    wd = np.sqrt(omega**2-decay**2)
    release = np.arctan2(2*decay*wd, 2*decay**2-omega**2)/wd
    scale = speed*np.exp(-decay*release)
    depth = scale*np.sin(wd*release)/wd
    rate = scale*np.cos(wd*release)-decay*depth
    return -depth-rate*(160*DT-release)


def probe(method, steps):
    x = np.zeros((1,3))
    ice = Ice(x, np.empty((0,2), int), np.empty(0))
    _, _, _, y, _ = impact(ice, np.array([1.,0.,0.]), 2., 0., x.copy(),
                            steps, method=method)
    return y[0,0]


if __name__ == '__main__':
    print('reference m', rebound())
    for method in ('contact','accelerated'):
        print(method, 'absolute nm', [float(abs(probe(method,n)-rebound())*1e9)
                                      for n in (160,320,640)])
