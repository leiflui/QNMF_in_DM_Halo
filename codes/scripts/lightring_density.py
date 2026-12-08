"""Halo density at the light ring, relative to the black hole's mean density there (27 Oct 2026).
delta_LR = 4 pi R_c^2 eps(LR), with LR the prograde equatorial circular photon orbit of the numerical metric, R_c =
sqrt(g_phiphi) its circumferential radius and eps the halo energy density (Fernandes' prescribed profile, a scalar).
Static, it is m'(R) = eps / (3 m / 4 pi R^3) at R = 3m: the local density over the hole's mean density inside the light
ring, and it alone sets lambda / Omega = sqrt(1 - 3 delta_LR) (Fonseca et al. 2025 Eq. 51).  For Fernandes' profile with
a0 >> M it is 2 M_halo M_BH / a0^2 at chi = 0.   usage: from lightring_density import delta_lr"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _lr_condition(sol, x):
    """d/dr of the photon's g_tt + 2 Omega g_tphi + Omega^2 g_phiphi at fixed prograde Omega (zero at the light ring)."""
    th = np.pi/2
    m = sol.metric(x, th)
    gtt, gtp, gpp = m['tt'], m['tphi'], m['phiphi']
    Om = (-gtp + np.sqrt(gtp**2 - gtt*gpp))/gpp                  # prograde null circular angular velocity
    h = 1e-6
    mp, mm = sol.metric(x + h, th), sol.metric(x - h, th)
    d = {k: (mp[k] - mm[k])/(2*h) for k in ('tt', 'tphi', 'phiphi')}
    return d['tt'] + 2*Om*d['tphi'] + Om**2*d['phiphi']


def light_ring(sol):
    """Solver x of the prograde equatorial light ring."""
    xs = np.linspace(-0.999, 0.9, 2000)
    f = np.array([_lr_condition(sol, x) for x in xs])
    i = np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]
    if not len(i):
        raise RuntimeError('no light ring found')
    return brentq(lambda x: _lr_condition(sol, x), xs[i[0]], xs[i[0] + 1], xtol=1e-13)


def delta_lr(sol):
    from dmqnm.background import energy_density
    x = light_ring(sol)
    Rc2 = sol.metric(x, np.pi/2)['phiphi']
    eps = float(energy_density(x, sol.rh, sol.qts['Mh_input'], sol.qts['a0']))
    return 4*np.pi*Rc2*eps, x


if __name__ == '__main__':
    from dmqnm.background import load
    for d in sys.argv[1:]:
        s = load(Path(d))
        M = s.smarr_bh_mass()
        dl, x = delta_lr(s)
        Rc = np.sqrt(s.metric(x, np.pi/2)['phiphi'])
        print(f"{s.name}: delta_LR = {dl:.4e}  2 Mh M/a0^2 = {2*s.qts['Mhalo']*M/s.qts['a0']**2:.4e}  "
              f"R_c(LR)/M_BH = {Rc/M:.4f}  C = {s.compactness:.3e}")
