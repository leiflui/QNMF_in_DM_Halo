"""Eigenvector of the (2,2,0) mode for the Fig. 1 portrait (28 Oct 2026): one background, polar-led, fluid closure
p/En capped at 1/3 with the conservation rows down-weighted (w_E = 0.1 then 0.01, continued), default asymptotic factor
P0 = e^{i w r} r^{2 i M w} ((r - r_+)/r)^{-i (w - m Omega_H) r_+/b}.  Saves the coefficient vector and everything needed to
rebuild the fields on a grid (fig1_portrait.py).
usage: python fig1_mode_solve.py <solution dir> <out.npz> [Nz Nchi lead]"""
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

MET = Path(__file__).resolve().parent
sys.path.insert(0, str(MET.parent))
sys.path.insert(0, str(MET))
from dmqnm.background import load  # noqa: E402
from metrics_solver import Grid, newton  # noqa: E402
import numerical_background as nb  # noqa: E402
import numeric_operator as no  # noqa: E402

sol = load(Path(sys.argv[1]))
out = Path(sys.argv[2])
Nz, Nchi, lead = (int(a) for a in sys.argv[3:6]) if len(sys.argv) > 5 else (32, 6, 1)
mask = nb.profile_mask(sol, 0.0, 6, 1e-6)
base = nb.matter_from_metric('ratio', mask=mask)


def fluid(r, chi, env, mp=False):
    o = base(r, chi, env, mp)
    for k in (1, 2):
        capped = o[f'cs{k}x00'] > 1/3
        o[f'cs{k}x00'] = np.where(capped, 1/3, o[f'cs{k}x00'])
        for d in ('10', '01'):
            o[f'cs{k}x{d}'] = np.where(capped, 0.0, o[f'cs{k}x{d}'])
    return o


bg = nb.from_solution(sol, fluid=fluid)
tab = np.loadtxt(MET/'kerr_220_reference.txt')
kerr_w = CubicSpline(tab[:, 0], tab[:, 1] + 1j*tab[:, 2])
kappa = bg.b/(2*bg.rp)
q = bg.OmH/kappa
chi_loc = q/np.sqrt(1 + q**2)
s_ = np.sqrt(1 - chi_loc**2)
w = kappa*2*(1 + s_)/s_*complex(kerr_w(chi_loc))
g = Grid(Nz, Nchi, 2, 'even' if lead == 1 else 'odd', nfun=9)
D = no.operator(bg, g, fluid=True)
npts = len(g.points()[0])
v = None
for wE in (0.1, 0.01):
    Ds = [Dp.copy() for Dp in D]
    for Dp in Ds:
        Dp[10*npts:] *= wE
    w, v, h = newton(*Ds, g, w, lead=lead, wtol=1e-11, maxit=40, v0=v)
    print(f'w_E={wE}: w = {w:.10f}  w/w_ref - 1 = {w/(kappa*2*(1 + s_)/s_*complex(kerr_w(chi_loc))) - 1:+.3e}  |f|={h[-1][1]:.1e}',
          flush=True)
np.savez(out, v=v, w=w, unknowns=np.array(g.unknowns), Nz=Nz, Nchi=Nchi, m=2, lead=lead, rp=bg.rp, M=bg.M, b=bg.b,
         OmH=bg.OmH, M_BH=sol.smarr_bh_mass(), rH=sol.rh, sol=str(sol.path))
print('saved', out)
