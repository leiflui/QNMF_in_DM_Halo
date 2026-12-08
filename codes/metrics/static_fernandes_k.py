"""k at chi = 0 on Fernandes' own halo (29 Oct 2026): is omega/omega_ref - 1 = k delta_LR the same k as on the rotating
ladders (axial 0.79+0.39i at chi = 0.4, 0.84+0.31i at 0.8; polar 0.93+0.56i, 1.00+0.61i), and how does it compare with
Cardoso/Pezzella's halo, where the static 1D shifts give k ~ 0.59+0.36i (axial)?  Separates spin from profile.
  background  the independent static metric (fernandes_static.py), no cutoff, fluid closure capped at c_t^2 = 1/3 as in
              production, masked where the prescribed density < 1e-6 of its peak
  METRICS     (2,2,0), axial- and polar-led, conservation rows weighted by w_E = 0.03, 0.01 (diag_weight.py), N_chi = 4
  omega_ref   4 kappa omega_Schw (M_BH = 1), the redshifted local Kerr mode at chi_loc = 0
  delta_LR    m'(rho) at the light ring, rho = 3 m (static Einstein cluster), from the closed-form b(R):
              rho = b^2 R, 1 - 2m/rho = (1 + 2 R b'/b)^2 (Fernandes Suppl.; dimensionless, no unit conversion needed)
usage: python static_fernandes_k.py Mh [Mh ...]     (solver units, a0 = 100.358 as the library static solution)"""
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
import sympy as sp

MET = Path(__file__).resolve().parent
sys.path.insert(0, str(MET.parent))
sys.path.insert(0, str(MET))
from dmqnm.background import DEFAULT_DATA as LIB, load  # noqa: E402
from metrics_solver import Grid, newton  # noqa: E402
import numerical_background as nb  # noqa: E402
import numeric_operator as no  # noqa: E402
from fernandes_static import _R, _b_expr, fernandes_static  # noqa: E402

A0, RH = 100.358, 0.5
W0 = 0.373671684418 - 0.088962315689j
mp.mp.dps = 40
mask = nb.profile_mask(load(LIB/'j=0.000, Mh=10.038, a0=100.358, Nx=150, Ny=1'), 0.0, 12)
base = nb.matter_from_metric('ratio', mask=mask)


def fluid(r, chi, env, **kw):                      # production closure: p_t/eps capped at 1/3
    out = base(r, chi, env, **kw)
    for k in (1, 2):
        cs = out[f'cs{k}x00']
        capped = cs > 1/3
        out[f'cs{k}x00'] = np.where(capped, 1/3, cs)
        for d in ('10', '01'):
            out[f'cs{k}x{d}'] = np.where(capped, 0.0, out[f'cs{k}x{d}'])
    return out


def delta_lr(Mh):
    b = _b_expr(RH, Mh*(A0 + RH), A0)
    bp = sp.diff(b, _R)
    rho = b**2*_R
    m = rho/2*(1 - (1 + 2*_R*bp/b)**2)
    fr, fm = sp.lambdify(_R, rho, 'mpmath'), sp.lambdify(_R, m, 'mpmath')
    RL = mp.findroot(lambda R: fr(R) - 3*fm(R), (2 + mp.sqrt(3))*RH)
    return float(mp.diff(fm, RL)/mp.diff(fr, RL)), float(RL)


for Mh in [float(v) for v in sys.argv[1:]] or [0.5, 1.0]:
    dLR, RL = delta_lr(Mh)
    bg = fernandes_static(Mh, A0, fluid=fluid)
    bg.peel = no.axis_peel(bg)
    wref = 4*(bg.b/(2*bg.rp))*W0
    print(f'M_h = {Mh} (solver units), a0 = {A0}: delta_LR = {dLR:.6e} (light ring at R = {RL:.6f}), '
          f'omega_ref = {wref:.10f}', flush=True)
    for lead, sector, name in ((5, 'odd', 'axial'), (1, 'even', 'polar')):
        v = None
        for Nz in (40, 48):
            g = Grid(Nz, 4, 2, sector, nfun=9)
            D = no.operator(bg, g, fluid=True)
            npts = len(g.points()[0])
            eu = slice(10*npts, D[0].shape[0])
            w = wref
            for wE in (0.03, 0.01):
                Ds = [Dp.copy() for Dp in D]
                for Dp in Ds:
                    Dp[eu] *= wE
                w, v_, h = newton(*Ds, g, w, lead=lead, wtol=1e-12, maxit=40)
                rem = w/wref - 1
                print(f'  {name} Nz={Nz} w_E={wE:g}: w = {w:.10f}  w/w_ref - 1 = {rem:+.4e}  k = {rem/dLR:.4f}', flush=True)
