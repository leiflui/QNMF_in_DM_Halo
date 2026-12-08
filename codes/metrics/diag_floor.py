"""Where does the M_halo -> 0 floor of the ladder remainders come from? (27 Oct 2026)
On one background, the (2,2,0) mode of one parity relative to the redshifted local Kerr mode on the same grid, for
  peel   'axis' (numeric_operator.axis_peel, as the ladder runs) or 'default' (from_solution's total-mass factor)
  fluid  'on' (9 fields, closure p/En capped at 1/3, profile mask 1e-6, as the ladder runs) or 'off' (frozen, 6 fields);
         also 'ratio' (uncapped p/En) or a number (constant c_s^2), each with the mask, or 'causal:X' (p/En where
         p/En <= X, the whole fluid response zeroed where p/En > X: the superluminal layer of the undepleted profile)
  Nz may be a list ("32 40 48")
  eta    optional profile-mask threshold (default 1e-6)
usage: python diag_floor.py <solution dir> Nchi Nz lead peel fluid [eta]"""
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

MET = Path(__file__).resolve().parent
sys.path.insert(0, str(MET.parent))
sys.path.insert(0, str(MET))
from dmqnm.background import load  # noqa: E402
from metrics_solver import Grid, kerr, newton  # noqa: E402
import numerical_background as nb  # noqa: E402
import numeric_operator as no  # noqa: E402

sol = load(Path(sys.argv[1]))
Nchi, Nzs, lead = int(sys.argv[2]), [int(n) for n in sys.argv[3].split()], int(sys.argv[4])
peel, fmode = sys.argv[5], sys.argv[6]
eta = float(sys.argv[7]) if len(sys.argv) > 7 else 1e-6
fluid_on = fmode != 'off'
fluid = None
mask = nb.profile_mask(sol, 0.0, 6, eta) if fluid_on and sol.qts['Mhalo'] > 0 else None
if fmode in ('ratio',) or fmode.replace('.', '', 1).isdigit():
    fluid = nb.matter_from_metric(fmode if fmode == 'ratio' else float(fmode), mask=mask)
elif fmode.startswith('causal:'):
    Xc = float(fmode.split(':')[1])
    base_c = nb.matter_from_metric('ratio', mask=mask)

    def fluid(r, chi, env, mp=False):
        out = base_c(r, chi, env, mp)
        drop = (out['cs1x00'] > Xc) | (out['cs2x00'] > Xc)
        if np.any(drop):
            for k, v in out.items():
                if np.ndim(v):
                    out[k] = np.where(drop, 0.0, v)
        return out
elif fluid_on:
    X = 1/3
    base = nb.matter_from_metric('ratio', mask=mask)

    def fluid(r, chi, env, mp=False):
        out = base(r, chi, env, mp)
        for k in (1, 2):
            cs = out[f'cs{k}x00']
            capped = cs > X
            out[f'cs{k}x00'] = np.where(capped, X, cs)
            for d in ('10', '01'):
                out[f'cs{k}x{d}'] = np.where(capped, 0.0, out[f'cs{k}x{d}'])
        return out
bg = nb.from_solution(sol, fluid=fluid)
if peel == 'axis':
    bg.peel = no.axis_peel(bg)
tab = np.loadtxt(MET/'kerr_220_reference.txt')
kerr_w = CubicSpline(tab[:, 0], tab[:, 1] + 1j*tab[:, 2])
kappa = bg.b/(2*bg.rp)
q = bg.OmH/kappa
chi_loc = q/np.sqrt(1 + q**2)
s_ = np.sqrt(1 - chi_loc**2)
scale = kappa*2*(1 + s_)/s_                       # e^Phi / mu: the local mass cancels
w_ref = scale*complex(kerr_w(chi_loc))
sector = 'odd' if lead == 5 else 'even'
for Nz in Nzs:
    gK = Grid(Nz, Nchi, 2, sector)
    wk, _, _ = newton(*no.operator(kerr(chi_loc), gK), gK, w_ref/scale, lead=lead, wtol=1e-12)
    wK = scale*wk
    g = Grid(Nz, Nchi, 2, sector, nfun=9 if fluid_on else 6)
    w, v, h = newton(*no.operator(bg, g, fluid=fluid_on), g, w_ref, lead=lead, wtol=1e-10, maxit=40)
    print(f'{sol.name} | {"axial" if lead == 5 else "polar"} ({Nz},{Nchi}) peel={peel} fluid={fmode} eta={eta:g}: '
          f'w/w_Kloc - 1 = {w/wK - 1:+.4e}  |f|={h[-1][1]:.1e}  chi_loc={chi_loc:.6f}', flush=True)
