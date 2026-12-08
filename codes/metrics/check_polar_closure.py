"""Polar (2,2,0) mode of a rotating halo with a CAUSAL fluid closure (15 Oct 2026; item 1 of the halo theory paper).

Why: on Fernandes' undepleted profile the 'ratio' closure dP_i = (P_i/En) dEn has a sound speed c_s^2 = P/En that exceeds 1
inside ~1.05 r_+ and diverges at the horizon (446 at 1.0001 r_+ on the j = 0.401 Nx = 260 solution): the tangential
pressure of an Einstein cluster supports superluminal orbits there (the dominant-energy-condition violation Fernandes &
Cardoso report).  The density there is ~1e-3 of its peak, so the profile mask does not remove it.  The axial mode is
insensitive to the sound speed; the polar mode drifted by 2e-4 in Nz with the ratio closure.
Closures (--closure):
  ratio        cs_i = P_i/En  (numerical_background.matter_from_metric default; superluminal near the horizon)
  <number>     cs_i = constant
  cap:<X>      cs_i = min(P_i/En, X), its derivative zeroed where capped
Same reference as check_halo_fluid.py: the redshifted local Kerr mode on the same grid (mu from J).  Main-project metrics
code is imported read-only.
usage: python check_polar_closure.py <solution dir> Nchi "Nz ..." --closure C [--mask RCUT CUTPOW eta] [--lead 1|5]"""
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


def opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


sol = load(Path(sys.argv[1]))
Nchi = int(sys.argv[2])
Nzs = [int(n) for n in sys.argv[3].split()]
closure = opt('--closure', 'ratio')
lead = int(opt('--lead', '1'))
mask = None
if '--mask' in sys.argv:
    i = sys.argv.index('--mask')
    mask = nb.profile_mask(sol, float(sys.argv[i + 1]), int(sys.argv[i + 2]), float(sys.argv[i + 3]))

if closure.startswith('cap:'):
    X = float(closure[4:])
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
else:
    fluid = nb.matter_from_metric(closure if closure == 'ratio' else float(closure), mask=mask)

bg = nb.from_solution(sol, fluid=fluid)
bg.peel = no.axis_peel(bg)
tab = np.loadtxt(MET/'kerr_220_reference.txt')
kerr_w = CubicSpline(tab[:, 0], tab[:, 1] + 1j*tab[:, 2])
kappa, J = bg.b/(2*bg.rp), sol.angular_momentum()
q = bg.OmH/kappa
chi_loc = q/np.sqrt(1 + q**2)
s_ = np.sqrt(1 - chi_loc**2)
mu = np.sqrt(J/chi_loc)
ePhi = kappa*2*mu*(1 + s_)/s_
w_ref = ePhi/mu*complex(kerr_w(chi_loc))
sector = 'odd' if lead == 5 else 'even'
name = 'axial' if lead == 5 else 'polar'
print(f'{sol.name}: closure {closure}, mask {"on" if mask else "off"}, chi_loc={chi_loc:.6f} e^Phi={ePhi:.6f}', flush=True)
for Nz in Nzs:
    gK = Grid(Nz, Nchi, 2, sector)
    wk, _, _ = newton(*no.operator(kerr(chi_loc), gK), gK, w_ref*mu/ePhi, lead=lead, wtol=1e-12)
    wK = ePhi/mu*wk
    g = Grid(Nz, Nchi, 2, sector, nfun=9)
    w, v, h = newton(*no.operator(bg, g, fluid=True), g, w_ref, lead=lead, wtol=1e-10, maxit=40)
    print(f'  ({Nz},{Nchi}) {name} fluid [{closure}]: w = {w:.10f}  w/w_Kloc - 1 = {w/wK - 1:+.4e}  its={len(h)} |f|={h[-1][1]:.1e}',
          flush=True)
