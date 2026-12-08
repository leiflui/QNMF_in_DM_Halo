"""Is the M_halo -> 0 floor a least-squares compromise? (27 Oct 2026)
The collocated system is overdetermined and Gauss-Newton minimises the total residual.  The conservation (Euler) rows
are scaled by one global factor (numeric_operator.operator, euler_scale='global'), so their weight does not shrink with
M_h; if they cannot be satisfied at this resolution, the frequency is traded against them by an M_h-independent amount.
Test: rescale the Euler rows by w_E and re-solve.  A consistent system gives the same omega for every w_E; a compromise
moves omega by about the floor.  Also prints the residual split (Einstein rows | Euler rows) and where the Euler residual
lives (by r / r_+).
Nz may be a list ("40 48"); the w_E are solved in the order given, each from the previous eigenvector.  Besides the
diagnostic line, each solve prints a ladder-format line ("(Nz,Nchi) <sector> fluid [<closure> w_E=..]: w = ...") that
scripts/small_mhalo_figure.py reads.
Mode: (2,2,0) unless DMQNM_LMN="l,m,n" is set (29 Oct 2026; e.g. 3,3,0 or the overtone 2,2,1); the Kerr seed is then read
from kerr_<lmn>_reference.txt (gen_kerr_reference.py), and the ladder-format line names the mode after the sector.
DMQNM_WTOL relaxes Newton's frequency tolerance (default 1e-12 Kerr, 1e-11 halo): the overtone's Gauss-Newton converges
only linearly once it reaches its ~1e-10 truncation level, so at 1e-12 it always ran its 40 iterations (Kerr (2,2,1) is
already within 1e-10 of Leaver there; kerr_modes_check.py).
usage: python diag_weight.py <solution dir> Nchi Nz lead fluid [w_E ...]      fluid: cap | ratio | number | causal:X"""
import os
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
Nchi, Nzs, lead, fmode = int(sys.argv[2]), [int(n) for n in sys.argv[3].split()], int(sys.argv[4]), sys.argv[5]
wEs = [float(v) for v in sys.argv[6:]] or [1.0, 0.1, 10.0]
mask = nb.profile_mask(sol, 0.0, 6, 1e-6)
base = nb.matter_from_metric('ratio', mask=mask)
if fmode == 'ratio':
    fluid = base
elif fmode == 'cap':
    def fluid(r, chi, env, mp=False):
        out = base(r, chi, env, mp)
        for k in (1, 2):
            cs = out[f'cs{k}x00']
            capped = cs > 1/3
            out[f'cs{k}x00'] = np.where(capped, 1/3, cs)
            for d in ('10', '01'):
                out[f'cs{k}x{d}'] = np.where(capped, 0.0, out[f'cs{k}x{d}'])
        return out
elif fmode.startswith('causal:'):
    Xc = float(fmode.split(':')[1])

    def fluid(r, chi, env, mp=False):
        out = base(r, chi, env, mp)
        drop = (out['cs1x00'] > Xc) | (out['cs2x00'] > Xc)
        for k, v in out.items():
            if np.ndim(v):
                out[k] = np.where(drop, 0.0, v)
        return out
else:
    fluid = nb.matter_from_metric(float(fmode), mask=mask)
bg = nb.from_solution(sol, fluid=fluid)
bg.peel = no.axis_peel(bg)
L, M, N = (int(v) for v in os.environ.get('DMQNM_LMN', '2,2,0').split(','))
LMN = f'{L}{M}{N}'
WTOL = os.environ.get('DMQNM_WTOL')
tab = np.loadtxt(MET/f'kerr_{LMN}_reference.txt')
kerr_w = CubicSpline(tab[:, 0], tab[:, 1] + 1j*tab[:, 2])
kappa = bg.b/(2*bg.rp)
q = bg.OmH/kappa
chi_loc = q/np.sqrt(1 + q**2)
s_ = np.sqrt(1 - chi_loc**2)
scale = kappa*2*(1 + s_)/s_
sector = 'odd' if lead == 5 else 'even'
sname = ('axial' if lead == 5 else 'polar') + ('' if LMN == '220' else f' {LMN}')
for Nz in Nzs:
    gK = Grid(Nz, Nchi, M, sector)
    wk, _, _ = newton(*no.operator(kerr(chi_loc), gK), gK, complex(kerr_w(chi_loc)), lead=lead,
                        wtol=float(WTOL or 1e-12))
    wK = scale*wk
    g = Grid(Nz, Nchi, M, sector, nfun=9)
    D = no.operator(bg, g, fluid=True)
    z, _ = g.points()
    npts = len(z)
    neq = D[0].shape[0]//npts
    eu = slice(10*npts, neq*npts)
    rr = (2/(1 + z))                                   # r / r_+ at each node
    tag = f'{sol.name} | {sname} ({Nz},{Nchi}) fluid={fmode}'
    w, v = wK, None
    for wE in wEs:
        Ds = [Dp.copy() for Dp in D]
        for Dp in Ds:
            Dp[eu] *= wE
        w, v, h = newton(*Ds, g, w, lead=lead, wtol=float(WTOL or 1e-11), maxit=40, v0=v)
        f = sum(w**p*Dp for p, Dp in enumerate(D)) @ v                # residual of the UNweighted system
        fE, fU = np.linalg.norm(f[:10*npts]), np.linalg.norm(f[eu])
        fu = np.abs(f[eu]).reshape(neq - 10, npts).max(axis=0)
        top = np.argsort(fu)[::-1][:3]
        where = ' '.join(f'{rr[i]:.4g}' for i in top)
        print(f'{tag} w_E={wE:g}: w/w_Kloc - 1 = {w/wK - 1:+.4e}  |f| Einstein {fE:.1e} Euler {fU:.1e}  '
              f'Euler residual peaks at r/r+ = {where}', flush=True)
        print(f'  ({Nz},{Nchi}) {sname} fluid [{fmode} w_E={wE:g}]: w = {w:.10f}  w/w_Kloc - 1 = {w/wK - 1:+.4e}  '
              f'its={len(h)} |f|={h[-1][1]:.1e}', flush=True)
