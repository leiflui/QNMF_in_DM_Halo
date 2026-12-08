"""Does the conservation-row weight w_E change the answer, or only how the truncation error is distributed?

The four conservation rows follow from the ten field equations through the linearised Bianchi identity,
    nabla-bar_mu E^mu_nu = -8 pi delta(nabla_mu T^mu_nu),   E^mu_nu = delta G^mu_nu - 8 pi delta T^mu_nu,
so any positive weight leaves an exact solution exact.  A dependence on w_E is therefore discretisation error, and the
test is a reference that solves the full Einstein-matter system with no weights at all.

Static, undepleted Fernandes halo (the production profile, closure capped at c_t^2 = 1/3, masked below 1e-6 of the peak
density).  Reference: the axial master equation on a complex areal contour (ht_axial/ht_axial_cs.py), in which the
fluid is eliminated analytically, so it has no conservation rows, no displacement and no weight.  2D: numeric_operator
with the conservation rows multiplied by w_E, axial-led (2,2,0), and the Einstein rows alone (w_E = 0).
At every solution: the residual of the ten Einstein rows and of the four conservation rows (the latter unweighted), and
where the conservation residual sits.
usage: python weight_exact_test.py Mh "Nz ..." "wE ..." [--polar] [--ratio]   (solver units, a0 = 100.358, r_H = 1/2)
  --polar  polar-led instead of axial-led (no exact reference: the static polar 1D solver does not converge here)
  --ratio  uncapped closure c_t^2 = p_t/eps instead of the production cap at 1/3"""
import contextlib
import io
import math
import sys
from pathlib import Path

import numpy as np

MET = Path(__file__).resolve().parent
sys.path.insert(0, str(MET.parent)); sys.path.insert(0, str(MET)); sys.path.insert(0, str(MET/'ht_axial'))
from dmqnm.background import DEFAULT_DATA as LIB, load  # noqa: E402
from metrics_solver import Grid, newton  # noqa: E402
import numerical_background as nb  # noqa: E402
import numeric_operator as no  # noqa: E402
from fernandes_static import fernandes_static  # noqa: E402
import ht_axial_cs as HC  # noqa: E402

A0 = 100.358
POLAR, RATIO = '--polar' in sys.argv, '--ratio' in sys.argv
sys.argv = [a for a in sys.argv if not a.startswith('--')]
Mh = float(sys.argv[1])
NZ = [int(v) for v in sys.argv[2].split()] if len(sys.argv) > 2 else [40, 48]
WE = [float(v) for v in sys.argv[3].split()] if len(sys.argv) > 3 else [1, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 3e-4, 1e-4]

# ---- exact reference (full system, no weights)
with contextlib.redirect_stderr(io.StringIO()):
    hb = HC.Fernandes(Mh, A0)
wref1 = math.exp(hb.psiH)*HC.W_SCHW[0]
ex = {}
for N in (80, 100):
    w0 = HC.Problem(hb, N).static_mode(wref1)
    ex[N] = w0/wref1 - 1
    print(f'exact 1D N={N}: w = {w0:.12f}  remainder = {ex[N]:+.8e}', flush=True)
rem_ex = ex[100]

# ---- 2D METRICS on the closed-form static metric
mask = nb.profile_mask(load(LIB/'j=0.000, Mh=10.038, a0=100.358, Nx=150, Ny=1'), 0.0, 12)
base = nb.matter_from_metric('ratio', mask=mask)


def fluid(r, chi, env, **kw):
    out = base(r, chi, env, **kw)
    if RATIO:
        return out
    for k in (1, 2):
        cs = out[f'cs{k}x00']; capped = cs > 1/3
        out[f'cs{k}x00'] = np.where(capped, 1/3, cs)
        for d in ('10', '01'):
            out[f'cs{k}x{d}'] = np.where(capped, 0.0, out[f'cs{k}x{d}'])
    return out


bg = fernandes_static(Mh, A0, fluid=fluid)
bg.peel = no.axis_peel(bg)
wref = 4*(bg.b/(2*bg.rp))*(0.373671684418 - 0.088962315689j)
print(f'{"polar" if POLAR else "axial"}-led, closure {"ratio (uncapped)" if RATIO else "cap 1/3"}; Mh = {Mh}, a0 = {A0}: w_ref 2D = {wref:.12f}, 1D = {wref1:.12f}', flush=True)


def report(tag, w, v, Ds, wE, g):
    z, _ = g.points(); npts = len(z); rr = 2*bg.rp/(1 + z)
    f = sum(w**p*Dp for p, Dp in enumerate(Ds)) @ v
    fE = f[:10*npts]
    s = f'{tag}: remainder {w/wref - 1:+.6e}  minus exact {w/wref - 1 - rem_ex:+.2e}  |E rows| {np.linalg.norm(fE):.1e}'
    if len(f) > 10*npts:
        fC = np.abs(f[10*npts:].reshape(4, npts)).max(axis=0)/(wE if wE else 1)
        i = int(np.argmax(fC)); out = rr > 1.2*bg.rp
        s += (f'  |C rows| {np.linalg.norm(f[10*npts:])/(wE if wE else 1):.1e} (max at r/r+ = {rr[i]/bg.rp:.3f},'
              f' max beyond 1.2 r+ {fC[out].max():.1e})')
    print(s, flush=True)


for Nz in NZ:
    g = Grid(Nz, 4, 2, 'even' if POLAR else 'odd', nfun=9)
    D = no.operator(bg, g, fluid=True)
    npts = len(g.points()[0]); eu = slice(10*npts, D[0].shape[0])
    w, v = wref, None
    for wE in WE:
        Ds = [Dp.copy() for Dp in D]
        for Dp in Ds:
            Dp[eu] *= wE
        w, v, h = newton(*Ds, g, w, lead=1 if POLAR else 5, wtol=1e-12, maxit=40, v0=v)
        report(f'Nz={Nz} w_E={wE:<7g}', w, v, Ds, wE, g)
    De = no.operator(bg, g, fluid=True, euler=False)
    we, ve, h = newton(*De, g, w, lead=1 if POLAR else 5, wtol=1e-12, maxit=40, v0=v)
    report(f'Nz={Nz} Einstein only', we, ve, De, 0, g)
