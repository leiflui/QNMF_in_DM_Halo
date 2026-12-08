"""Diagnostics of the axial-led (2,2,1) on one halo, with the settings of run_sweep.py (ISO=0, SHIFT=auto, REMAP=1,
eta = 1e-14, w_E = 0.003, rm = 25, theta = 0.9).
  pin     sigma_min of the column-equilibrated operator at w0 (1 + d), d = 0, 1e-4, 1e-3, 1e-2: how sharply the
          collocated equations fix the frequency (slope ~ d sigma_min / d(w/w)), and the next singular values
  locate  Newton from w0, then the residual by equation block and by radial node, and the coefficient envelope of
          each function (largest |c| in the last Chebyshev orders relative to the largest overall)
w0 = w_ref (1 + rem0).
usage: python diag_221.py pin|vec|landscape|locate <solution dir> Nz Nchi "rem0_re rem0_im" """
import os, sys, time
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]; MET = REPO/'codes'/'metrics'
sys.path[:0] = [str(MET.parent), str(MET), str(HERE)]
os.environ.setdefault('REMAP', '1')
from dmqnm.background import load
from metrics_solver import Grid
import cs_map as no
from cs_common import julia_complex, newton_eq
mode, d, Nz, Nchi = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
rem0 = complex(*[float(q) for q in sys.argv[5].split()])
sol = load(d); bg = julia_complex(sol, eta=1e-14)
tab = np.loadtxt(REPO/'data'/'tables'/'kerr_221_dense.txt'); kw = CubicSpline(tab[:, 0], tab[:, 1] + 1j*tab[:, 2])
kappa = bg.b/(2*bg.rp); q = bg.OmH/kappa; chi = q/np.sqrt(1 + q**2); s_ = np.sqrt(1 - chi**2); wref = kappa*2*(1 + s_)/s_*complex(kw(chi))
w0 = wref*(1 + rem0)
g = Grid(Nz, Nchi, 2, 'odd', nfun=9); g.beta, g.iso, g.theta, g.rm, g.pw = 6.0, False, 0.9, 25.0, 2; g.shift = bg.M - 1.0
t0 = time.time(); D = [Dp.copy() for Dp in no.operator(bg, g, fluid=True)]
npts = len(g.points()[0])
for Dp in D: Dp[10*npts:] *= 0.003
print(f'{d.name} {mode} N_z={Nz} N_chi={Nchi}: chi_loc {chi:.4f}, w_ref {wref:.8f}, rem0 {rem0:.4e}; operator {D[0].shape} built in {time.time()-t0:.0f}s', flush=True)
if mode == 'vec':
    # the right singular vectors of the smallest singular values at w0: which functions and which radial nodes they live on
    Dw = sum(w0**p*Dp for p, Dp in enumerate(D)); cn = np.linalg.norm(Dw, axis=0); cn[cn == 0] = 1
    U, S, Vh = np.linalg.svd(Dw/cn, full_matrices=False)
    import numpy.polynomial.chebyshev as Ch
    z = g.points()[0]; zu = np.unique(np.round(z, 13))
    r = no.rmap(zu, bg.rp, 6.0, None, 0.9, 25.0, 2, shift=bg.M - 1.0)[0]
    T0 = np.stack([Ch.chebval(zu, np.eye(Nz + 1)[n]) for n in range(Nz + 1)])
    for j in range(1, 4):
        x = Vh[-j].conj()/cn
        share = {k: np.sum(np.abs(x[[g.index[u] for u in g.unknowns if u[0] == k]])**2) for k in range(1, 10)}
        tot = sum(share.values())
        prof = np.zeros(len(zu))
        for k in range(1, 10):
            for l in g.ells[k]:
                c = np.array([x[g.index[(k, n, l)]] for n in range(Nz + 1)]); prof = np.maximum(prof, np.abs(c @ T0))
        top = np.argsort(-prof)[:4]
        print(f'  sigma {S[-j]:.3e}: ' + ' '.join(f'h{k} {share[k]/tot:.2f}' for k in share if share[k]/tot > 0.01) +
              ' | largest at r = ' + ', '.join(f'{r[i].real:.2f}{r[i].imag:+.2f}i' for i in top), flush=True)
elif mode == 'landscape':
    # what Newton minimises: min over v (v[fix] = 1) of |D(w) v|, at w = w0 (1 + d) along the real and imaginary directions
    fix = g.index[(5, 0, abs(g.m))]; free = np.array([i for i in range(D[0].shape[1]) if i != fix])
    for dd in (0.0, 1e-3, -1e-3, 1e-3j, -1e-3j, 1e-2, 1e-2j):
        Dw = sum((w0*(1 + dd))**p*Dp for p, Dp in enumerate(D)); A = Dw[:, free]; cn = np.linalg.norm(A, axis=0); cn[cn == 0] = 1
        x = np.linalg.lstsq(A/cn, -Dw[:, fix], rcond=1e-15)[0]
        print(f'  d = {dd}: residual {np.linalg.norm(A @ (x/cn) + Dw[:, fix]):.4e}', flush=True)
elif mode == 'pin':
    for dd in (0.0, 1e-4, 1e-3, 1e-2):
        Dw = sum((w0*(1 + dd))**p*Dp for p, Dp in enumerate(D)); cn = np.linalg.norm(Dw, axis=0); cn[cn == 0] = 1
        S = np.linalg.svd(Dw/cn, compute_uv=False)
        print(f'  d = {dd:g}: smallest singular values {S[-1]:.3e} {S[-2]:.3e} {S[-3]:.3e}', flush=True)
else:
    w, v, h = newton_eq(*D, g, w0, lead=5, wtol=1e-10, maxit=10)
    print(f'  Newton: rem {w/wref - 1:.5e} after {len(h)} steps; |f| history ' + ' '.join(f'{x[1]:.1e}' for x in h), flush=True)
    fv = sum(w**p*(Dp @ v) for p, Dp in enumerate(D)); nq = fv.size//npts; F = np.abs(fv).reshape(nq, npts)
    print('  by equation block: ' + ' '.join(f'{k}:{np.sqrt((F[k]**2).sum()):.1e}' for k in range(nq)))
    z = g.points()[0]; zu = np.unique(np.round(z, 13)); iz = np.searchsorted(zu, np.round(z, 13))
    r = no.rmap(zu, bg.rp, 6.0, None, 0.9, 25.0, 2, shift=bg.M - 1.0)[0]
    E2 = np.zeros(len(zu)); np.add.at(E2, iz, (F[:10]**2).sum(0)); U2 = np.zeros(len(zu)); np.add.at(U2, iz, (F[10:]**2).sum(0))
    tot = (E2 + U2).sum(); order = np.argsort(-(E2 + U2))
    print('  radial nodes holding the most residual (share, r, Einstein, conservation):')
    for i in order[:8]:
        print(f'    node {i:3d} {100*(E2[i] + U2[i])/tot:5.1f}%  r = {r[i].real:10.3f}{r[i].imag:+9.3f}i  {np.sqrt(E2[i]):.1e}  {np.sqrt(U2[i]):.1e}')
    for k in range(1, 10):
        C = np.array([[abs(v[g.index[(k, n, l)]]) for l in g.ells[k]] for n in range(Nz + 1)]).max(1)
        print(f'  h{k}: largest |c| {C.max():.1e}; last three orders / largest: ' + ' '.join(f'{x/C.max():.1e}' for x in C[-3:]))
print('finished', flush=True)
