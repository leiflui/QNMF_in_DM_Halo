"""(2,2,n) on a Julia halo with METRICS on a complex contour.
usage: cs_julia.py <solution dir> n Nchi beta "theta ..." rm pw "Nz ..." lead wE [exact re im]"""
import sys, time
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
MET = Path(__file__).resolve().parents[1]                  # codes/metrics
sys.path.insert(0, str(MET.parent)); sys.path.insert(0, str(MET)); sys.path.insert(0, str(Path(__file__).parent))
from dmqnm.background import load
from metrics_solver import Grid, prolong
import cs_map as no
from cs_common import julia_complex, newton_eq
import os
for _a in [a for a in sys.argv[1:] if '=' in a and a.split('=')[0].isupper()]:   # NAME=value settings, e.g. RFAR=1e9
    os.environ[_a.split('=')[0]] = _a.split('=', 1)[1]; sys.argv.remove(_a)
sol = load(Path(sys.argv[1]))
if os.environ.get('KSERIES', '0') == '1':      # replace the halo by Kerr written as the same kind of series
    from kseries import make_kerr_series; sol = make_kerr_series(sol, floor=float(os.environ.get('KFLOOR', 1e-14)))
sol = sol; n, Nchi, beta = int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
thetas = [float(q) for q in sys.argv[5].split()]; rm, pw = float(sys.argv[6]), int(sys.argv[7]); Nzs = [int(q) for q in sys.argv[8].split()]
lead, wE = int(sys.argv[9]), float(sys.argv[10]); ex = complex(float(sys.argv[11]), float(sys.argv[12])) if len(sys.argv) > 12 else None
import os
bg = julia_complex(sol, eta=float(os.environ.get('ETA', 1e-6)), rfar=float(os.environ.get('RFAR', 20.0)),
                   noise_tol=float(os.environ['NOISETOL']) if 'NOISETOL' in os.environ else None)
print(f"START_REM={os.environ.get('START_REM', '0')} SHIFT={os.environ.get('SHIFT', '0')} CAP={os.environ.get('CAP', '1')} ISO={os.environ.get('ISO', '1')} NOISETOL={os.environ.get('NOISETOL')} KSERIES={os.environ.get('KSERIES', '0')} FLUID={os.environ.get('FLUID', '1')} fluid mask: eta={os.environ.get('ETA', '1e-6')} rfar={os.environ.get('RFAR', '20')}", flush=True)
tab = np.loadtxt(os.environ['KERRTAB'] if 'KERRTAB' in os.environ else MET/f'kerr_22{n}_reference.txt'); kw = CubicSpline(tab[:, 0], tab[:, 1] + 1j*tab[:, 2])
kappa = bg.b/(2*bg.rp); q = bg.OmH/kappa; chi = q/np.sqrt(1 + q**2); s_ = np.sqrt(1 - chi**2); wref = kappa*2*(1 + s_)/s_*complex(kw(chi))
sector = 'odd' if lead == 5 else 'even'
print(f'{sol.name} n={n} lead={lead} wE={wE} Nchi={Nchi} beta={beta} rm={rm} pw={pw} chi_loc={chi:.5f} rp={bg.rp:.4f} M={bg.M:.4f} wref={wref:.8f} exact={ex}', flush=True)
for th in thetas:
    gp, vp, wp = None, None, None
    for Nz in Nzs:
        FL = os.environ.get('FLUID', '1') != '0'   # FLUID=0: vacuum perturbations on the numerical background
        t0 = time.time(); g = Grid(Nz, Nchi, 2, sector, nfun=9 if FL else 6); g.beta, g.iso, g.theta, g.rm, g.pw = beta, os.environ.get('ISO', '1') == '1', th, rm, pw
        g.shift = (bg.M - 1.0) if os.environ.get('SHIFT', '0') == 'auto' else float(os.environ.get('SHIFT', 0.0))
        D = no.operator(bg, g, fluid=FL); Ds = [d.copy() for d in D]
        z = g.points()[0]; npts = len(z); eu = slice(10*npts, D[0].shape[0])
        for d in Ds: d[eu] *= wE
        v0 = None if vp is None else prolong(vp, gp, g)
        w0 = wref*(1 + complex(os.environ.get('START_REM', '0').replace(' ', ''))) if wp is None else wp   # START_REM: first starting remainder
        w, v, h = newton_eq(*Ds, g, w0, lead=lead, wtol=1e-10, maxit=int(os.environ.get('MAXIT', 15)), v0=v0)
        fv = sum(w**p*(Dp @ v) for p, Dp in enumerate(Ds)); nq = fv.size//npts; F = np.abs(fv).reshape(nq, npts)
        rem = w/wref - 1; err = '' if ex is None else f' err={abs(rem-ex):.2e} ({100*abs(rem-ex)/abs(ex):.2f}%)'
        if getattr(bg, 'noise_log', None): print(f'    noise-masked points: {bg.noise_log[-1][0]} at r = {bg.noise_log[-1][1]}', flush=True)
        print(f'  theta={th} N_z={Nz}: rem={rem.real:+.4e}{rem.imag:+.4e}i{err} its={len(h)} |f|={h[-1][1]:.1e} Einstein {np.sqrt((F[:10]**2).sum()):.1e} Euler {np.sqrt((F[10:]**2).sum()):.1e} t={time.time()-t0:.0f}s', flush=True)
        gp, vp, wp = g, v, w
print('finished', flush=True)
