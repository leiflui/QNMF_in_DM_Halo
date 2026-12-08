"""Checkpoint 4: the (l, m, n) = (2, 2, 0) mode of a spinning black hole inside an Einstein-cluster halo (Fernandes &
Cardoso 2025 library), frozen matter (Chung's delta(R^mu_nu) = 0), convergence in Nz at fixed Nchi.

Units: M_BH = 1 (the library's).  The asymptotic factor carries the total mass M = M_BH + M_halo, so the correction
functions absorb a phase ~ (M - M_BH) w ln(a0/rp) across the halo: expect Nz ~ 40-50.
Reference ("redshifted local Kerr"): if the hole were a Kerr hole of local mass mu and spin chi_loc seen through a
uniform redshift e^Phi, then Omega_H/kappa = chi_loc/sqrt(1 - chi_loc^2), J = chi_loc mu^2, kappa = e^Phi sqrt(1 -
chi_loc^2)/(2 mu (1 + sqrt(1 - chi_loc^2))), and  w_ref = (e^Phi/mu) w_Kerr(chi_loc).  The library's chi = J/M_BH^2 is
NOT chi_loc (M_BH is the Smarr mass, which already carries e^Phi).  w_ref is the Newton guess, and w/w_ref - 1 is the
part of the shift that is not the (M, chi)-degenerate redshift.

usage: python check_halo.py dps Nchi "Nz ..." name-substring
"""
import sys

import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, '..')
from dmqnm.background import library  # noqa: E402
from metrics_solver import Equations, Grid, coefficients, newton, quadratic_operator  # noqa: E402
import numerical_background as nb  # noqa: E402

dps, Nchi = int(sys.argv[1]), int(sys.argv[2])
Nzs = [int(n) for n in sys.argv[3].split()]
sol = [s for s in library() if s.name == sys.argv[4]][0]
tab = np.loadtxt('kerr_220_reference.txt')
kerr_w = CubicSpline(tab[:, 0], tab[:, 1] + 1j*tab[:, 2])
chi, C = sol.qts['chi'], sol.compactness
bg = nb.from_solution(sol)
kappa, J = bg.b/(2*bg.rp), sol.angular_momentum()
q = bg.OmH/kappa
chi_loc = q/np.sqrt(1 + q**2)
s_ = np.sqrt(1 - chi_loc**2)
mu = np.sqrt(J/chi_loc)
ePhi = kappa*2*mu*(1 + s_)/s_
w_ref = ePhi/mu*complex(kerr_w(chi_loc))
print(f'{sol.name}: chi = {chi:.6f}, C = {C:.4f}, M_total = {bg.M:.6f}, rp = {bg.rp:.6f}, kappa = {kappa:.6f}, '
      f'OmH = {bg.OmH:.6f}, J = {J:.6f};  local Kerr: chi_loc = {chi_loc:.6f}, mu = {mu:.6f}, e^Phi = {ePhi:.6f}, '
      f'mu e^Phi = {mu*ePhi:.6f}, A_H check {8*np.pi*mu**2*(1 + s_)/sol.horizon_area() - 1:+.1e};  w_ref = {w_ref:.8f}',
      flush=True)
eqs = Equations()
log = open('halo.txt', 'a')
guess = {1: w_ref, 5: w_ref}
for Nz in Nzs:
    c = coefficients(eqs, bg, Grid(Nz, Nchi, 2, 'even'), dps=dps)
    for sector, lead in (('even', 1), ('odd', 5)):
        g = Grid(Nz, Nchi, 2, sector)
        w, v, hist = newton(*quadratic_operator(eqs, bg, g, coeffs=c), g, guess[lead], lead=lead)
        converged = len(hist) < 30 and abs(w/w_ref - 1) < 0.2
        if converged:
            guess[lead] = w                                   # continue in Nz only from a converged root
        line = (f'{sol.name:42s} Nz={Nz:2d} Nchi={Nchi:2d} {"polar" if lead == 1 else "axial"}  '
                f'w = {w.real:.12f} {w.imag:+.12f}i   w/w_ref - 1 = {w/w_ref - 1:+.6e}   its={len(hist)} '
                f'|f|={hist[-1][1]:.1e}{"" if converged else "  NOT CONVERGED"}')
        print(line, flush=True); log.write(line + '\n'); log.flush()
