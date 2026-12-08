"""The local Kerr hole along a fixed-spin ladder (29 Oct 2026), for Fig. 4(a): as the halo grows at fixed chi_BH, the
hole the ringdown sees, with chi_loc from Omega_H/kappa = chi/sqrt(1 - chi^2), mu from J = mu^2 chi_loc, e^Phi from
kappa = e^Phi kappa_Kerr(mu, chi_loc), and the redshifted Kerr mass M_rd = mu/e^Phi, all in units of the Smarr mass M_BH.
Writes data/tables/local_hole_track_<tag>.csv with columns C, chi_BH, chi_loc, M_rd_over_MBH.
Run with ~/anaconda3/envs/pulsar_plunge/bin/python.   usage: python codes/scripts/local_hole_track.py [ladder] [tag]
(default ladder_undep_chi0.80, tag chi08)"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/'codes'))
from dmqnm.background import load  # noqa: E402

ladder = sys.argv[1] if len(sys.argv) > 1 else 'ladder_undep_chi0.80'
tag = sys.argv[2] if len(sys.argv) > 2 else 'chi08'
rows = []
for d in sorted((REPO/'data'/'backgrounds'/ladder).iterdir()):
    sol = load(d)
    M, J, k, Om = sol.smarr_bh_mass(), sol.angular_momentum(), sol.kappa(), sol.horizon_omega()
    q = Om/k
    chil = q/np.sqrt(1 + q*q)
    mu = np.sqrt(J/chil)/M
    s = np.sqrt(1 - chil**2)
    ePhi = (k*M)/(s/(2*mu*(1 + s)))
    rows.append(((sol.qts['Mhalo']/M)/(sol.qts['a0']/M), J/M**2, chil, mu/ePhi))
rows.sort()
out = REPO/'data'/'tables'/f'local_hole_track_{tag}.csv'
np.savetxt(out, rows, delimiter=',', header='C,chi_BH,chi_loc,M_rd_over_MBH', comments='')
print(f'{len(rows)} halos -> {out}')
