"""Data for the explanatory figures (cached to data/tables/*.csv)."""
import csv, sys
import numpy as np
import sympy as sp
import mpmath as mp
sys.path.insert(0, 'scripts')
what = sys.argv[1]

if what == 'trajectory':
    # Static BH + Hernquist Einstein cluster (Cardoso et al. 2022 profile), a0 = 100 M_BH:
    # l = 2 axial QNM in M_BH (Smarr) units as the halo mass grows, with and without a cutoff at 4M.
    from axial_qnm_static import Background, qnm, Rs
    a0 = 100
    hern = (Rs - 2)**2/(a0 + Rs)**2
    prof = {'no cutoff': (hern, None), 'cut at 4M': (hern*(1 - 4/Rs)**8, 4.0)}
    w_s = 0.3736716844 - 0.0889623157j
    with open('data/tables/qnm_trajectory.csv', 'w', newline='') as fh:
        wr = csv.writer(fh); wr.writerow(['profile', 'Mh', 'C', 'MBH', 'wR_MBH', 'wI_MBH', 'N'])
        for name, (G, rc) in prof.items():
            for Mh in [0, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
                bg = Background(G, Mh, piecewise_zero_below=rc) if Mh else Background(sp.Integer(0), 0)
                w = qnm(bg, 2, 110, w_s/bg.MBH)*bg.MBH
                Mhalo = bg.Mtot - bg.MBH            # both in m_H units
                wr.writerow([name, Mh, Mhalo/bg.MBH/(a0/bg.MBH), bg.MBH, w.real, w.imag, 110]); fh.flush()
                print(name, Mh, w, flush=True)

elif what == 'scaling':
    # Exact static law (Fernandes profile, semi-analytic): uniform and mass-independent parts per unit C.
    from static_semianalytic import linear_response, solution
    with open('data/tables/static_scaling.csv', 'w', newline='') as fh:
        wr = csv.writer(fh); wr.writerow(['a0_over_MBH', 'dlnOmega_dC', 'dlnratio_dC'])
        for a in [100, 150, 200, 300, 400, 700, 1000, 2000, 5000, 1e4, 3e4, 1e5, 1e6]:
            lr = linear_response(a); a0n = float(mp.mpf(a)/solution(0, a)['MBH'])
            wr.writerow([a0n, float(lr['dlnOmega']), float(lr['dlnratio'])]); fh.flush()
            print(a0n, float(lr['dlnOmega']), float(lr['dlnratio']), flush=True)
