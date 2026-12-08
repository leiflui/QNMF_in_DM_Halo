"""Post-process the eikonal scaling scans into an observable: the Kerr-consistency residual.

A single mode (omega_R, omega_I) can always be fitted by some Kerr (M, chi), so a halo is only
detectable as an inconsistency between modes.  In the eikonal limit the l = m (prograde) mode is
fixed by (Omega_pro, lambda_pro) and the l = -m (retrograde) mode by (Omega_ret, lambda_ret).  We
infer (dlnM, dchi) from the prograde pair and report the mismatch of the retrograde pair, per unit
compactness C = M_halo/a0:

    d(lnOmega, lnlambda)_branch/dC = -dlnM/dC * (1, 1) + dchi/dC * k_branch,   k = d(lnOmega, lnlambda)/dchi |Kerr

Input rows are already at fixed (M_BH, chi_BH): scaling_study.jl removes the spin drift.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import mpmath as mp

mp.mp.dps = 40
RES = Path(__file__).resolve().parents[1]/'solver'/'results'


def kerr_eikonal(chi, s):
    """Kerr (M = 1) equatorial light ring in closed form; s = +1 prograde, -1 retrograde -> (|Omega|, lambda).

    r = 2[1 + cos(2/3 arccos(-s chi))],  Omega = s/(r^3/2 + s chi),  b = L/E from the metric,
    N'' = 2 + 4 (b - a)^2 / r^3 (exact for Boyer-Lindquist Kerr), lambda^2 = N''/(2 D g_rr tdot^2).
    """
    a = mp.mpf(chi)
    r = 2*(1 + mp.cos(mp.mpf(2)/3*mp.acos(-s*a)))
    tt, tp, pp, rr = -(1 - 2/r), -2*a/r, r**2 + a**2 + 2*a**2/r, r**2/(r**2 - 2*r + a**2)
    Om = s/(r**mp.mpf(1.5) + s*a)
    b = -(tp + Om*pp)/(tt + Om*tp)
    D = tp**2 - tt*pp
    tdot = (pp + b*tp)/D
    Npp = 2 + 4*(b - a)**2/r**3
    return abs(Om), mp.sqrt(Npp/(2*D*rr*tdot**2))


def kerr_k(chi, s):
    """d(ln|Omega|, ln lambda)/dchi for Kerr at spin chi, branch s."""
    return tuple(mp.diff(lambda c: mp.log(kerr_eikonal(c, s)[i]), mp.mpf(chi)) for i in (0, 1))


def residual(a_p, b_p, a_r, b_r, chi):
    """Kerr-consistency residual (retrograde mismatch per unit C) after fitting (M, chi) to the prograde mode."""
    k1, k2 = kerr_k(chi, +1)
    k3, k4 = kerr_k(chi, -1)
    dchi = (a_p - b_p)/(k1 - k2)            # from  -dlnM + k1 dchi = a_p,  -dlnM + k2 dchi = b_p
    dlnM = k1*dchi - a_p
    return float(a_r - (-dlnM + k3*dchi)), float(b_r - (-dlnM + k4*dchi)), float(dchi), float(dlnM)


def load(path):
    rows = defaultdict(dict)            # (chi_in, a0) -> {(Nx, Ny, branch): row}
    if not path.exists():
        return rows
    for r in csv.DictReader(open(path)):
        rows[(float(r['chi_in']), round(float(r['a0']), 3))][(int(r['Nx']), int(r['Ny']), r['branch'])] = r
    return rows


def best_two(d, branch):
    keys = sorted((k for k in d if k[2] == branch), key=lambda k: (k[0]*k[1]))
    return [d[k] for k in keys[-2:]]


def main():
    # sanity: Schwarzschild eikonal
    Om, lam = kerr_eikonal(0, +1)
    assert abs(abs(Om) - 1/mp.sqrt(27)) < 1e-30 and abs(lam - 1/mp.sqrt(27)) < 1e-30, (Om, lam)

    out = []
    for fn in sys.argv[1:] or ['static_scan.csv', 'spin_scan_Nx150_Ny4.csv']:
        for (chi, a0), d in sorted(load(RES/fn).items()):
            pro = best_two(d, 'pro')
            ret = best_two(d, 'ret') if chi > 0 else pro     # static: the two light rings coincide
            if not pro:
                continue
            p, q = pro[-1], ret[-1]
            a_p, b_p = float(p['dlnOmega_dC']), float(p['dlnlambda_dC'])
            a_r, b_r = float(q['dlnOmega_dC']), float(q['dlnlambda_dC'])
            resO, resL, dchi, dlnM = residual(a_p, b_p, a_r, b_r, chi)
            conv = (abs(float(pro[-1]['dlnratio_dC'])/float(pro[-2]['dlnratio_dC']) - 1)
                    if len(pro) == 2 else float('nan'))
            out.append((chi, a0, int(p['Nx']), int(p['Ny']), a_p, float(p['dlnratio_dC']), resO, resL, dchi, dlnM, conv))

    print(f"{'chi':>5} {'a0':>7} {'Nx':>4} {'Ny':>3} | {'dlnOmega/dC':>12} {'dln(l/O)/dC':>13} | "
          f"{'resid Omega_ret':>15} {'resid lam_ret':>14} {'x a0':>9} | {'dchi_fit/dC':>11} {'dlnM_fit/dC':>11} | conv")
    for chi, a0, Nx, Ny, aO, rat, rO, rL, dc, dm, conv in out:
        print(f"{chi:5.2f} {a0:7.0f} {Nx:4d} {Ny:3d} | {aO:+12.5f} {rat:+13.5e} | {rO:+15.5e} {rL:+14.5e} "
              f"{max(abs(rO), abs(rL))*a0:9.4f} | {dc:+11.4e} {dm:+11.4e} | {conv:.1e}")


if __name__ == '__main__':
    main()
