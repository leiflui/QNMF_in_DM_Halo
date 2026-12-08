"""Combine ringdown posteriors with electromagnetic information on the hole (30 Oct 2026): what an independent spin or mass
adds to the ringdown's precise but local hole.
The ringdown measures the local, redshifted Kerr hole.  With Lambda = e^{2 Phi} the square of the redshift factor of the
halo's potential at the hole, M_rd = M_BH/Lambda and chi_loc = chi_BH Lambda (to 1e-3 along our ladders), and Lambda ~ 1 - 2C
for Fernandes' profile (data/tables/local_hole_track_chi08.csv gives the exact relation, used to convert Lambda to C).
(A) Ringdown + X-ray reflection, for the Fig. 1(b) halo (true chi_BH = 0.872, C = 0.101; the ringdown sees chi_loc = 0.714).
    The X-ray spin posteriors of the masquerade paper at inclinations 10, 50 and 80 degrees (data/tables/joint_rd_xray.csv,
    split normal through the 16/50/84 percentiles, restricted to
    0 < chi < 0.998 by rejection) are taken naively as measurements of the true spin chi_BH, and
    Lambda = chi_loc/chi_X is formed with chi_loc from the ringdown posterior (XR_{CE,LISA}_kerr).  For comparison, an
    idealised probe that measures chi_BH without bias, with sigma = 0.01, 0.03 and 0.1.
(B) Sgr A* plunges (SGRA_{BH10,IMBH}_{kerr,halo}; nothing at the light ring, so the truth is Lambda = 1, eps = 0).  The ringdown
    mass is compared with a dynamical mass from stellar orbits, Gaussian with a relative error of 0.3% (GRAVITY-like; the
    mass from S2's orbit is known to about this level), Lambda = M_dyn/M_rd, and the 95% upper limits on 1 - Lambda, on C
    (with the physical prior Lambda <= 1) and on eps (from the halo fits).
Monte Carlo with flat priors on the two spins (A) or masses (B).  Writes data/pe/combine_em.json and prints a summary.
usage: python codes/pe/combine_em.py [--data DIR]"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

REPO = Path(__file__).resolve().parents[2]
a = sys.argv[1:]
DATA = Path(a[a.index('--data') + 1]) if '--data' in a else REPO/'data'/'pe'
rng = np.random.default_rng(20261030)
N = 400_000
M_DYN_REL = 0.003


def track():
    t = np.genfromtxt(REPO/'data'/'tables'/'local_hole_track_chi08.csv', delimiter=',', names=True)
    lam, C = t['chi_loc']/t['chi_BH'], t['C']
    o = np.argsort(lam)
    lam, C = lam[o], C[o]
    slope = (C[0] - C[1])/(lam[1] - lam[0])          # extrapolation below the heaviest halo, linear in 1 - Lambda

    def C_of(L):
        L = np.asarray(L, float)
        out = np.interp(L, lam, C)
        lo = L < lam[0]
        out[lo] = C[0] + slope*(lam[0] - L[lo])
        out[L >= 1] = 0.0
        return out
    return C_of


def split_normal(p16, p50, p84, n):
    u = rng.random(n)
    lo, hi = p50 - p16, p84 - p50
    z = np.abs(rng.standard_normal(n))
    x = np.where(u < lo/(lo + hi), p50 - lo*z, p50 + hi*z)
    return x


def physical_spin(draw, n):
    """n samples of draw(m) restricted to 0 < chi < 0.998 by rejection (clipping would pile the tails up at the bounds)."""
    out = np.empty(0)
    while out.size < n:
        x = draw(2*n)
        out = np.concatenate([out, x[(x > 0) & (x < 0.998)]])
    return out[:n]


def q(x, ps=(5, 50, 95)):
    return [float(np.percentile(x, p)) for p in ps]


def sig_from_p(p_null):
    """One-sided Gaussian-equivalent significance of Lambda < 1 (negative when the data prefer Lambda > 1, which no halo
    can produce).  With no Monte Carlo sample at Lambda >= 1 it is only a lower bound set by the sample size: returns
    (value, is_lower_bound)."""
    if p_null <= 0:
        return float(norm.isf(1.0/N)), True
    return float(norm.isf(p_null)), False


def lam_summary(lam, C_of, truth=None):
    phys = lam <= 1
    sig, lower = sig_from_p(float(np.mean(~phys)))
    out = dict(Lambda=q(lam), P_Lambda_ge_1=float(np.mean(~phys)), significance=sig, significance_is_lower_bound=lower,
               C_if_physical=q(C_of(lam[phys])) if phys.any() else None, frac_physical=float(np.mean(phys)))
    if truth:
        out['truth'] = truth
    return out


def part_A(C_of):
    rows = {r['case']: r for r in csv.DictReader(open(REPO/'data'/'tables'/'joint_rd_xray.csv'))}
    xr = {10: rows['j0872_i10'], 50: rows['j0872'], 80: rows['j0872_i80']}
    chi_true = float(rows['j0872']['J_over_MBH2'])
    res = {}
    for src in ('CE', 'LISA'):
        f = DATA/f'XR_{src}_kerr_posterior.npz'
        if not f.exists():
            continue
        chil = rng.choice(np.load(f)['chi'], N)
        truth = dict(Lambda=0.7142329912973794/chi_true, C=0.10104)
        for inc, r in xr.items():
            cx = physical_spin(lambda m: split_normal(float(r['xray_p16']), float(r['xray_median']), float(r['xray_p84']), m), N)
            res[f'{src}_xray_i{inc}'] = dict(xray_spin=[float(r['xray_p16']), float(r['xray_median']), float(r['xray_p84'])],
                                             **lam_summary(chil/cx, C_of, truth))
        for s in (0.01, 0.03, 0.1):
            cx = physical_spin(lambda m: chi_true + s*rng.standard_normal(m), N)
            res[f'{src}_clean_sigma{s}'] = lam_summary(chil/cx, C_of, truth)
    return res


def part_B(C_of):
    res = {}
    for src in ('BH10', 'IMBH'):
        fk, fh = DATA/f'SGRA_{src}_kerr_posterior.npz', DATA/f'SGRA_{src}_halo_summary.json'
        if not fk.exists():
            continue
        mrd = rng.choice(np.load(fk)['M_over_MBH'], N)          # M_rd / M_BH (truth 1)
        lam = (1 + M_DYN_REL*rng.standard_normal(N))/mrd
        phys = lam[lam <= 1]
        out = dict(M_rd_over_MBH=q(mrd), Lambda=q(lam), one_minus_Lambda_95=float(np.percentile(1 - phys, 95)),
                   C_95=float(np.percentile(C_of(phys), 95)), M_dyn_rel_error=M_DYN_REL)
        if fh.exists():
            out['eps_95'] = json.loads(fh.read_text())['eps_upper_95']
        res[f'SGRA_{src}'] = out
    return res


if __name__ == '__main__':
    C_of = track()
    out = dict(A_ringdown_plus_xray=part_A(C_of), B_sgra_plunge=part_B(C_of), notes=__doc__)
    (DATA/'combine_em.json').write_text(json.dumps(out, indent=1))
    for k, v in out['A_ringdown_plus_xray'].items():
        C = v['C_if_physical']
        print(f"{k:24s} Lambda = {v['Lambda'][1]:.3f} [{v['Lambda'][0]:.3f}, {v['Lambda'][2]:.3f}]  "
              f"P(Lambda>=1) = {v['P_Lambda_ge_1']:.2e} ({'>' if v['significance_is_lower_bound'] else ''}{v['significance']:.1f} sigma)  "
              + (f"C = {C[1]:.3f} [{C[0]:.3f}, {C[2]:.3f}]" if C else '') + f"   (truth Lambda 0.819, C 0.101)")
    for k, v in out['B_sgra_plunge'].items():
        print(f"{k:10s} M_rd/M_BH = {v['M_rd_over_MBH'][1]:.7f}  Lambda 90% [{v['Lambda'][0]:.5f}, {v['Lambda'][2]:.5f}]  "
              f"95% limits: 1-Lambda < {v['one_minus_Lambda_95']:.1e}, C < {v['C_95']:.1e}, eps < {v.get('eps_95', float('nan')):.1e}")
    print(f'wrote {DATA/"combine_em.json"}')
