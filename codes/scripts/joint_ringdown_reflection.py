"""Joint ringdown + X-ray reflection test of a dark-matter halo (15 Oct 2026; step 2 of the halo-QNM plan).

For each spacetime and inclination of the X-ray reflection study (Lui, Zhang & Torres-Orjuela 2026, the "Dark Matter
Masquerade" paper), compare the spin each probe would infer if it assumed Kerr:
  X-ray     the posterior samples of the relline fits in the observer-standard prescription (z = 0, LineE = 6.4 keV,
            inner edge in ISCO units, Rout free, q1 = q2, spin over the full relline range; NICER + NuSTAR 20 ks):
            Completed/X_Ray_Reflection_in_DM_Halo/fe_line_fake_trials_bundle_20261013/runs/posterior_reported
  ringdown  the spin chi_rd = chi_loc = e^{2 Phi} J/M_BH^2 that a Kerr fit to the ringdown returns
            (notebook_data/ringdown_map.csv; good to 0.1-0.2% at these compactnesses), measured with
            sigma_chi = K(chi)/rho from a two-tone Kerr Fisher (forecast/ringdown_fisher.py; K is detector-independent
            to 2% for an in-band ringdown).  Both tone pairs are given: 220+221 (A221/A220 = 1, equal masses) and
            220+330 (A33/A22 = 0.2, unequal masses).
Tension: Delta = a_X - chi_obs with chi_obs ~ N(chi_rd, sigma_chi); p = 2 min(P(Delta < 0), P(Delta > 0)) over the
20000 X-ray samples x Gaussian draws, converted to an equivalent two-sided Gaussian significance (capped where p < 1e-5).
Output: notebook_data/joint_rd_xray.csv.   Run with ~/anaconda3/envs/pulsar_plunge/bin/python.
usage: python scripts/joint_ringdown_reflection.py"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ringdown_fisher as R  # noqa: E402

XRAY = Path(os.environ.get('XRAY_RUNS', REPO/'data'/'xray_runs'))     # X-ray reflection posteriors, not included here
POST = XRAY/'posterior_reported'
MAP = REPO/'data'/'tables'/'ringdown_map.csv'
OUT = REPO/'data'/'tables'/'joint_rd_xray.csv'
RHOS = (30, 100, 1000)
PAIRS = {'221': (((2, 2, 0), (2, 2, 1)), 1.0), '330': (((2, 2, 0), (3, 3, 0)), 0.2)}
rng = np.random.default_rng(1)


def halo_params(case):
    """(M_halo, a0) of the spacetime behind an X-ray case, from the fit metadata."""
    base = case.split('_i')[0]
    for f in sorted(XRAY.glob(f'*/{base}*.json')):
        inj = json.load(open(f)).get('injected', {})
        if 'halo_mass' in inj:
            return inj['halo_mass'], inj['a0']
    raise LookupError(case)


def k_chi(chi, pair):
    """sigma_chi x rho of a two-tone Kerr ringdown at spin chi (in-band, rho = 100 then rescaled)."""
    modes, ratio = PAIRS[pair]
    m = R.RingdownModel(list(modes))
    F, _ = R.fisher(m, [np.log(60.0), chi, 0.0, 0.0, np.log(ratio), 1.0], 'O4', 100.0)
    return 100*R.sigma(F, m.names)[0]['chi']


def tension(a_x, chi_rd, sig):
    d = a_x[:, None] - (chi_rd + sig*rng.standard_normal((1, 50 if sig > 0 else 1)))
    lo = np.mean(d < 0)
    p = 2*min(lo, 1 - lo)
    return float(norm.isf(max(p, 1e-5)/2)), p < 1e-5


def main():
    rows_map = list(csv.DictReader(open(MAP)))
    out = []
    for f in sorted(POST.glob('*_posterior.npz')):
        case = f.name.replace('_posterior.npz', '')
        d = np.load(f)
        j, inc = float(d['injected_spin']), float(d['injected_incl'])
        Mh, a0 = halo_params(case)
        cand = [r for r in rows_map if abs(float(r['chi_BH']) - j) < 2e-3 and abs(float(r['M_halo']) - Mh) < 0.05
                and abs(float(r['a0']) - a0) < 0.5]
        if not cand:
            print('no library match for', case, j, Mh, a0)
            continue
        r = max(cand, key=lambda r: int(r['Nx']))
        chi_rd, M_rd = float(r['chi_rd']), float(r['M_rd'])
        a_x = np.asarray(d['a'], float)
        row = dict(case=case, J_over_MBH2=j, incl=inc, M_halo=Mh, a0=a0, quality=r['quality'],
                   chi_ringdown=chi_rd, M_ringdown=M_rd,
                   xray_median=float(np.median(a_x)), xray_p16=float(np.percentile(a_x, 16)),
                   xray_p84=float(np.percentile(a_x, 84)), xray_p2_5=float(np.percentile(a_x, 2.5)),
                   xray_p97_5=float(np.percentile(a_x, 97.5)))
        row['tension_noiseless'], row['capped_noiseless'] = tension(a_x, chi_rd, 0.0)
        for pair in PAIRS:
            k = k_chi(chi_rd, pair)
            row[f'K_{pair}'] = k
            for rho in RHOS:
                row[f'tension_{pair}_rho{rho}'], row[f'capped_{pair}_rho{rho}'] = tension(a_x, chi_rd, k/rho)
        out.append(row)
    with open(OUT, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    print(f'{len(out)} configurations -> {OUT}')
    print(f"{'case':>10} {'J/M^2':>6} {'i':>3} | {'X-ray a (16-84%)':>24} | {'ringdown chi, M/M_BH':>20} | "
          f"{'tension [sigma]: noiseless, 221 rho 30/100/1000, 330 rho 30/100/1000':>60}")
    for r in out:
        t = lambda key: f"{r[key]:.1f}{'+' if r[key.replace('tension', 'capped')] else ''}"
        print(f"{r['case']:>10} {r['J_over_MBH2']:6.3f} {r['incl']:3.0f} | {r['xray_median']:+.3f} [{r['xray_p16']:+.3f},{r['xray_p84']:+.3f}] | "
              f"{r['chi_ringdown']:8.3f}, {r['M_ringdown']:6.3f}   | {t('tension_noiseless'):>5} | "
              + ' '.join(f"{t(f'tension_221_rho{x}'):>5}" for x in RHOS) + ' | '
              + ' '.join(f"{t(f'tension_330_rho{x}'):>5}" for x in RHOS))


if __name__ == '__main__':
    main()
