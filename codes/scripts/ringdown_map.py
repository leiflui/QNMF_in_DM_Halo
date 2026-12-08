"""Ringdown prediction for every Fernandes & Cardoso library solution (15 Oct 2026; step 1 of the halo-QNM plan).

Near the hole each solution is a Kerr hole of local mass mu and spin chi_loc, seen through the halo's redshift e^Phi.
All three are read off the horizon:
  chi_loc   from  Omega_H / kappa = chi / sqrt(1 - chi^2)            (Kerr)
  mu        from  A_H = 8 pi mu^2 (1 + sqrt(1 - chi_loc^2))           (Kerr; A_H is not redshifted)
  e^Phi     from  kappa = e^Phi kappa_Kerr(mu, chi_loc)               (kappa is measured in asymptotic time)
The ringdown is then
  omega_lmn M_BH = (e^Phi M_BH / mu) w_lmn(chi_loc),   w_lmn = Kerr QNM of unit mass (qnm package, Leaver),
and a Kerr fit to it returns M_rd = mu / e^Phi and chi_rd = chi_loc.

Validity of the map (not of the remainder, which needs METRICS with a matter closure):
  * light rings: lrqts.dat is reproduced to 0.04-0.16% (columns lr_co_res, lr_cn_res);
  * the static axial and polar l = 2 QNM of the independent static metric (metrics/fernandes_validation.py static);
  * O(chi): Hartle-Thorne with the matter response gives dw/dchi_BH = 0.0863707 + 0.0012757i against the map's
    e^{4 psi_H} x 0.12577 = 0.086393 + 0.001371i (Documentation/metrics_solver.md section 13).
Internal consistency of the Kerr reading of the horizon (columns):
  mu_spread    mu from J (J = chi_loc mu^2) relative to mu from A_H, minus 1
  smarr_check  e^Phi mu / M_BH - 1  (exact for a redshifted Kerr horizon)
  OmH_spread   |Omega_H(pi/2) / Omega_H(pi/6) - 1|  (rigidity of the horizon; three old Nx = 100 runs fail it)
  err_dM, err_dk  the library's error.dat estimates (NaN where there is none)
  quality      'good', or 'suspect' if err_dk > 1e-3, |mu_spread| > 1.5e-3, OmH_spread > 1e-6 or a light-ring
               residual > 0.3%.  The a0 = 394-677 'new' solutions (Nx = 100, err_dk ~ 1e-2) and the a0 = 1055 Nx = 100
               run are suspect: too coarse for diffuse halos, as Fernandes & Cardoso note.
Also the Kerr ringdown at the bare (M_BH, chi_BH = J/M_BH^2), the comparison Fernandes & Cardoso's Table I makes, and
dw_lmn = omega_lmn / omega_lmn^Kerr(M_BH, chi_BH) - 1, per part (NaN when chi_BH >= 1).
Units: M_BH = 1 (the hole's Smarr mass), as the library.
Sources (main project, read only): Data/Galactic Solutions (all but ConvergenceTest; duplicates kept once, highest
Nx) and solver/runs_lib_nx260.  Output: notebook_data/ringdown_map.csv in this worktree.
Run with ~/anaconda3/envs/pulsar_plunge/bin/python (it has qnm).   usage: python scripts/ringdown_map.py"""
import csv
import os
import re
import sys
from pathlib import Path

import numpy as np
import qnm

CODES = Path(__file__).resolve().parents[1]
REPO = CODES.parent
sys.path.insert(0, str(CODES))
from dmqnm.background import load  # noqa: E402

LIB = Path(os.environ.get('DMQNM_DATA', REPO/'data'/'Galactic Solutions'))
EXTRA = [REPO/'data'/'backgrounds'/'runs_lib_nx260']
OUT = REPO/'data'/'tables'/'ringdown_map.csv'
MODES = ((2, 2, 0), (2, 2, 1), (3, 3, 0))
NAME = re.compile(r'j=([-\d.]+), Mh=([-\d.]+), a0=([\d.]+), Nx=(\d+), Ny=(\d+)')
_cache = {m: qnm.modes_cache(s=-2, l=m[0], m=m[1], n=m[2]) for m in MODES}


def kerr_w(mode, chi):
    """Kerr QNM of unit mass, e^{-i w t}."""
    return _cache[mode](a=float(chi))[0]


def kerr_kappa(M, chi):
    s = np.sqrt(1 - chi**2)
    return s/(2*M*(1 + s))


def kerr_lr(M, chi):
    """Equatorial light-ring angular frequencies of Kerr (co, counter), |Omega| = sqrt(M)/(r^1.5 +- chi M^1.5)."""
    out = []
    for s in (+1, -1):
        r = 2*M*(1 + np.cos(2/3*np.arccos(-s*chi)))
        out.append(np.sqrt(M)/(r**1.5 + s*chi*M**1.5))
    return out


def solutions():
    """One directory per distinct (j, Mh, a0): the highest (Nx, Ny)."""
    found = {}
    dirs = [q.parent for q in LIB.rglob('qts.dat') if 'ConvergenceTest' not in str(q)]
    for base in EXTRA:
        dirs += [q.parent for q in base.rglob('qts.dat')]
    for d in dirs:
        m = NAME.search(d.name)
        if not m:
            continue
        j, Mh, a0, Nx, Ny = float(m[1]), float(m[2]), float(m[3]), int(m[4]), int(m[5])
        key = (round(j, 3), round(Mh, 3), round(a0, 3))
        if key not in found or (Nx, Ny) > found[key][0]:
            found[key] = ((Nx, Ny), d)
    return [d for _, d in sorted(found.values(), key=lambda x: str(x[1]))]


def source(d):
    if 'runs_lib_nx260' in str(d):
        return 'nx260'
    tag = d.name.split('j=')[0].strip()
    parent = d.parent.name
    return '/'.join(t for t in (parent if parent != 'Galactic Solutions' else '', tag) if t) or 'library'


def row(d):
    s = load(d)
    M = s.smarr_bh_mass()
    J = s.angular_momentum()
    chi = J/M**2
    kap, OmH, A = s.kappa(), s.horizon_omega(), s.horizon_area()
    x = OmH/kap
    chil = x/np.sqrt(1 + x**2)
    sq = np.sqrt(1 - chil**2)
    mu = np.sqrt(A/(8*np.pi*(1 + sq)))
    ePhi = kap/kerr_kappa(mu, chil)
    mu_J = np.sqrt(J/chil) if chil > 1e-6 else np.nan
    om_spread = abs(OmH/s.horizon_omega(np.pi/6) - 1) if abs(OmH) > 1e-12 else 0.0
    err = [float(t) for t in (d/'error.dat').read_text().replace(',', ' ').split()] if (d/'error.dat').exists() else []
    err_dM, err_dk = (err[2], err[3]) if len(err) >= 4 else (np.nan, np.nan)
    m = NAME.search(d.name)
    r = dict(source=source(d), dir=d.name, Nx=int(m[4]), Ny=int(m[5]),
             M_halo=s.qts['Mhalo']/M, a0=s.qts['a0']/M, M_ADM=s.adm_mass()/M,
             chi_BH=chi, chi_loc=chil, e_Phi=ePhi, mu=mu/M, M_rd=mu/ePhi/M, chi_rd=chil,
             mu_spread=(mu_J/mu - 1) if np.isfinite(mu_J) else np.nan, smarr_check=ePhi*mu/M - 1,
             OmH_spread=om_spread, err_dM=err_dM, err_dk=err_dk)
    for mode in MODES:
        tag = ''.join(map(str, mode))
        w = (ePhi*M/mu)*kerr_w(mode, chil)
        r[f'w{tag}_re'], r[f'w{tag}_im'] = w.real, w.imag
        if chi < 1:
            wk = kerr_w(mode, chi)                          # bare Kerr of mass M_BH = 1
            r[f'w{tag}_bare_re'], r[f'w{tag}_bare_im'] = wk.real, wk.imag
            r[f'dw{tag}_re'], r[f'dw{tag}_im'] = w.real/wk.real - 1, w.imag/wk.imag - 1
        else:
            r[f'w{tag}_bare_re'] = r[f'w{tag}_bare_im'] = r[f'dw{tag}_re'] = r[f'dw{tag}_im'] = np.nan
    lr = s.lr
    if lr is not None and chi < 1 and len(lr) >= 4:
        Wco, Wcn = kerr_lr(M, chi)
        pco, pcn = [ePhi*w for w in kerr_lr(mu, chil)]
        r['lr_co_dev'], r['lr_cn_dev'] = lr[1], lr[3]                          # Fernandes & Cardoso Table I convention
        r['lr_co_res'], r['lr_cn_res'] = (1 + lr[1])*Wco/pco - 1, (1 + lr[3])*Wcn/pcn - 1
    else:
        r['lr_co_dev'] = r['lr_cn_dev'] = r['lr_co_res'] = r['lr_cn_res'] = np.nan
    bad = (np.nan_to_num(err_dk) > 1e-3 or abs(np.nan_to_num(r['mu_spread'])) > 1.5e-3 or om_spread > 1e-6
           or max(abs(np.nan_to_num(r['lr_co_res'])), abs(np.nan_to_num(r['lr_cn_res']))) > 3e-3)
    r['quality'] = 'suspect' if bad else 'good'
    return r


def main():
    rows = []
    for d in solutions():
        try:
            rows.append(row(d))
        except Exception as e:                              # report and skip unreadable solutions
            print(f'skipped {d.name}: {type(e).__name__} {e}')
    rows.sort(key=lambda r: (r['M_halo'] < 1e-3, round(r['a0']), r['chi_BH']))
    with open(OUT, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f'{len(rows)} solutions ({sum(r["quality"] == "good" for r in rows)} good) -> {OUT}')
    print(f"{'source':>14} {'Mh':>6} {'a0':>6} {'chi_BH':>6} {'chi_loc':>7} {'e^Phi':>6} {'M_rd':>6} | "
          f"{'w220 (map)':>20} {'dw220 vs bare Kerr':>18} | {'lr res co, cn [%]':>18} {'mu_spread':>9}")
    for r in rows:
        print(f"{r['source'][-14:]:>14} {r['M_halo']:6.2f} {r['a0']:6.0f} {r['chi_BH']:6.3f} {r['chi_loc']:7.4f} "
              f"{r['e_Phi']:6.4f} {r['M_rd']:6.3f} | {r['w220_re']:9.5f}{r['w220_im']:+9.5f}i "
              f"{100*r['dw220_re']:+7.2f}%,{100*r['dw220_im']:+6.2f}% | "
              f"{100*r['lr_co_res']:+7.3f}, {100*r['lr_cn_res']:+6.3f} {r['mu_spread']:+9.1e} {r['quality']}")


if __name__ == '__main__':
    main()
