"""Fitting formula for the (2,2,0) mode of a black hole in Fernandes' halo (3 Nov 2026), in the spirit of the scalar
paper's fit (polynomials in t = 1 - sqrt(1 - chi), degrees chosen by held-out error):

    M_BH omega_220 = L_M omega_Kerr(L_chi chi_BH) [1 + eps G(t, C)],     t = 1 - sqrt(1 - chi_BH),
    C = M_halo/a0,  eps = M_halo M_BH/a0^2,
    G = sum_m C^m sum_{n<=N_m} g_nm t^n + (100 M_BH/a0 - 1) sum_{n<=N_A} h_n t^n   (complex, axial- and polar-led separately),
    ln L_M = -2 C + (real terms of LM_FORMS),   ln L_chi = ln L_M + (real terms of LC_TERMS).

L_M = M_BH/M_rd and L_chi = chi_loc/chi_BH are the redshift and the spin renormalisation of the local Kerr hole, known
from the background alone (kappa, Omega_H, J).  eps G is the remainder omega/omega_ref - 1, the part a ringdown can see.
A single polynomial in (t, C) for the total shift cannot carry the remainder, which is ~ 1e-2 of it.  Errors in L are
degenerate with the mass and spin of the hole, so L is fitted to 2e-4 and G to its numerical errors.

The form of L comes from the data.  As C -> 0 at a0 ~ 100, ln L_M + 2 C = x(t) eps with x = 8.8 - 49.8 t^2 to within 0.5
between chi = 0.1 and 0.9.  The next term is y(t) C^2 with y = 0.26 + 2.0 t^2.  At fixed spin x runs with the logarithm of
a0 (the integral of m_halo M_BH/r^3 between M_BH and a0), which is what the a0 = 60-92 ladders pin down.

Data.  L: every ladder step with a0 <= 200 M_BH and C >= 5e-4.  G: METRICS logs written by metrics/diag_weight.py at
w_E = 0.01 and the finest N_z, with chi_BH <= CHI_MAX_G, C >= C_MIN_G, numerical error <= REL_MAX of the remainder and
a0 <= 200 M_BH.  The a0 = 300 ladders are not resolved at N_x = 200 (solver errors up to 1e-4 and METRICS remainders
below the noise) and are used only as a check.  G is fitted by least squares with sigma^2 = err^2 + (FLOOR |G|)^2, err^2
the sum of the squared changes with w_E and N_z.

Exact anchors.  At chi_BH = 0 the axial-led G and its spin slope dG/dchi_BH are known exactly from the Hartle-Thorne
master equation on Fernandes' static halo (codes/scripts/halo_220_static_anchors.py, 30 halos with C = 0.005-0.1 and
a0 = 60-200 M_BH).  They enter the axial-led least squares as rows G(0) = G0 and dG/dt(0) = 2 dG/dchi with sigma = SIG_V |G0|
and SIG_S |dG/dt|.  At fixed C they are linear in 1/a0, not in ln a0, which fixes the scale variable 100 M_BH/a0 - 1.
No polar-led anchors exist.

Degrees.  L: the first of the nested LM_FORMS whose error is <= L_TARGET everywhere.  G: one form for both sectors, among
those with reduced chi^2 < 1 in both (anchors included), the one whose worst held-out error (one spin left out, one
a0 = 60-95 ladder left out, the BLIND spins) is smallest.

Tests, in the report.  Leave-one-spin-out for L and G; for G, each a0 = 60-95 ladder left out in turn; the spins in BLIND
(chi = 0.3, 0.5) are fitted without their own points first, so that test is blind, then included in the final
coefficients; the anchors, and the anchors predicted by a fit that leaves them out; the fit against the a0 = 300 ladders.

Writes data/tables/halo_backgrounds.csv (cache of the background quantities, recomputed only for new backgrounds),
data/tables/halo_220_points.csv, data/tables/halo_220_fit.json, data/tables/halo_220_fit_report.txt,
data/tables/halo_220_fit_tables.tex and figures/fig_fit_halo_220.{pdf,png}.   Run with the qnm environment.
usage: python codes/scripts/fit_halo_220.py"""
import csv
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import qnm

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO/'codes'), str(Path(__file__).resolve().parent)]
LOGDIRS = (REPO/'data'/'logs'/'spin_metrics', REPO/'data'/'logs'/'ladder_weighted')
BGROOT, TABLES = REPO/'data'/'backgrounds', REPO/'data'/'tables'
LINE = re.compile(r'\((\d+),(\d+)\) (axial|polar) fluid \[\S+ w_E=([0-9.e+-]+)\]: w = ([-+0-9.e]+[-+][0-9.e]+j)'
                  r'\s+w/w_Kloc - 1 = ([-+0-9.e]+[-+][0-9.e]+j)')
W_USE, W_CHECK = '0.01', '0.03'
CHI_MAX_G, C_MIN_G, REL_MAX, A0_MAX, FLOOR, L_TARGET, SIG = 0.85, 0.005, 0.10, 200.0, 0.01, 2e-4, 4
BLIND = (0.3, 0.5)
STATIC_K, STATIC_C = 0.524 + 0.367j, 1.497          # static axial k and delta_LR/eps at a0 ~ 100 M_BH (static_fernandes_k.py)
FORMS_G = tuple((N0, N1, NA) for N0 in (1, 2, 3) for N1 in (-1, 0, 1, 2) for NA in (-1, 0, 1))   # t degrees: C^0, C^1, A
ANCHORS = TABLES/'halo_220_static_anchors.csv'                                       # exact axial-led G at chi_BH = 0
SIG_V, SIG_S = 0.003, 0.03                                                           # anchor sigmas: value, slope
LM_FORMS = (('C2', 'C2t2', 'e', 'et2'),                                                 # nested, fewest terms first
            ('C2', 'C2t2', 'e', 'et2', 'eL', 'eLt2'),
            ('C2', 'C2t2', 'e', 'et2', 'eL', 'eLt2', 'C3t2'),
            ('C2', 'C2t2', 'e', 'et2', 'eL', 'eLt2', 'C3t2', 'et4'),
            ('C2', 'C2t2', 'e', 'et2', 'eL', 'eLt2', 'C3t2', 'et4', 'eCt2'),
            ('C2', 'C2t2', 'e', 'et2', 'eL', 'eLt2', 'C3t2', 'et4', 'eCt2', 'C2t4'),
            ('C2', 'C2t2', 'e', 'et2', 'eL', 'eLt2', 'C3t2', 'et4', 'eCt2', 'C2t4', 'et3'))
LC_TERMS = ('e', 'et2', 'eC', 'eCt2')
KERR = qnm.modes_cache(s=-2, l=2, m=2, n=0)


def tvar(chi):
    return 1 - np.sqrt(1 - np.asarray(chi))


def spin_key(chi):
    return round(float(chi), 1)


# ------------------------------------------------------------------ data
def resolution(d):
    m = re.search(r', Nx=(\d+), Ny=(\d+)$', d.name)
    return int(m[1]), int(m[2])


def superseded(d):
    """A ladder step re-solved at a higher resolution (same name up to Nx, Ny) is used only at the highest.  The a0 ~ 100
    ladders at chi = 0.7-0.8 have a0/r_H = 290-420, which N_x = 200 does not resolve near the hole, so they are re-solved
    at N_x = 260 (solver/gen_refine_fast.jl)."""
    stem = d.name[:d.name.rfind(', Nx=')]
    return any(o != d and o.name.startswith(stem + ', Nx=') and resolution(o) > resolution(d) for o in d.parent.glob('j=*'))


def backgrounds():
    """Background quantities of every ladder step, cached: the Smarr mass M in solver units, chi_BH, C, eps, a0, L_M,
    L_chi, delta_LR, solver errors."""
    path, have = TABLES/'halo_backgrounds.csv', {}
    if path.exists():
        with open(path) as fh:
            have = {(r['ladder'], r['solution']): r for r in csv.DictReader(fh)}
    rows, new = [], False
    for lad in sorted(BGROOT.glob('ladder_*')):
        if lad.name.endswith('_tmp'):
            continue
        for d in sorted(lad.glob('j=*')):
            if not (d/'qts.dat').exists() or superseded(d):
                continue
            if (lad.name, d.name) in have:
                rows.append(have[(lad.name, d.name)])
                continue
            from dmqnm.background import load
            from lightring_density import delta_lr
            sol = load(d)
            M, J, k, Om = sol.smarr_bh_mass(), sol.angular_momentum(), sol.kappa(), sol.horizon_omega()
            q = Om/k
            chil = q/np.sqrt(1 + q*q)
            mu = np.sqrt(J/chil)
            s = np.sqrt(1 - chil**2)
            e_phi = k/(s/(2*mu*(1 + s)))
            err = sol.error if sol.error is not None else (np.nan, np.nan)
            rows.append(dict(ladder=lad.name, solution=d.name, M=M, chi=J/M**2, Mh=sol.qts['Mhalo']/M, a0=sol.qts['a0']/M,
                             C=sol.qts['Mhalo']/sol.qts['a0'], eps=sol.qts['Mhalo']*M/sol.qts['a0']**2,
                             L_M=M*e_phi/mu, L_chi=chil*M**2/J, dLR=float(delta_lr(sol)[0]), err_M=err[0], err_k=err[1]))
            new = True
    if new:
        with open(path, 'w', newline='') as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    out = []
    for r in rows:
        out.append({k: (v if k in ('ladder', 'solution') else float(v)) for k, v in r.items()})
    return out


def metrics_points(bg):
    """One point per log: remainder at w_E = 0.01 and the finest N_z, its numerical error, and the total shift."""
    by = {(b['ladder'], b['solution']): b for b in bg}
    pts = []
    for ld in LOGDIRS:
        for log in sorted(ld.glob('*.log')):
            parts = log.stem.split('__')
            if len(parts) != 3 or (parts[0], parts[1]) not in by:      # '__wE0.003' logs repeat a point at one more weight
                continue
            b = by[(parts[0], parts[1])]
            res = {}
            for m in LINE.finditer(log.read_text()):
                res[(int(m[1]), m[4])] = (complex(m[5]), complex(m[6]), m[3])
            nzs = sorted({k[0] for k in res})
            if not nzs or (nzs[-1], W_USE) not in res:
                continue
            w, rem, sector = res[(nzs[-1], W_USE)]
            err_w = abs(res[(nzs[-1], W_CHECK)][1] - rem) if (nzs[-1], W_CHECK) in res else 0.0
            err_nz = abs(rem - res[(nzs[0], W_USE)][1]) if len(nzs) > 1 and (nzs[0], W_USE) in res else 0.0
            tot = w*b['M']/KERR(a=b['chi'])[0] - 1
            pts.append({**b, 'sector': sector, 'Nz': nzs[-1], 'w': w, 'rem': rem, 'tot': tot,
                        'err': float(np.hypot(err_w, err_nz))})
    return pts


# ------------------------------------------------------------------ the redshift factors
def l_basis(name, t, C, eps):
    """C2t2 = C^2 t^2, e = eps, eL = eps ln(a0/100 M_BH), eCt2 = eps C t^2, with a0/M_BH = C/eps."""
    L = np.log(C/eps/100)
    powers = re.fullmatch(r'(C\d?|e|eL|eC)(?:t(\d))?', name)
    head = {'C2': C**2, 'C3': C**3, 'e': eps, 'eL': eps*L, 'eC': eps*C}[powers[1]]
    return head*t**(int(powers[2]) if powers[2] else 0)


def l_design(names, t, C, eps):
    return np.array([l_basis(n, t, C, eps) for n in names]).T


def lsq(X, y, w=None):
    w = np.ones(len(y)) if w is None else w
    Xw = X*w[:, None]
    s = np.linalg.norm(Xw, axis=0)
    s[s == 0] = 1
    return np.linalg.lstsq(Xw/s, y*w, rcond=None)[0]/s


def round_sig(c, digits=SIG):
    return np.array([float(f'{x:.{digits - 1}e}') for x in np.atleast_1d(c)])


def l_arrays(rows):
    t = tvar([r['chi'] for r in rows])
    C = np.array([r['C'] for r in rows])
    eps = np.array([r['eps'] for r in rows])
    LM = np.log([r['L_M'] for r in rows])
    Lc = np.log([r['L_chi'] for r in rows])
    return t, C, eps, LM + 2*C, Lc - LM


def fit_l(bg, report):
    """Least squares weighted by 1/eps, that is, by the size of the remainder."""
    rows = [r for r in bg if r['a0'] <= A0_MAX and r['C'] >= 5e-4]
    t, C, eps, yM, yC = l_arrays(rows)
    spins = np.array([spin_key(r['chi']) for r in rows])
    undep = np.array(['undep' in r['ladder'] for r in rows])
    chosen, st = None, {'scan': []}
    for names in LM_FORMS:
        X = l_design(names, t, C, eps)
        c = round_sig(lsq(X, yM, 1/eps))
        e = np.abs(X @ c - yM)
        report.append(f'ln L_M + 2 C with {len(names)} terms: |error| max {e.max():.2e}, |error|/eps max {(e/eps).max():.3f}, '
                      f'rms {np.sqrt(np.mean((e/eps)**2)):.3f}')
        st['scan'].append((len(names), float(e.max())))
        if chosen is None and e.max() <= L_TARGET:
            chosen = names
    X = l_design(chosen, t, C, eps)
    cM = round_sig(lsq(X, yM, 1/eps))
    XC = l_design(LC_TERMS, t, C, eps)
    cC = round_sig(lsq(XC, yC, 1/eps))
    eC = np.abs(XC @ cC - yC)
    report.append(f'chosen {chosen}; ln(L_chi/L_M) with {len(LC_TERMS)} terms: |error| max {eC.max():.2e}, |error|/eps max {(eC/eps).max():.3f}')
    eM = np.abs(X @ cM - yM)
    st.update(n_bg=len(rows), err_max=float(eM.max()), rms_eps=float(np.sqrt(np.mean((eM/eps)**2))), err_c_max=float(eC.max()))
    # held-out tests: a spin of the a0 ~ 100 ladders left out, the a0 = 60-92 ladders kept (they alone carry the a0 lever)
    ho = {}
    for q in sorted(set(spins[~undep])):
        if q in (spins.min(), spins.max()) or q in (0.4, 0.8):
            continue
        tr, te = spins != q, spins == q
        c1 = lsq(X[tr], yM[tr], 1/eps[tr])
        ho[q] = float((np.abs(X[te] @ c1 - yM[te])/eps[te]).max())
    report.append('  leave-one-spin-out, |error|/eps max: ' + ', '.join(f'chi = {q}: {v:.3f}' for q, v in ho.items()))
    st['loso_eps'] = max(ho.values())
    bl = np.isin(spins, BLIND)
    if bl.any():
        c1 = lsq(X[~bl], yM[~bl], 1/eps[~bl])
        e1 = np.abs(X[bl] @ c1 - yM[bl])
        report.append(f'  blind at chi = 0.3, 0.5, {bl.sum()} backgrounds: |error| max {e1.max():.2e}, |error|/eps max {(e1/eps[bl]).max():.3f}')
        st['blind_abs'], st['blind_eps'] = float(e1.max()), float((e1/eps[bl]).max())
    big = [r for r in bg if r['a0'] > A0_MAX and abs(r['err_k']) < 1e-6]
    if big:
        tb, Cb, eb, yb, zb = l_arrays(big)
        e2 = np.abs(l_design(chosen, tb, Cb, eb) @ cM - yb)
        report.append(f'  a0 = 300 backgrounds with solver error < 1e-6 (not fitted), {len(big)}: |error| max {e2.max():.2e}, '
                      f'|error|/eps max {(e2/eb).max():.2f}')
        st['a300_abs'] = float(e2.max())
    return dict(names=list(chosen), c=cM.tolist(), stats=st), dict(names=list(LC_TERMS), c=cC.tolist())


def eval_l(fit, t, C, eps):
    """(L_M, L_chi) of the fit."""
    t, C, eps = np.atleast_1d(t), np.atleast_1d(C), np.atleast_1d(eps)
    lnM = -2*C + l_design(fit['L_M']['names'], t, C, eps) @ np.array(fit['L_M']['c'])
    return np.exp(lnM), np.exp(lnM + l_design(fit['L_chi']['names'], t, C, eps) @ np.array(fit['L_chi']['c']))


# ------------------------------------------------------------------ the remainder
def a_var(a0):
    """Scale variable of G, zero at a0 = 100 M_BH: at fixed C the exact static G is linear in 1/a0."""
    return 100/np.asarray(a0, dtype=float) - 1


def g_design(t, C, A, form, dt=False):
    """Columns t^n C^m (n <= N_m) and t^n A (n <= N_A); with dt their derivatives in t."""
    *Ns, NA = form
    t, C, A = np.broadcast_arrays(np.asarray(t, float), np.asarray(C, float), np.asarray(A, float))
    mono = lambda n: (n*t**(n - 1) if n else 0*t) if dt else t**n
    cols = [mono(n)*C**m for m, N in enumerate(Ns) for n in range(N + 1)] + [mono(n)*A for n in range(NA + 1)]
    return np.array(cols).T


def g_points(pts):
    return [p for p in pts if p['chi'] <= CHI_MAX_G and p['C'] >= C_MIN_G and p['a0'] <= A0_MAX
            and p['err'] <= REL_MAX*abs(p['rem'])]


def g_arrays(S):
    t = tvar([p['chi'] for p in S])
    C = np.array([p['C'] for p in S])
    A = a_var([p['a0'] for p in S])
    y = np.array([p['rem']/p['eps'] for p in S])
    sig = np.array([p['err']/p['eps'] for p in S])
    return t, C, A, y, np.sqrt(sig**2 + (FLOOR*np.abs(y))**2)


def anchors():
    """The exact axial-led anchors in the range of the fit."""
    if not ANCHORS.exists():
        return []
    out = []
    for r in csv.DictReader(open(ANCHORS)):
        C, a0 = float(r['C']), float(r['a0'])
        if C >= C_MIN_G*(1 - 1e-6) and a0 <= A0_MAX + 1:
            out.append(dict(C=C, a0=a0, G0=complex(float(r['G0ax_re']), float(r['G0ax_im'])),
                            G1=complex(float(r['G1ax_re']), float(r['G1ax_im']))))
    return out


def anchor_rows(anc, form):
    """Rows G(0) = G0 and dG/dt(0) = 2 dG/dchi (dt/dchi = 1/2 at chi = 0), with their sigmas."""
    if not anc:
        return np.zeros((0, g_design(0.0, 0.0, 0.0, form).size)), np.zeros(0, complex), np.zeros(0)
    C = np.array([a['C'] for a in anc]); A = a_var([a['a0'] for a in anc]); z = np.zeros_like(C)
    G0 = np.array([a['G0'] for a in anc]); S1 = 2*np.array([a['G1'] for a in anc])
    X = np.vstack([g_design(z, C, A, form), g_design(z, C, A, form, dt=True)])
    return X, np.concatenate([G0, S1]), np.concatenate([SIG_V*np.abs(G0), SIG_S*np.abs(S1)])


def fit_g(S, form, anc=()):
    t, C, A, y, s = g_arrays(S)
    Xa, ya, sa = anchor_rows(list(anc), form)
    X = np.vstack([g_design(t, C, A, form), Xa])
    return np.round(lsq(X, np.concatenate([y, ya]), 1/np.concatenate([s, sa])), 3)        # as printed


def chi2_g(S, form, c, anc=()):
    t, C, A, y, s = g_arrays(S)
    Xa, ya, sa = anchor_rows(list(anc), form)
    r = np.sum(np.abs(g_design(t, C, A, form) @ c - y)**2/s**2) + np.sum(np.abs(Xa @ c - ya)**2/sa**2)
    return float(r/(2*(len(y) + len(ya)) - 2*len(c)))


def g_err(S, form, c):
    t, C, A, y, _ = g_arrays(S)
    return np.abs(g_design(t, C, A, form) @ c - y)/np.abs(y)


def anchor_err(anc, form, c):
    """Relative error of the fit at the anchors: values and slopes."""
    if not anc:
        return np.zeros(0), np.zeros(0)
    Xa, ya, _ = anchor_rows(list(anc), form)
    e = np.abs(Xa @ c - ya)/np.abs(ya)
    return e[:len(anc)], e[len(anc):]


def loso_g(S, form, anc=()):
    """Leave one interior spin out: the relative errors on the spins left out."""
    spins = np.array([spin_key(p['chi']) for p in S])
    errs = []
    for sp in np.unique(spins):
        if sp in (spins.min(), spins.max()):
            continue
        tr = [p for p, s in zip(S, spins) if s != sp]
        te = [p for p, s in zip(S, spins) if s == sp]
        errs += list(g_err(te, form, fit_g(tr, form, anc)))
    return np.array(errs)


def ladder_out_g(S, form, anc=()):
    """Leave each ladder off a0 ~ 100 M_BH out in turn: {ladder: largest relative error on it}."""
    out = {}
    for ld in sorted({p['ladder'] for p in S if not p['ladder'].startswith('ladder_a100')}):
        tr = [p for p in S if p['ladder'] != ld]
        te = [p for p in S if p['ladder'] == ld]
        out[ld] = float(g_err(te, form, fit_g(tr, form, anc)).max())
    return out


def blind_g(S, form, anc=()):
    cal = [p for p in S if spin_key(p['chi']) not in BLIND]
    bl = [p for p in S if spin_key(p['chi']) in BLIND]
    return g_err(bl, form, fit_g(cal, form, anc)) if bl else np.zeros(0)


def eval_g(fit, t, C, a0=100.0):
    form = tuple(fit['form'])
    t, C, a0 = np.broadcast_arrays(np.atleast_1d(t), np.atleast_1d(C), np.atleast_1d(a0))
    return g_design(t, C, a_var(a0), form) @ (np.array(fit['c_re']) + 1j*np.array(fit['c_im']))


def omega_fit(fit, chi, C, eps, sector):
    """M_BH omega_220 of the fit; eps G is the remainder (a0/M_BH = C/eps)."""
    chi, C, eps = np.atleast_1d(chi), np.atleast_1d(C), np.atleast_1d(eps)
    t = tvar(chi)
    LM, Lc = eval_l(fit, t, C, eps)
    wk = np.array([KERR(a=float(a))[0] for a in Lc*chi])
    return LM*wk*(1 + eps*eval_g(fit[sector], t, C, C/eps))


def num(x):
    return f'{abs(x):.{SIG}g}'


def signed(x, first=False):
    return ('-' if x < 0 else '' if first else '+') + num(x)


def l_equations(fit):
    """ln L_M and ln L_chi as LaTeX, grouped by C^2, C^3, eps and eps ln(a0/100 M_BH)."""
    def group(names, cs, head):
        terms = [(n, c) for n, c in zip(names, cs) if re.fullmatch(head + r'(t\d)?', n)]
        out = ''
        for i, (n, c) in enumerate(sorted(terms, key=lambda x: x[0])):
            p = re.search(r't(\d)', n)
            out += (signed(c, i == 0) + (f't^{p[1]}' if p else '')) if i == 0 else (' ' + signed(c) + (f't^{p[1]}' if p else ''))
        return out
    n, c = fit['L_M']['names'], fit['L_M']['c']
    d = dict(zip(n, c))
    lm = (r'\ln\Lambda_M = -2\mathcal{C} + \mathcal{C}^2(' + group(n, c, 'C2') + r') ' + signed(d['C3t2']) + r'\mathcal{C}^3t^2 + \epsilon['
          + group(n, c, 'e') + ' ' + signed(d['eCt2']) + r'\mathcal{C}t^2 + (' + group(n, c, 'eL') + r')\ln(a_0/100\MBH)]')
    n, c = fit['L_chi']['names'], fit['L_chi']['c']
    lc = (r'\ln\Lambda_\chi = \ln\Lambda_M + \epsilon[' + group(n, c, 'e') + r' + \mathcal{C}(' + group(n, c, 'eC') + ')]')
    return lm, lc


def tex_tables(fit):
    lm, lc = l_equations(fit)
    out = ["% (2,2,0) fitting formula for a black hole in Fernandes' halo, written by codes/scripts/fit_halo_220.py", '',
           r'\begin{align}', lm + r',\\', lc + '.', r'\end{align}', '',
           r'\begin{ruledtabular}\begin{tabular}{lll}', r'Term & Axial-led & Polar-led \\ \hline']
    i = 0
    *Ns, NA = fit['axial']['form']
    monos = [('' if m == 0 else r'\mathcal{C}' if m == 1 else fr'\mathcal{{C}}^{m}') + ('' if n == 0 else 't' if n == 1 else f't^{n}')
             for m, N in enumerate(Ns) for n in range(N + 1)]
    monos += [r'(100\MBH/a_0 - 1)' + ('' if n == 0 else 't' if n == 1 else f't^{n}') for n in range(NA + 1)]
    for mono in monos:
        ax = complex(fit['axial']['c_re'][i], fit['axial']['c_im'][i])
        po = complex(fit['polar']['c_re'][i], fit['polar']['c_im'][i])
        out.append(f'${mono or "1"}$ & ${ax.real:.3f} {ax.imag:+.3f}i$ & ${po.real:.3f} {po.imag:+.3f}i$ \\\\')
        i += 1
    out += [r'\end{tabular}\end{ruledtabular}']
    return '\n'.join(out) + '\n'


def figure(fit, pts, path):
    """Residuals of the fit against the numerical errors of the data."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'mathtext.fontset': 'cm', 'font.family': 'serif', 'font.size': 8, 'legend.frameon': False,
                         'xtick.direction': 'in', 'ytick.direction': 'in'})
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=False)
    lines = ((0.01, '#1b9e77'), (0.03, '#d95f02'), (0.1, '#7570b3'))
    for p in pts:
        if p['a0'] > A0_MAX or p['C'] < C_MIN_G:
            continue
        col = min(lines, key=lambda x: abs(np.log(p['C']/x[0])))[1]
        mk = 'o' if p['sector'] == 'axial' else 's'
        pred = omega_fit(fit, p['chi'], p['C'], p['eps'], p['sector'])[0]
        axs[0].plot(p['chi'], abs(pred/(p['w']*p['M']) - 1), mk, color=col, ms=2.6)
        if p['chi'] <= CHI_MAX_G:
            rem = p['eps']*eval_g(fit[p['sector']], tvar(p['chi']), p['C'], p['a0'])[0]
            axs[1].plot(p['chi'], abs(rem/p['rem'] - 1), mk, color=col, ms=2.6)
            axs[1].plot(p['chi'], p['err']/abs(p['rem']), '_', color='0.55', ms=5)
    axs[0].set(yscale='log', xlabel=r'$\chi_{\rm BH}$', ylabel=r'$|\omega^{\rm fit}_{220}/\omega_{220} - 1|$')
    axs[1].set(yscale='log', xlabel=r'$\chi_{\rm BH}$', ylabel=r'$|{\rm remainder}^{\rm fit}/{\rm remainder} - 1|$')
    # colour is the compactness and shape the sector, so each gets its own legend entries
    h = [plt.Line2D([], [], color=c, lw=2) for _, c in lines]
    h += [plt.Line2D([], [], color='0.3', marker=m, ls='none', ms=3.5) for m in 'os']
    h += [plt.Line2D([], [], color='0.55', marker='_', ls='none', ms=6)]
    labels = [fr'$\mathcal{{C}} = {c:g}$' for c, _ in lines] + ['axial-led', 'polar-led', 'numerical error']
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.legend(h, labels, ncol=6, loc='upper center', fontsize=7.5, columnspacing=1.2, handletextpad=0.5)
    for ext in ('pdf', 'png'):
        fig.savefig(str(path) + f'.{ext}', dpi=200)


def main():
    bg = backgrounds()
    pts = metrics_points(bg)
    with open(TABLES/'halo_220_points.csv', 'w', newline='') as fh:
        cols = ['ladder', 'solution', 'sector', 'chi', 'C', 'eps', 'a0', 'Mh', 'L_M', 'L_chi', 'dLR', 'Nz', 'err']
        wr = csv.writer(fh)
        wr.writerow(cols + ['w_re', 'w_im', 'rem_re', 'rem_im', 'tot_re', 'tot_im'])
        for p in pts:
            wr.writerow([p[k] for k in cols] + [p['w'].real, p['w'].imag, p['rem'].real, p['rem'].imag, p['tot'].real, p['tot'].imag])
    report = []
    LM, Lc = fit_l(bg, report)
    fit = dict(L_M=LM, L_chi=Lc)

    # the form of G: among forms with reduced chi^2 < 1 in both sectors, the smallest worst held-out error
    pool = {s: g_points([p for p in pts if p['sector'] == s]) for s in ('axial', 'polar')}
    anc_all = anchors()
    anc = {'axial': anc_all, 'polar': []}
    report.append(f'{len(anc_all)} exact axial-led anchors at chi_BH = 0 (C = 0.005-0.1, a0 = 60-200 M_BH)')
    form, scan_g, best = None, [], None
    for f in sorted(FORMS_G, key=lambda f: (sum(n + 1 for n in f), f)):
        x2, worst = {}, 0.0
        for s in pool:
            c = fit_g(pool[s], f, anc[s])
            x2[s] = chi2_g(pool[s], f, c, anc[s])
            held = [loso_g(pool[s], f, anc[s]).max(), max(ladder_out_g(pool[s], f, anc[s]).values()),
                    blind_g(pool[s], f, anc[s]).max(initial=0)]
            worst = max(worst, *held)
        scan_g.append((list(f), x2['axial'], x2['polar'], worst))
        report.append(f'G form {f}: reduced chi^2 axial {x2["axial"]:.2f}, polar {x2["polar"]:.2f}; worst held-out {100*worst:.1f}%')
        if max(x2.values()) < 1 and (best is None or worst < best - 1e-12):
            form, best = f, worst
    report.append(f'chosen form {form} (worst held-out {100*best:.1f}%)')
    fit['scan_G'] = scan_g

    for s in ('axial', 'polar'):
        # final coefficients on everything, tests on subsets
        c = fit_g(pool[s], form, anc[s])
        fit[s] = dict(form=form, c_re=c.real.tolist(), c_im=c.imag.tolist(), n_points=len(pool[s]), n_anchors=len(anc[s]))
        e = g_err(pool[s], form, c)
        lo = loso_g(pool[s], form, anc[s])
        lad = ladder_out_g(pool[s], form, anc[s])
        bl = blind_g(pool[s], form, anc[s])
        st = dict(rms=float(np.sqrt(np.mean(e**2))), max=float(e.max()), chi2=chi2_g(pool[s], form, c, anc[s]),
                  loso_max=float(lo.max()), loso_rms=float(np.sqrt(np.mean(lo**2))), ladder_out_max=max(lad.values()),
                  blind_max=float(bl.max(initial=0)), blind_rms=float(np.sqrt(np.mean(bl**2))) if bl.size else 0.0)
        report.append(f'G {s}: {len(pool[s])} points, spins {sorted({spin_key(p["chi"]) for p in pool[s]})}; error max '
                      f'{100*e.max():.1f}%, rms {100*np.sqrt(np.mean(e**2)):.1f}%; reduced chi^2 {st["chi2"]:.2f}; '
                      f'leave-one-spin-out max {100*lo.max():.1f}%, rms {100*np.sqrt(np.mean(lo**2)):.1f}%')
        for ld, v in lad.items():
            report.append(f'  {ld} left out: max {100*v:.1f}%')
        report.append(f'  BLIND at chi = 0.3, 0.5, {bl.size} points: max {100*st["blind_max"]:.1f}%, rms {100*st["blind_rms"]:.1f}%')
        if anc[s]:
            av, asl = anchor_err(anc[s], form, c)
            hv, hs = anchor_err(anc[s], form, fit_g(pool[s], form))
            st.update(anchor_value_max=float(av.max()), anchor_slope_max=float(asl.max()),
                      anchor_value_heldout_max=float(hv.max()), anchor_slope_heldout_max=float(hs.max()))
            report.append(f'  exact anchors at chi = 0: value max {100*av.max():.2f}%, slope max {100*asl.max():.1f}%; '
                          f'fitted without them: value max {100*hv.max():.2f}%, slope max {100*hs.max():.1f}%')
        fit[s]['stats'] = st
        g0 = eval_g(fit[s], 0.0, 0.0)[0]
        report.append(f'  G(t=0, C=0, a0=100) = {g0:.3f}' + (f', static axial value {STATIC_K*STATIC_C:.3f}, '
                      f'{100*abs(g0/(STATIC_K*STATIC_C) - 1):.1f}% away' if s == 'axial' else ''))
        hi = [p for p in pts if p['sector'] == s and CHI_MAX_G < p['chi'] and p['C'] >= C_MIN_G]
        for p in hi:
            gf = eval_g(fit[s], tvar(p['chi']), p['C'], p['a0'])[0]
            report.append(f'  chi = {p["chi"]:.3f}, C = {p["C"]:.3f} (not fitted): G data {p["rem"]/p["eps"]:.3f}, fit {gf:.3f}, '
                          f'numerical error {100*p["err"]/abs(p["rem"]):.0f}%')
        for p in pts:
            if p['sector'] == s and p['a0'] > A0_MAX and p['C'] > 0.02:
                gf = eval_g(fit[s], tvar(p['chi']), p['C'], p['a0'])[0]
                report.append(f'  a0 = {p["a0"]:.0f}, chi = {p["chi"]:.3f}, C = {p["C"]:.3f} (not fitted): G data {p["rem"]/p["eps"]:.3f}, '
                              f'fit {gf:.3f}, numerical error {100*p["err"]/abs(p["rem"]):.0f}%')
    # the whole formula against the METRICS frequencies
    for s in ('axial', 'polar'):
        P = [p for p in pts if p['sector'] == s and p['a0'] <= A0_MAX and p['C'] >= C_MIN_G]
        e = [abs(omega_fit(fit, p['chi'], p['C'], p['eps'], s)[0]/(p['w']*p['M']) - 1) for p in P]
        fit[s]['stats'].update(whole_max=float(max(e)), whole_median=float(np.median(e)), whole_n=len(P))
        report.append(f'whole formula {s}: |omega_fit/omega - 1| max {max(e):.2e}, median {np.median(e):.2e} over {len(P)} points, '
                      f'chi_BH = 0.1-0.9')
    (TABLES/'halo_220_fit.json').write_text(json.dumps(fit, indent=1))
    (TABLES/'halo_220_fit_report.txt').write_text('\n'.join(report) + '\n')
    (TABLES/'halo_220_fit_tables.tex').write_text(tex_tables(fit))
    figure(fit, pts, REPO/'figures'/'fig_fit_halo_220')
    print('\n'.join(report))


if __name__ == '__main__':
    main()
