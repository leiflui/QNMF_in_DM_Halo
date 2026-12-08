"""Injection-recovery parameter estimation of a ringdown from a black hole in a dark-matter halo (29 Oct 2026), for
Fig. 4 of the halo PRL: what a ringdown measures about the hole and about the halo.
Injection: the halo of Fig. 1(a) (undepleted, chi_BH = 0.801, M_halo = 7.66 M_BH, a0 = 75.8 M_BH), whose ringdown is that
of its local Kerr hole, chi_loc = 0.658 and mass M_rd = 1.220 M_BH (redshifted), shifted by the halo,
    M omega_lmn = omega^Kerr_lmn(chi) [1 + g_lmn eps],   eps = M_halo M_BH / a0^2 = 1.335e-3,
with the polar-led METRICS coefficients g_lmn at chi_BH = 0.8 (data/tables/fig4_reach.csv).  Modes (2,2,0) and (3,3,0),
A_330/A_220 = 0.2, FH convention (codes/forecast/ringdown_fisher.py), zero-noise data, amplitudes scaled to a ringdown
SNR rho.  Sources: a GW250114-like remnant in Cosmic Explorer (detector-frame Kerr mass 69 M_sun, rho = 100) and a
LISA merger (2e6 M_sun, rho = 1000).
Recovery: the halo model (M, chi, eps >= 0, ln A and phase per mode) or plain Kerr (eps = 0), with dynesty in bilby.
Priors: M uniform in [0.6, 1.6] x injected, chi uniform in [0, 0.99], eps uniform in [0, 0.2], ln A uniform within
+-3 of the injection, phases uniform and periodic.
Outputs data/pe/<case>_posterior.npz (M/M_BH, chi, eps, weights equal) and data/pe/<case>_summary.json (injection,
medians and 90% intervals, the 95% upper limit on eps, ln Z, the Fisher errors at the injection, runtime).
Noise curves: data/pe/psd_{CE,ET}.txt (exported from lalsimulation, so no LALSuite is needed); LISA is analytic.
Further cases (30 Oct 2026): XR_{CE,LISA}_kerr, the Fig. 1(b) halo (chi_BH = 0.872), whose ringdown is combined with the
X-ray spin posteriors of the masquerade paper (combine_em.py), and SGRA_{BH10,IMBH}_{kerr,halo}, plunges of a 10 M_sun and
a 1e3 M_sun black hole into Sgr A* (spin 0.6, nothing at the light ring, eps = 0) seen by LISA at rho = 2.4e4 and 2.4e6.
usage: python codes/pe/ringdown_pe.py <case> [--nlive N] [--test]     (cases: see CASES)"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO/'data'/'pe'
sys.path.insert(0, str(REPO/'codes'/'forecast'))
import ringdown_fisher as rf  # noqa: E402

for _det in ('CE', 'ET'):
    _a = np.loadtxt(OUT/f'psd_{_det}.txt')
    rf._PSD_CACHE[_det] = (_a[:, 0], np.log(_a[:, 1]))

MODES = [(2, 2, 0), (3, 3, 0)]
_CHI = np.linspace(0.0, 0.995, 400)
_SPL = {}


def fast_kerr_omega(l, m, n, chi):
    """Kerr M omega_lmn(chi) from a cubic spline through 400 Leaver solutions (qnm), replacing ringdown_fisher.kerr_omega,
    which re-solves Leaver's equation at every call: too slow for the ~10^6 likelihood calls of a nested sampler.
    Relative accuracy ~1e-9 against qnm, far below any posterior width here."""
    if (l, m, n) not in _SPL:
        from scipy.interpolate import CubicSpline
        import qnm
        seq = qnm.modes_cache(s=-2, l=l, m=m, n=n)
        w = np.array([seq(a=float(c))[0] for c in _CHI])
        _SPL[(l, m, n)] = (CubicSpline(_CHI, w.real), CubicSpline(_CHI, w.imag))
    re, im = _SPL[(l, m, n)]
    return complex(re(chi), im(chi))


rf.kerr_omega = fast_kerr_omega          # RingdownModel.omegas looks it up in its module at call time
FIG1A = dict(label='Fig. 1(a)', chi_BH=0.80089, chi_loc=0.65769, M_rd=1.21965, eps=1.3347323666934897e-3,
             M_halo=7.662428664911151, a0=75.76805278567093, g_chi=0.8)
FIG1B = dict(label='Fig. 1(b)', chi_BH=0.8722248608550975, chi_loc=0.7142329912973794, M_rd=1.2226265856225873,
             eps=10.258086548222051/101.52651408851197**2, M_halo=10.258086548222051, a0=101.52651408851197, g_chi=0.8)
SGRA = dict(label='Sgr A*, no matter at the light ring', chi_BH=0.6, chi_loc=0.6, M_rd=1.0, eps=0.0, M_halo=0.0,
            a0=None, g_chi=0.6)
HALO = FIG1A                                     # kept for the Fig. 4 cases
SOURCES = {'CE': dict(detector='CE', Mz=69.0, rho=100.0), 'LISA': dict(detector='LISA', Mz=2.0e6, rho=1000.0),
           # plunges into Sgr A* (4.30e6 M_sun, 8.28 kpc) seen by LISA, ringdown SNR from ringdown_fisher.physical_amplitude
           # with the amplitude scaled by the mass ratio: a 10 M_sun black hole and a 1e3 M_sun intermediate-mass one
           'SGRA_BH10': dict(detector='LISA', Mz=4.30e6, rho=2.4e4), 'SGRA_IMBH': dict(detector='LISA', Mz=4.30e6, rho=2.4e6)}
A330, PHI = 0.2, (0.3, 1.1)
EPS_MAX = 0.2
WIDE = dict(M=(0.6, 1.6), chi=(0.0, 0.99), eps_max=EPS_MAX)
CASES = {f'{s}_{k}': dict(halo=FIG1A, source=s, kind=k, prior=WIDE) for s in ('CE', 'LISA') for k in ('halo', 'kerr')}
CASES.update({f'XR_{s}_kerr': dict(halo=FIG1B, source=s, kind='kerr', prior=WIDE) for s in ('CE', 'LISA')})
CASES.update({f'SGRA_BH10_{k}': dict(halo=SGRA, source='SGRA_BH10', kind=k,
                                     prior=dict(M=(0.99, 1.01), chi=(0.55, 0.65), eps_max=5e-3)) for k in ('halo', 'kerr')})
CASES.update({f'SGRA_IMBH_{k}': dict(halo=SGRA, source='SGRA_IMBH', kind=k,
                                     prior=dict(M=(0.999, 1.001), chi=(0.595, 0.605), eps_max=5e-5)) for k in ('halo', 'kerr')})


def coefficients(chi=0.8, sector='polar'):
    """g_lmn at chi_BH, linear between the chi_BH = 0.4 and 0.8 rows of fig4_reach.csv and held at the end values
    outside (the Fig. 1(b) halo, chi_BH = 0.87, uses the chi_BH = 0.8 values)."""
    rows = {}
    for r in csv.DictReader(open(REPO/'data'/'tables'/'fig4_reach.csv')):
        if r['sector'] == sector:
            rows[float(r['chi_BH'])] = {(2, 2, 0): complex(float(r['g220_re']), float(r['g220_im'])),
                                        (3, 3, 0): complex(float(r['g330_re']), float(r['g330_im']))}
    lo, hi = min(rows), max(rows)
    t = min(max((chi - lo)/(hi - lo), 0.0), 1.0)
    return {m: (1 - t)*rows[lo][m] + t*rows[hi][m] for m in MODES}


def setup(case):
    c = CASES[case]
    s, h = SOURCES[c['source']], c['halo']
    g = coefficients(h['g_chi'])
    model = rf.RingdownModel(MODES, {'eps': {m: (lambda x, m=m: g[m]*rf.kerr_omega(*m, x)) for m in MODES}})
    th = np.array([np.log(s['Mz']), h['chi_loc'], h['eps'], 0.0, PHI[0], np.log(A330), PHI[1]])
    d0 = dict(zip(model.names, th))
    fk = [w.real/(2*np.pi*s['Mz']*rf.MSUN_S) for w in model.omegas(h['chi_loc'], d0)]
    f1, f2 = rf.BAND[s['detector']]
    f = np.geomspace(max(f1, min(fk)/3), min(f2, max(fk)*3), 4000)
    Sn = rf.psd(s['detector'], f)/rf.SKY_R[s['detector']]
    df = np.gradient(f)
    hh = model.htilde(f, th)
    snr = np.sqrt(4*np.sum(np.abs(hh)**2/Sn*df))
    th[3] += np.log(s['rho']/snr)
    th[5] += np.log(s['rho']/snr)
    return model, th, f, Sn, df


def fisher_errors(model, th, case):
    c = CASES[case]
    s = SOURCES[c['source']]
    F, _ = rf.fisher(model, list(th), s['detector'], s['rho'])
    C = rf.covariance(F, model.names)
    sig = np.sqrt(np.diag(C))
    return {'M_over_MBH': float(sig[0]*c['halo']['M_rd']), 'chi': float(sig[1]), 'eps': float(sig[2])}


def main(case, nlive=1000, test=False):
    import bilby
    c = CASES[case]
    h, src, kind, pr = c['halo'], SOURCES[c['source']], c['kind'], c['prior']
    model, th, f, Sn, df = setup(case)
    data = model.htilde(f, th)
    Mz = src['Mz']

    class Likelihood(bilby.Likelihood):
        def __init__(self):
            super().__init__(parameters={k: None for k in ('M', 'chi', 'eps', 'lnA_220', 'phi_220', 'lnA_330', 'phi_330')})

        def log_likelihood(self):
            p = self.parameters
            t = [np.log(p['M']), p['chi'], p['eps'] if kind == 'halo' else 0.0, p['lnA_220'], p['phi_220'],
                 p['lnA_330'], p['phi_330']]
            r = data - model.htilde(f, t)
            return -2.0*float(np.sum((r.real**2 + r.imag**2)/Sn*df))

    P = bilby.core.prior
    pri = bilby.core.prior.PriorDict()
    pri['M'] = P.Uniform(pr['M'][0]*Mz, pr['M'][1]*Mz, 'M')
    pri['chi'] = P.Uniform(pr['chi'][0], pr['chi'][1], 'chi')
    pri['eps'] = P.Uniform(0.0, pr['eps_max'], 'eps') if kind == 'halo' else P.DeltaFunction(0.0, 'eps')
    for i, k in ((3, 'lnA_220'), (5, 'lnA_330')):
        pri[k] = P.Uniform(th[i] - 3, th[i] + 3, k)
    for k in ('phi_220', 'phi_330'):
        pri[k] = P.Uniform(0, 2*np.pi, k, boundary='periodic')
    t0 = time.time()
    res = bilby.run_sampler(likelihood=Likelihood(), priors=pri, sampler='dynesty', nlive=50 if test else nlive,
                            dlogz=1.0 if test else 0.1, outdir=str(OUT/'bilby'/case), label=case, resume=False,
                            check_point_plot=False, save=False, plot=False)
    post = res.posterior
    M_BH = Mz/h['M_rd']                          # the true hole's (Smarr) mass, detector frame
    m_over = post['M'].to_numpy()/M_BH
    chi, eps = post['chi'].to_numpy(), post['eps'].to_numpy()
    np.savez_compressed(OUT/f'{case}_posterior.npz', M_over_MBH=m_over, chi=chi, eps=eps)
    q = lambda x: [float(np.percentile(x, p)) for p in (5, 50, 95)]
    summ = dict(case=case, source=src, halo=h, A330_over_A220=A330, prior=pr, eps_prior_max=pr['eps_max'],
                injection=dict(M_over_MBH=h['M_rd'], chi=h['chi_loc'], eps=h['eps']),
                true_hole=dict(M_over_MBH=1.0, chi=h['chi_BH']),
                posterior=dict(M_over_MBH=q(m_over), chi=q(chi), eps=q(eps)),
                eps_upper_95=float(np.percentile(eps, 95)), log_evidence=float(res.log_evidence),
                log_evidence_err=float(res.log_evidence_err), n_samples=int(len(post)),
                fisher_sigma=fisher_errors(model, th, case), runtime_s=round(time.time() - t0, 1), test=test)
    (OUT/f'{case}_summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ['posterior']), 'eps95 =', summ['eps_upper_95'], 'lnZ =', summ['log_evidence'],
          'Fisher', summ['fisher_sigma'], f"{summ['runtime_s']} s", flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    nl = int(a[a.index('--nlive') + 1]) if '--nlive' in a else 1000
    main(a[0], nlive=nl, test='--test' in a)
