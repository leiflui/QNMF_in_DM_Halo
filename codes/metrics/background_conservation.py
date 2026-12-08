"""Background conservation of the fluid that METRICS actually uses, and agreement of the reconstructed density with the
prescribed profile (24 Nov 2026, for Adrian's question on the matter mask; SM "From the background solver to METRICS").

The fluid is eps, p_theta, p_phi from G/8pi in the ZAMO frame (numerical_background.matter_from_metric), with the
production mask (profile_mask, RCUT = 0, eta = 1e-6).  It drops the radial pressure G^r_r/8pi, so it is conserved only to
the background's truncation error.  With p_r = 0 the radial equation is R_r = -1/2 T^{ab} d_r g_ab, evaluated pointwise
from the metric jets; the polar one also needs d_chi p_theta.  Each is reported relative to the sum of the magnitudes of
its terms, where the prescribed density exceeds 1e-3 of its peak.  "with p_r restored" adds the dropped radial pressure
(PR in bg_fluid.json) back, which shows where the residual comes from.  Signature (+,-,-,-): g_tt = G1, g_tphi = G5,
g_rr = -G2, g_chichi = -G3, g_phiphi = -G4.

Results (production backgrounds): polar <= 4.3e-6; radial < 1e-4 outside 0.005-0.014 r_+ of the horizon, up to 1e-2
inside; |p_r|/p_t <= 3e-6; density relative error < 1e-4 outside 0.009-0.025 r_+, absolute <= 1e-3 of the peak.  At
chi = 0.8, M_halo = 1.03 the layer is 0.6 r_+ wide at Nx = 200 and 0.014 r_+ at Nx = 260 (truncation of the background).
usage (from data/backgrounds): ~/anaconda3/envs/pulsar_plunge/bin/python ../../codes/metrics/background_conservation.py <solution dir> ..."""
import sys, math
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/'codes')); sys.path.insert(0, str(REPO/'codes'/'metrics'))
from dmqnm.background import load, energy_density
import numerical_background as nb

def run(d, eta=1e-6):
    sol = load(Path(d))
    mask = nb.profile_mask(sol, 0.0, 6, eta)
    bg = nb.from_solution(sol, fluid=nb.matter_from_metric('ratio'))
    M, rH, rp = bg.M, sol.rh, bg.rp
    codes = nb._fluid_codes(False)
    peak = mask.peak
    out = dict(name=Path(d).name)
    worst = dict(Rr=0, Rchi=0, Rr_pr=0, rel_eps=0, pr=0, drop=0)
    rin = rout = None
    for chi in (0.0, 0.5, 0.9):
        r = rp*(1 + np.geomspace(1e-5, 5e3, 3000))
        c = np.full_like(r, chi)
        env = bg.jets(r, c)
        ns = {'Power': lambda a, b: a**b, 'Sqrt': np.sqrt, 'Pi': math.pi, 'r': r, 'CHI': c}
        ns.update({k.replace('_', 'x'): v for k, v in env.items() if k.startswith('G')})
        V = {k: eval(cc, ns) for k, cc in codes.items()}
        eps, pt, pp, pr = V['En_00'], V['P1_00'], V['P2_00'], V['PR_00']
        G = {k: env[k] for k in env if k.startswith('G')}
        G1, G2, G3, G4, G5 = (G[f'G{i}_00'] for i in range(1, 6))
        Om = G5/G4; ut2 = 1/(G1 + G5**2/G4)
        def dg(a):  # a = '10' (r) or '01' (chi)
            return [G[f'G{i}_{a}'] for i in range(1, 6)]
        keep = mask(r, c)
        R_ = ((r - M) + np.sqrt((r - M)**2 - 4*rH**2))/2; x = 1 - 2*rH/R_
        ep = energy_density(x, rH, sol.qts['Mh_input'], sol.qts['a0'])
        # radial conservation, p_r = 0:  R_r = -1/2 T^{ab} d_r g_ab
        d1, d2, d3, d4, d5 = dg('10')
        tu = eps*ut2*(d1 + 2*Om*d5 - Om**2*d4); tt = -pt*d3/G3; tp = -pp*d4/G4
        Rr = -0.5*(tu + tt + tp); Sr = 0.5*(abs(tu) + abs(tt) + abs(tp))
        lng_r = 0.5*(d2/G2 + d3/G3 + (d1*G4 + G1*d4 + 2*G5*d5)/(G1*G4 + G5**2))
        Rr_pr = Rr - V['PR_10'] - pr*lng_r + 0.5*pr*d2/G2      # add the dropped radial pressure
        k = keep & (ep > 1e-3*peak)
        worst['Rr'] = max(worst['Rr'], np.max(abs(Rr[k])/Sr[k]))
        out.setdefault('rprof', {})[chi] = [(rr/rp, a, b, p/peak) for rr, a, b, p in zip(r[k][::120], (abs(Rr)/Sr)[k][::120], (abs(Rr_pr)/Sr)[k][::120], ep[k][::120])]
        rel = abs(eps/np.where(ep > 0, ep, 1) - 1); bad = np.where(keep & (rel >= 1e-4))[0]
        out.setdefault('r4', {})[chi] = r[bad[bad < len(r)//2][-1]]/rp - 1 if (bad < len(r)//2).any() else 0.0
        bad3 = np.where(keep & (abs(Rr)/Sr >= 1e-4) & (ep > 1e-3*peak))[0]
        out.setdefault('rc4', {})[chi] = r[bad3[-1]]/rp - 1 if len(bad3) else 0.0
        worst['Rr_pr'] = max(worst['Rr_pr'], np.max(abs(Rr_pr[k])/Sr[k]))
        worst['pr'] = max(worst['pr'], np.max(abs(pr[k])/np.maximum(abs(pt[k]), abs(pp[k]))))
        worst['rel_eps'] = max(worst['rel_eps'], np.max(abs(eps[k]/ep[k] - 1)))
        if chi > 0:
            e1, e2, e3, e4, e5 = dg('01')
            lng_c = 0.5*(e2/G2 + e3/G3 + (e1*G4 + G1*e4 + 2*G5*e5)/(G1*G4 + G5**2))
            cu = eps*ut2*(e1 + 2*Om*e5 - Om**2*e4); ct = -pt*e3/G3; cp = -pp*e4/G4
            Rc = -V['P1_01'] - pt*lng_c - 0.5*(cu + ct + cp)
            Sc = abs(V['P1_01']) + abs(pt*lng_c) + 0.5*(abs(cu) + abs(ct) + abs(cp))
            worst['Rchi'] = max(worst['Rchi'], np.max(abs(Rc[k])/Sc[k]))
        if (~keep).any():
            worst['drop'] = max(worst['drop'], np.max(np.abs(np.r_[eps[~keep], pt[~keep], pp[~keep]]))/peak)
        if chi == 0.0:
            kk = np.where(keep)[0]
            rin, rout = r[kk[0]]/rp - 1, r[kk[-1]]/rp
            # where eps_G matches to 1e-4 relative
            good = keep & (abs(eps/np.where(ep > 0, ep, 1) - 1) < 1e-4)
            gi = np.where(good)[0]
            # radial profile of the relative error (equator)
            prof = [(rr/rp, abs(e/p - 1), p/peak) for rr, e, p in zip(r[::150], eps[::150], ep[::150]) if p > 0]
            out['prof'] = prof
            out['good_range'] = (r[gi[0]]/rp, r[gi[-1]]/rp) if len(gi) else None
            out['abs_err_peak'] = np.max(abs(eps[keep] - ep[keep]))/peak
    out.update(worst, rin=rin, rout=rout)
    return out

for d in sys.argv[1:]:
    o = run(d)
    print(f"\n{o['name']}")
    print(f"  mask keeps r/r+ - 1 > {o['rin']:.1e} and r/r+ < {o['rout']:.3g}; largest dropped |G/8pi| / peak density = {o['drop']:.1e}")
    print(f"  conservation of the used fluid where eps > 1e-3 peak:  |R_r|/scale max {o['Rr']:.1e} (with p_r restored {o['Rr_pr']:.1e}),  |R_chi|/scale max {o['Rchi']:.1e}")
    print(f"  |p_r| / max(|p_th|,|p_ph|) max {o['pr']:.1e}")
    print(f"  eps_G vs prescribed where eps > 1e-3 peak: max relative error {o['rel_eps']:.1e}; max |eps_G - eps_prof|/peak (all kept) {o['abs_err_peak']:.1e}")
    print(f"  equator: relative error < 1e-4 for r/r+ in {o['good_range']}")
    print('  eps rel err < 1e-4 beyond r/r+ - 1 =', {c: f'{v:.1e}' for c, v in o['r4'].items()})
    print('  |R_r|/scale < 1e-4 beyond r/r+ - 1 =', {c: f'{v:.1e}' for c, v in o['rc4'].items()})
    for c in (0.0, 0.9):
        print(f'  chi={c}: r/r+   |R_r|/S   with p_r   eps/peak')
        for rr, a, b, p in o['rprof'][c][:14]:
            print(f'    {rr:10.5f}  {a:.1e}  {b:.1e}  {p:.1e}')
