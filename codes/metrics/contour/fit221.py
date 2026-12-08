"""Fit of the axial-led (2,2,1) remainder G = rem/eps from the sweep outputs, with the exact chi = 0 anchors, using the
(2,2,0) fit's machinery (codes/scripts/fit_halo_220.py).  Error of a point = change between its two finest N_z.
usage (qnm environment): python fit221.py <sweep dir> [REL_MAX] [CHI_MAX] [C_MAX]
  REL_MAX  largest accepted change between the two finest N_z, relative to rem (default 0.10)
  CHI_MAX  largest spin used (default: the (2,2,0) fit's CHI_MAX_G)
  C_MAX    largest compactness used at finite spin (default: no limit). The chi = 0 anchors are always kept."""
import sys, csv, io, contextlib
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO/'codes'), str(REPO/'codes'/'scripts'), str(Path(__file__).parent)]
import fit_halo_220 as F
from tabulate_221 import parse
sweep = Path(sys.argv[1]); REL_MAX = float(sys.argv[2]) if len(sys.argv) > 2 else 0.10
CHI_MAX = float(sys.argv[3]) if len(sys.argv) > 3 else None
C_MAX = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
with contextlib.redirect_stdout(io.StringIO()):
    bg = {(b['ladder'], b['solution']): b for b in F.backgrounds()}
pts = []
for f in sorted(sweep.glob('*__ax.out')):
    r = parse(str(f))
    lad, solname = f.name[:-len('__ax.out')].split('__')
    if r is None or (lad, solname) not in bg or len(r['res']) < 2:
        continue
    b = bg[(lad, solname)]; nz = sorted(r['res'])
    rem, its, _ = r['res'][nz[-1]]; rem_lo = r['res'][nz[-2]][0]
    pts.append(dict(ladder=lad, solution=solname, sector='axial', chi=float(b['chi']), C=float(b['C']), eps=float(b['eps']), a0=float(b['a0']),
                    rem=rem, err=abs(rem - rem_lo), Nz=nz[-1], its=its))
anc = [dict(C=float(r['C']), a0=float(r['a0']), G0=complex(float(r['G0ax_re']), float(r['G0ax_im'])), G1=complex(float(r['G1ax_re']), float(r['G1ax_im'])))
       for r in csv.DictReader(open(REPO/'data'/'tables'/'halo_221_static_anchors.csv'))]
anc = [a for a in anc if a['C'] >= F.C_MIN_G*(1 - 1e-6) and a['a0'] <= F.A0_MAX + 1]
print(f'{len(pts)} points, {len(anc)} anchors')
print(' ladder                 chi    C      G = rem/eps        err/|rem|  its')
for p in sorted(pts, key=lambda p: (round(p['C'], 2), p['chi'])):
    G = p['rem']/p['eps']
    print(f"  {p['ladder']:22s} {p['chi']:.3f} {p['C']:.3f}  {G.real:+.4f}{G.imag:+.4f}i  {100*p['err']/abs(p['rem']):6.2f}%   {p['its']}")
if CHI_MAX is not None:
    F.CHI_MAX_G = CHI_MAX
S = [p for p in pts if p['chi'] <= F.CHI_MAX_G and F.C_MIN_G <= p['C'] <= C_MAX and p['a0'] <= F.A0_MAX and p['err'] <= REL_MAX*abs(p['rem'])]
print(f'{len(S)} points pass the {100*REL_MAX:.0f}% error cut; spins {sorted({F.spin_key(p["chi"]) for p in S})}')
if len(S) >= 12:
    print('form | terms | chi2 | fit rms/max | LOSO max | ladder-out max | blind max | anchors value/slope max')
    best = None
    for form in sorted(F.FORMS_G, key=lambda f: (sum(n + 1 for n in f), f)):
        c = F.fit_g(S, form, anc)
        if 2*(len(S) + 2*len(anc)) <= 2*len(c):
            continue
        x2 = F.chi2_g(S, form, c, anc); e = F.g_err(S, form, c)
        try:
            lo = F.loso_g(S, form, anc).max(); lad = max(F.ladder_out_g(S, form, anc).values(), default=0.0); bl = F.blind_g(S, form, anc).max(initial=0)
        except Exception as ex:
            lo = lad = bl = float('nan')
        av, asl = F.anchor_err(anc, form, c)
        worst = max(lo, lad, bl)
        flag = ''
        if x2 < 1 and (best is None or worst < best[0]):
            best = (worst, form, c); flag = ' *'
        print(f'  {form} {len(c)} | {x2:6.2f} | {100*np.sqrt(np.mean(e**2)):.2f}/{100*e.max():.2f}% | {100*lo:.2f}% | {100*lad:.2f}% | {100*bl:.2f}% | {100*av.max():.2f}%/{100*asl.max():.1f}%{flag}')
    if best:
        worst, form, c = best
        print(f'chosen {form}, worst held-out {100*worst:.1f}%; coefficients:')
        *Ns, NA = form
        names = [('C' if m else '') + (f't^{n}' if n else ('' if m else '1')) for m, N in enumerate(Ns) for n in range(N + 1)] + [f'A t^{n}' if n else 'A' for n in range(NA + 1)]
        for nm, v in zip(names, c):
            print(f'   {nm:6s} {v.real:+.3f}{v.imag:+.3f}i')
