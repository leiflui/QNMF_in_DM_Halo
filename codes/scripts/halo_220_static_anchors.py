"""Exact anchors for the (2,2,0) fit at chi_BH = 0: the axial-led remainder per unit eps, G0, and its spin slope
dG/dchi_BH, on Fernandes' static halo over a grid of compactness and scale.

Method: the O(J) (Hartle-Thorne) axial master equation on a complex areal-radius contour
(codes/metrics/ht_axial/ht_axial_cs.py), whose static mode and first-order slope are independent of METRICS.  The real
axis is not used because the same discretisation there leaks for overtones.  Validated: Schwarzschild (2,2,0) and
(2,2,1) to 1e-11 and 5e-9, the Kerr slopes of both modes (Leaver, qnm 0.4.4) to 5e-8 and 1e-6, and the static (2,2,1)
remainder of an independent direct integration to 6e-8.  With rem = w/w_ref - 1, w_ref = e^psiH w_Schw [1 + s_K chi_loc/w_Schw]
to O(J), chi_loc = Omega_H/kappa,
    d rem/dJ = (1 + rem0) [s/w0 - s_K 4 w_hat_H e^-psiH / w_Schw],   chi_BH = J e^-2psiH   (m_H = 1 units),
and G = rem/eps with eps = Mh M_BH/a0^2 in M_BH units.  N = 80 Chebyshev nodes; N = 100 changes G0 by 7e-7 and the
slope by 1e-5.  Polar-led anchors are not available: the static polar solver (static_fluid/polar_solver.py) carries the
fluid displacement as an unknown and does not converge at a0 ~ 100 M_BH (its value moves by 0.1 between N = 120 and 150).

Writes data/tables/halo_220_static_anchors.csv, or halo_221_static_anchors.csv with --n 1 (the overtone, N = 100
nodes, converged to 2e-8 in the remainder).  Runs in about a minute per halo.
usage: python codes/scripts/halo_220_static_anchors.py "C ..." "a0 ..." [--n 1]   (solver inputs: Mh = C a0, a0, r_H = 1/2)"""
import contextlib
import csv
import io
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/'codes'/'metrics'/'ht_axial'))
import ht_axial_cs as HC  # noqa: E402

OUT = {n: REPO/'data'/'tables'/f'halo_22{n}_static_anchors.csv' for n in (0, 1)}
COLS = ['C_in', 'a0_in', 'C', 'a0', 'eps', 'G0ax_re', 'G0ax_im', 'G1ax_re', 'G1ax_im']


def anchor(Cin, a0, N=None, n=0):
    N = N or (80, 100)[n]
    Mh = Cin*a0
    with contextlib.redirect_stderr(io.StringIO()):
        bg = HC.Fernandes(Mh, a0)
    A, psiH, whH = bg.A, bg.psiH, bg.whH
    MBH = math.exp(psiH)*A.mH
    Mp, ap = Mh/MBH, a0/MBH
    eps = Mp/ap**2
    wS, sK = HC.W_SCHW[n], HC.KERR_SLOPE[n]
    P = HC.Problem(bg, N)
    w0 = P.static_mode(math.exp(psiH)*wS)
    s, _ = P.slope(w0)
    rem0 = w0/(math.exp(psiH)*wS) - 1
    drdchi = math.exp(2*psiH)*(1 + rem0)*(s/w0 - sK*4*whH*math.exp(-psiH)/wS)
    return dict(C_in=Cin, a0_in=a0, C=Mp/ap, a0=ap, eps=eps, G0ax_re=(rem0/eps).real, G0ax_im=(rem0/eps).imag,
                G1ax_re=(drdchi/eps).real, G1ax_im=(drdchi/eps).imag)


def load(n=0):
    return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(OUT[n]))] if OUT[n].exists() else []


if __name__ == '__main__':
    n = 0
    if '--n' in sys.argv:
        i = sys.argv.index('--n'); n = int(sys.argv[i + 1]); del sys.argv[i:i + 2]
    Cs, a0s = [float(v) for v in sys.argv[1].split()], [float(v) for v in sys.argv[2].split()]
    new = not OUT[n].exists()
    with open(OUT[n], 'a', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=COLS)
        if new:
            wr.writeheader()
        for a0 in a0s:
            for C in Cs:
                row = anchor(C, a0, n=n)
                wr.writerow(row)
                fh.flush()
                print(f"(2,2,{n}) C = {row['C']:.4f}, a0 = {row['a0']:.2f}: G0 = {row['G0ax_re']:.4f}{row['G0ax_im']:+.4f}i, "
                      f"dG/dchi = {row['G1ax_re']:.4f}{row['G1ax_im']:+.4f}i", flush=True)
