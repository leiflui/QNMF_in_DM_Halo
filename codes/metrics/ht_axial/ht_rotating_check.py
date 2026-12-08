import sys, math, contextlib, io
sys.path.insert(0, sys.argv[1])
import ht_axial_cs as HC
for Mh, a0, j in [(1.001, 100.048, 0.100), (3.005, 100.146, 0.100), (10.054, 100.512, 0.101), (0.100, 100.005, 0.100)]:
    with contextlib.redirect_stderr(io.StringIO()):
        bg = HC.Fernandes(Mh, a0)
    psiH, whH = bg.psiH, bg.whH
    wS, sK = HC.W_SCHW[0], HC.KERR_SLOPE[0]
    P = HC.Problem(bg, 80)
    w0 = P.static_mode(math.exp(psiH)*wS)
    s, _ = P.slope(w0)
    rem0 = w0/(math.exp(psiH)*wS) - 1
    slope = math.exp(2*psiH)*(1 + rem0)*(s/w0 - sK*4*whH*math.exp(-psiH)/wS)     # d rem / d chi_BH
    print(f'Mh={Mh} a0={a0}: rem0 = {rem0:.6e}  d rem/dchi = {slope:.6e}  rem(chi={j}) to O(chi) = {rem0 + slope*j:.6e}', flush=True)
