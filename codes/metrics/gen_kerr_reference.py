"""Kerr reference frequencies for the METRICS seeds and checks (29 Oct 2026): kerr_<lmn>_reference.txt, the same format as
kerr_220_reference.txt (a, Re M omega, Im M omega; qnm package, Leaver's method), on a = 0 ... 0.95 in steps of 0.05.
Run with ~/anaconda3/envs/pulsar_plunge/bin/python (qnm).   usage: python gen_kerr_reference.py [l,m,n ...]  (default 3,3,0 2,2,1)"""
import sys
from pathlib import Path

import numpy as np
import qnm

HERE = Path(__file__).resolve().parent
modes = [tuple(int(v) for v in s.split(',')) for s in sys.argv[1:]] or [(3, 3, 0), (2, 2, 1)]
spins = np.round(np.arange(0, 0.951, 0.05), 2)
for l, m, n in modes:
    seq = qnm.modes_cache(s=-2, l=l, m=m, n=n)
    rows = [(a, *(lambda w: (w.real, w.imag))(seq(a=a)[0])) for a in spins]
    out = HERE/f'kerr_{l}{m}{n}_reference.txt'
    np.savetxt(out, rows, header=f'a  Re(M omega)  Im(M omega)   [qnm {qnm.__version__}, Leaver, s=-2 l={l} m={m} n={n}]')
    print(f'wrote {out.name}: a=0 {rows[0][1]:.8f}{rows[0][2]:+.8f}i, a=0.8 {rows[16][1]:.8f}{rows[16][2]:+.8f}i')
