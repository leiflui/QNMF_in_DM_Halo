"""Is the METRICS error floor set by floating-point cancellation in the equation coefficients?

Schwarzschild (l, m, n) = (2, 2, 0), angular resolution fixed (Nchi = 2; the l's decouple exactly), radial resolution
Nz varied.  The same operator is built twice: coefficients evaluated in double, and in mpmath at `dps` digits
(rounded to double afterwards; everything downstream, including Newton, stays in double).

usage: python precision_test.py [dps] [Nz ...]
"""
import sys
import time

import numpy as np

from metrics_solver import Equations, Grid, kerr, newton, quadratic_operator

dps = int(sys.argv[1]) if len(sys.argv) > 1 else 40
Nzs = [int(n) for n in sys.argv[2:]] or [8, 12, 16, 20, 26, 32]
ref = 0.373671684418 - 0.088962315689j
eqs, bg = Equations(), kerr(0.0)
print(f'Schwarzschild l = 2, Nchi = 2;  |w - Leaver| with coefficients in double vs in {dps}-digit mpmath')
for sector, lead in (('even', 1), ('odd', 5)):
    for Nz in Nzs:
        g = Grid(Nz=Nz, Nchi=2, m=2, sector=sector)
        out = []
        for prec in (None, dps):
            t0 = time.time()
            w, v, h = newton(*quadratic_operator(eqs, bg, g, dps=prec), g, ref*1.01, lead=lead)
            out.append((abs(w - ref), time.time() - t0))
        print(f"  {'polar' if lead == 1 else 'axial'}  Nz = {Nz:2d}   double: {out[0][0]:.2e}   mp: {out[1][0]:.2e}"
              f"   (mp build + solve {out[1][1]:.0f} s)", flush=True)
