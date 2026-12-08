"""Which peeling exponents (rhoI at infinity, rhoH at the horizon) give spectral convergence? Schwarzschild l=2."""
import sys, time
import numpy as np
from metrics_solver import Equations, Grid, kerr, newton, quadratic_operator
eqs = Equations(); bg = kerr(0.0)
ref = 0.373671684418 - 0.088962315689j
rhoIs = [float(v) for v in sys.argv[1].split(',')]; rhoHs = [float(v) for v in sys.argv[2].split(',')]
Ns = [int(v) for v in sys.argv[3].split(',')]
for rhoI in rhoIs:
    for rhoH in rhoHs:
        line = f'rhoI={rhoI:g} rhoH={rhoH:g} |'
        for sector, lead in (('even', 1), ('odd', 5)):
            errs = []
            for N in Ns:
                g = Grid(Nz=N, Nchi=N, m=2, sector=sector)
                D0, D1, D2 = quadratic_operator(eqs, bg, g, rhoH=rhoH, rhoI=rhoI)
                w, v, h = newton(D0, D1, D2, g, ref*1.01, lead=lead)
                errs.append(abs(w - ref))
            line += f" {'polar' if lead == 1 else 'axial'}: " + ' '.join(f'{e:.1e}' for e in errs) + ' |'
        print(line, flush=True)
