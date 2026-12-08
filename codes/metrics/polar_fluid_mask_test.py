"""Does masking the fluid where the prescribed density vanishes remove the polar-fluid scatter on the Nx = 200, Ny = 8
backgrounds?  Polar-led (2,2), fluid closure only, for several mask thresholds eta (0 = no mask), against the same-grid
redshifted local Kerr reference (printed by check_halo_fluid.py; identical for every Nz at Nchi = 10 to 1e-10).
usage: python polar_fluid_mask_test.py <solution dir> w_ref "Nz[,Nchi] ..." "eta ..." [RCUT CUTPOW]   (Nchi default 10)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmqnm.background import load  # noqa: E402
from metrics_solver import Grid, newton  # noqa: E402
import numerical_background as nb  # noqa: E402
import numeric_operator as no  # noqa: E402

sol = load(Path(sys.argv[1]))
wK = complex(sys.argv[2].replace(' ', ''))
grids = [tuple(int(v) for v in (t + ',10').split(',')[:2]) for t in sys.argv[3].split()]
etas = [float(t) for t in sys.argv[4].split()]
rcut, cutpow = (float(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (5.11, 12)
print(f'{sol.name}: w_Kloc = {wK:.10f}', flush=True)
for eta in etas:
    mask = nb.profile_mask(sol, rcut, cutpow, eta) if eta > 0 else None
    bg = nb.from_solution(sol, fluid=nb.matter_from_metric('ratio', mask=mask))
    for Nz, Nchi in grids:
        g = Grid(Nz, Nchi, 2, 'even', nfun=9)
        w, v, h = newton(*no.operator(bg, g, fluid=True), g, wK, lead=1, wtol=1e-10, maxit=40)
        print(f'  eta={eta:.0e} (Nz,Nchi)=({Nz},{Nchi}) polar fluid: w/w_Kloc - 1 = {w/wK - 1:+.4e}  its={len(h)} |f|={h[-1][1]:.1e}',
              flush=True)
