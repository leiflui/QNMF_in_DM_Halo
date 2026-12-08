"""Static beyond-redshift halo shift per unit C over halo size a0 (Cardoso/Pezzella profile, axial, 1D code
scripts/axial_qnm_static.py, recipe of inputs.HALO_STATIC: shift = (w/e^{psi_H} - w0)/C at C = 1e-3, N = 130).

The dense collocation solve loses precision for a0 >~ 500 (l = 2: N = 100/130/160/200/250 scatter by 1e-4 at a0 = 1000;
l = 3 stays converged to 1e-6 up to a0 = 1000).  a0 * shift tends to a constant (the 1/a0 law), so for a0 >= 500 we use
    a0 * shift = k0 + k1/a0 + k2/a0^2,
fitted to the converged points a0 = 50 ... 300.  Checks against independent high-N solves (N = 200): l = 2, a0 = 500 and
1000; l = 3, a0 = 500 and 1000 (printed).  Output: data/halo_static_scan.json ("l,a0" -> [Re, Im, flag]); flag 0 =
computed, 1 = asymptotic fit.  usage: python halo_scan_fit.py <scan json from the a0 run>"""
import json
import sys
from pathlib import Path

import numpy as np

raw = json.loads(Path(sys.argv[1]).read_text())
CHECK = {(2, 500.0): 0.50135 + 0.16199j, (2, 1000.0): 0.50344 + 0.16448j,     # N = 200, a0 * shift
         (3, 500.0): 0.67930 + 0.18137j, (3, 1000.0): 0.68256 + 0.18268j}
FIT_A0 = (50.0, 70.0, 100.0, 200.0, 300.0)
OUT_A0 = (20.0, 30.0, 50.0, 70.0, 100.0, 200.0, 300.0, 500.0, 1000.0, 2000.0, 5000.0, 1e4, 1e5, 1e6)
out = {}
for l in (2, 3):
    x = np.array([1/a for a in FIT_A0])
    y = np.array([a*complex(*raw[f'{l},{a}'][:2]) for a in FIT_A0])
    V = np.vander(x, 3, increasing=True)
    k = np.linalg.lstsq(V, y.real, rcond=None)[0] + 1j*np.linalg.lstsq(V, y.imag, rcond=None)[0]
    print(f'l={l}: a0*shift -> {k[0]:+.5f}  + ({k[1]:+.3f})/a0 + ({k[2]:+.2f})/a0^2')
    for (ll, a0), v in CHECK.items():
        if ll == l:
            fit = k[0] + k[1]/a0 + k[2]/a0**2
            print(f'   check a0={a0:5.0f}: fit {fit:+.5f}  high-N {v:+.5f}  rel diff {abs(fit - v)/abs(v):.1e}')
    for a0 in OUT_A0:
        if a0 < 500:
            w, flag = complex(*raw[f'{l},{a0}'][:2]), 0
        else:
            w, flag = (k[0] + k[1]/a0 + k[2]/a0**2)/a0, 1
        out[f'{l},{a0}'] = [w.real, w.imag, flag]
dest = Path(__file__).resolve().parent/'data'/'halo_static_scan.json'
dest.parent.mkdir(exist_ok=True)
dest.write_text(json.dumps(out, indent=1))
print('wrote', dest)
