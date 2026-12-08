"""METRICS for the second and third ringdown modes on the halos (29 Oct 2026): (3,3,0) and the overtone (2,2,1), the inputs
of the PRL's observability figure (a single (2,2,0) shift is absorbed by the Kerr mass and spin; the halo shows only in
the mismatch between modes).  Undepleted ladders at chi_BH = 0.4 and 0.8, three halo masses in the linear regime
(M_halo ~ 1, 0.3, 0.1 M_BH, in that order of priority), polar-led first (the excited branch), then axial-led.
diag_weight.py with DMQNM_LMN set: closure capped at 1/3, conservation rows at w_E = 0.03, 0.01, N_z = 40 and 48 (the
overtone's convergence is checked at M_h ~ 1, not assumed; its other masses at N_z = 40, w_E = 0.01, and Newton's
tolerance 1e-9 since its Gauss-Newton stalls at the ~1e-10 truncation level), the production N_chi.  Same pool and memory gate as run_spin_metrics.py
(one job while the ladders run).  Logs: data/logs/modes_metrics/<ladder>__<solution>__<lmn>__<lead>.log.
usage: python run_modes_metrics.py [l,m,n ...]      (default 3,3,0 2,2,1)"""
import sys
from pathlib import Path

from run_spin_metrics import nchi, pool

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LOGS = REPO/'data'/'logs'/'modes_metrics'
MODES = sys.argv[1:] or ['3,3,0', '2,2,1']
WES = ['0.03', '0.01']
NZS = '40 48'
PICK = {'ladder_undep_chi0.40': (0.4, ['Mh=0.922', 'Mh=0.276', 'Mh=0.092']),
        'ladder_undep_chi0.80': (0.8, ['Mh=0.633', 'Mh=0.185', 'Mh=0.061'])}


def pending():
    LOGS.mkdir(parents=True, exist_ok=True)
    J = []
    for rank in range(3):
        for lmn in MODES:
            for lad, (chi, tags) in PICK.items():
                d = next(p for p in (REPO/'data'/'backgrounds'/lad).iterdir() if tags[rank] + ',' in p.name)
                over = lmn.endswith(',1')                 # the overtone: relaxed tolerance; full N_z/w_E pair only at M_h ~ 1
                nzs, wes = (NZS, WES) if (rank == 0 or not over) else ('40', ['0.01'])
                env = ['env', f'DMQNM_LMN={lmn}'] + (['DMQNM_WTOL=1e-9'] if over else [])
                for lead in (1, 5):
                    log = LOGS/f'{lad}__{d.name}__{lmn.replace(",", "")}__{lead}.log'
                    if log.exists() and log.read_text().count('w/w_Kloc') >= 2*len(wes)*len(nzs.split()):
                        continue
                    J.append((log, [*env, sys.executable, str(HERE/'diag_weight.py'), str(d),
                                    str(nchi(chi)), nzs, str(lead), 'cap', *wes]))
    return J


if __name__ == '__main__':
    print(len(pending()), 'jobs pending', flush=True)
    pool(pending, 'modes METRICS')
