#!/usr/bin/env bash
# Ringdown parameter estimation for Fig. 4 of the halo PRL, in Claude's cloud environment (29 Oct 2026): 4 cores, 16 GB,
# no swap.  Four injection-recovery runs (codes/pe/ringdown_pe.py), one per core, ~270 MB each, ~30-60 min each:
#   CE_halo, CE_kerr     GW250114-like remnant in Cosmic Explorer, rho = 100, recovered with the halo model / plain Kerr
#   LISA_halo, LISA_kerr 2e6 M_sun (detector frame) LISA merger, rho = 1000
# Python 3.11 via uv with numpy 1.26.4 / scipy 1.13.1 (as the METRICS runs), qnm 0.4.4, bilby 2.3.0 and dynesty < 3
# (bilby 2.3.0 imports dynesty.nestedsamplers, which dynesty 3 removed).  The CE/ET noise curves are read from
# data/pe/psd_*.txt, so LALSuite is not needed.  Logs: data/pe/logs/<case>.out.  The runs start in the background, so
# the calling session must stay attended until all four data/pe/<case>_summary.json exist.
# Since 30 Oct 2026 the cases are arguments (default: the four of Fig. 4), e.g. the X-ray and Sgr A* set:
#   bash codes/cloud/run_pe_cloud.sh XR_CE_kerr XR_LISA_kerr SGRA_BH10_kerr SGRA_BH10_halo SGRA_IMBH_kerr SGRA_IMBH_halo
# and, once all have a summary, combine them with the electromagnetic information:
#   .venvpe/bin/python codes/pe/combine_em.py
# usage (repository root):  bash codes/cloud/run_pe_cloud.sh [case ...]
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
export PATH="$HOME/.local/bin:$PATH"
command -v uv > /dev/null || python3 -m pip install --user --break-system-packages uv || python3 -m pip install --user uv
VENV="$REPO/.venvpe"
if [ ! -x "$VENV/bin/python" ]; then
  uv venv --python 3.11 "$VENV"
  uv pip install --python "$VENV/bin/python" numpy==1.26.4 scipy==1.13.1 qnm==0.4.4 bilby==2.3.0 "dynesty<3"
fi
PY="$VENV/bin/python"
"$PY" -c "import bilby, dynesty, qnm; print('bilby', bilby.__version__, 'dynesty', dynesty.__version__)"
mkdir -p data/pe/logs
CASES=("$@"); [ ${#CASES[@]} -eq 0 ] && CASES=(CE_halo CE_kerr LISA_halo LISA_kerr)
for case in "${CASES[@]}"; do
  if [ -f "data/pe/${case}_summary.json" ] && ! grep -q '"test": true' "data/pe/${case}_summary.json"; then
    echo "$case done already"; continue
  fi
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nohup "$PY" codes/pe/ringdown_pe.py "$case" \
      > "data/pe/logs/${case}.out" 2>&1 &
  echo "$case started, pid $!"
done
