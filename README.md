# Quasinormal modes of rotating black holes in dark-matter halos

**Paper:** L. Lui and A. K.-W. Chung, *Environmental Études: Quasinormal modes of rotating black holes in astrophysical dark-matter halos*, [arXiv:2612.10179](https://arxiv.org/abs/2612.10179).

> **If you use this code or data, please cite this paper:** [arXiv:2612.10179](https://arxiv.org/abs/2612.10179). A BibTeX entry is given under [Citation](#citation).

Gravitational quasinormal modes (QNMs) of spinning black holes inside dark-matter halos, computed with the spectral METRICS method on fully nonlinear numerical backgrounds. The backgrounds are Fernandes & Cardoso's (2025) rotating black holes in an Einstein-cluster halo (an anisotropic fluid with zero radial pressure), generated with their Julia solver. The halo's matter responds to the perturbation through a Lagrangian-displacement fluid closure, which keeps the perturbation equations consistent with the Bianchi identities. Each mode is compared with the *redshifted local Kerr* mode built from the horizon data, which separates the large but mass-degenerate redshift from the halo's genuine imprint.

## Layout

| Folder | Contents |
|---|---|
| `codes/` | `dmqnm/`: loader for the background solutions. `metrics/`: our METRICS (operator by per-node numerical linearisation, fluid closure, Gauss–Newton eigensolver), the static and slowly rotating benchmarks (`static_fluid/`, `ht_axial/`), validation scripts and the halo run drivers. `scripts/`: semi-analytic static solution, eikonal analysis, ringdown map, light-ring density, figure scripts. `solver/`: Fernandes' `SpinningGalacticBlackHoles` Julia solver (GPL-3.0, upstream commit in `UPSTREAM_COMMIT`) with our drivers (continuation in halo mass at fixed spin, refinement, optional inner cutoff of the density). |
| `data/` | `backgrounds/`: the background solutions we generated (one folder per solution: Chebyshev coefficients `f,g,h,W,T,U.dat`, `qts.dat`, `error.dat`). `tables/`: the CSVs behind the figures and the ringdown map. `solver_scans/`: eikonal scans from the Julia solver. `logs/`: METRICS run logs that the tables and figures are parsed from. |
| `figures/` | Figures of the paper and its Supplemental Material, as PNG and vector PDF. |

## Backgrounds in `data/backgrounds/`

| Folder | What | Use |
|---|---|---|
| `ladder_undep_chi0.40`, `ladder_undep_chi0.80` | Fernandes' undepleted profile at fixed hole spin χ_BH = 0.40 and 0.80, solver a₀ = 100, M_halo/M_BH from 10⁻³ to ~10 (Nx = 200, Ny = 6) | the small-M_halo limit |
| `runs_lib_nx260` | the library's M_h ≈ 10, a₀ ≈ 100 spin sequence refined to Nx = 260, Ny = 8 (χ = 0.17, 0.29, 0.40 so far; 0.64, 0.81, 0.90 running) | production spin sweep |
| `runs_metrics_v3`, `_v5` | χ = 0.8 halos depleted at the ISCO (cut at R_iso = 5.11, (1 − r_c/r)¹²), a₀ ≈ 100 M_BH, M_halo/M_BH from 10⁻⁴ to 1.2; v3 at Nx = 200, Ny = 8, v5 at Nx = 260, Ny = 8 | physical (ISCO-depleted) halos |
| `runs_metrics_v4` | the same chain with the C^∞ cutoff exp(−s/(r/r_c − 1)) at Nx = 200, Ny = 4 | test of the cutoff's smoothness |
| `runs_lib_refine` | library χ = 0.058, 0.116 refined to Nx = 200 | Hartle–Thorne check of the numerical metrics |
| `runs_fhalo_chi0.*` | M_halo ≈ M_BH, a₀ ≈ 100 M_BH at χ = 0, 0.05, 0.10 (Nx = 300) | slow-rotation chain |

Fernandes & Cardoso's own solution library (`Galactic Solutions`, 2.2 GB) is not included. Scripts that need it read `data/Galactic Solutions/` or the directory in the environment variable `DMQNM_DATA`.

## Code

| Topic | Module(s) | Run script → data | Figure |
|---|---|---|---|
| Backgrounds | `dmqnm/background.py` (load, evaluate, horizon and asymptotic quantities, closed-form Kerr); `solver/` (`gen_continuation_spin.jl`: M_h continuation at fixed χ_BH; `gen_refine.jl`: re-solve at higher Nx, Ny; `guess_tools.jl`: error estimates and the guess units) | `solver/*.jl` → `data/backgrounds/` | — |
| METRICS operator and solver | `metrics/metrics_solver.py` (grid, Newton, prolongation, Kerr), `numeric_operator.py` (per-node linearisation; `axis_peel`), `numerical_background.py` (Fernandes series → METRICS coordinates; matter from G/8π; `profile_mask`; closures), `fluid_jets.py` (Lagrangian fluid rows), `static_background.py` (analytic static clusters, Hartle–Thorne) | `check_kerr.py`, `kerr_numeric_convergence.py` → `data/tables/kerr_*.csv` | `fig8_metrics_validation` (a) |
| Static benchmarks | `scripts/axial_qnm_static.py` (1D axial), `metrics/static_fluid/` (1D polar with fluid), `scripts/static_semianalytic.py` (exact static solution, eikonal law) | `literature_metrics.py`, `static_fluid/literature_comparison.py`, `static_fluid/depletion_scan.py` → `literature_axial.csv`, `depletion_scan.csv` | `fig4_literature`, `fig5_isospectrality`, `fig8_metrics_validation` |
| Slow rotation | `metrics/ht_axial/` (Hartle–Thorne master equation, 1D solver), `ht_linear_response.py`, `ht_cardoso_metrics.py`, `ht_julia_compare.py`, `fernandes_validation.py`, `fernandes_static.py` | → `ht_cardoso_*.csv`, `hartle_thorne_slopes.csv`, `lib_slopes_*.csv`, `ht_slopes_fhalo.csv` | `fig7_hartle_thorne`, `fig9_ht_vs_library`, `fig9b_ht_vs_library_nx200`, `fig10_ht_cardoso` |
| Eikonal scaling | `solver/eikonal.jl`, `solver/scaling_study.jl`, `scripts/eikonal_scaling_analysis.py`, `scripts/l2_leftover.py`, `scripts/profile_test.py` | → `data/solver_scans/*.csv`, `static_scaling.csv` | `fig1_qnm_in_halo`, `fig2_scaling`, `fig3_physical_halo` |
| Rotating halos | `metrics/check_halo_fluid.py`, `check_polar_closure.py`, `background_gate.py` | → `rotating_v3_qnm.csv`, `rotating_v5_qnm.csv`, `background_gate_step1.csv` | `fig6_rotating_backgrounds` |
| Ringdown map | `scripts/ringdown_map.py` (redshifted local Kerr for every background; needs `qnm`), `scripts/joint_ringdown_reflection.py` + `ringdown_fisher.py` (X-ray spin vs ringdown spin) | → `ringdown_map.csv`, `joint_rd_xray.csv` | — |
| (2,2,0) fitting formula | `scripts/fit_halo_220.py`: M_BH ω = Λ_M ω_Kerr(Λ_χ χ_BH)[1 + ε G], with Λ_M, Λ_χ fitted from the backgrounds and the remainder G = Σ g_nm t^n C^m + g (100 M_BH/a0 − 1) per sector; exact axial-led G and dG/dχ at χ_BH = 0 enter as anchors (`scripts/halo_220_static_anchors.py`, Hartle–Thorne master equation on a complex contour, `metrics/ht_axial/ht_axial_cs.py`); form chosen by the smallest worst held-out error among those with reduced χ² < 1 | `solver/` ladders via `metrics/queue_ladders_v2.sh` (χ = 0.1–0.9, a0 = 100 and 300 M_BH), METRICS via `metrics/run_spin_metrics.py` → `data/logs/spin_metrics/` | `fig_fit_halo_220`, `notes/halo_220_fit_tables.tex` |
| End Matter (validation) | `scripts/fig_endmatter.py`: (a) Kerr against Leaver; (b) static halo against Cardoso/Pezzella; (c) Hartle–Thorne slope on their halo, METRICS against the 1D benchmark; (d) the numerical rotating metrics against Hartle–Thorne on Fernandes' halo | the tables listed in the script | `fig_endmatter_validation` |
| Small-M_halo limit | `metrics/diag_weight.py` (weight of the fluid rows), `diag_floor.py` (closure and peel diagnostics), `run_ladder_weighted.py` (the ladders), `scripts/lightring_density.py` (δ_LR) | → `data/logs/ladder_weighted/`, `ladder_metrics.csv` | `fig_small_mhalo_main`, `fig_small_mhalo_total` (`scripts/small_mhalo_figure.py`) |

Apart from Fig. 1 (`fig1*`, drawn by the scripts above), the figures in `figures/` (PNG and PDF) were drawn by the project's figure notebook (`DM_QNMs_figures.ipynb`, not included), which reads the same tables and carries the final formatting. The `make_figure*.py` scripts above are the September originals; they write the same figures 1–10 as PNG in an earlier style and would overwrite the notebook versions.

Units G = c = 1. In `codes/` the hole's Smarr mass M_BH = 1 unless stated; the Julia solver works with r_H = 1/2.

## Reproducing

Python 3.10+ with `numpy`, `scipy`, `mpmath`, `sympy`, `matplotlib`, and `qnm` for the Kerr reference modes. Julia 1.10 with the packages in `codes/solver/Project.toml`. Wolfram Language for the `.wls` derivations.

```bash
cd codes/solver && julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

A background at fixed spin (here the χ = 0.4 undepleted ladder):

```bash
cd codes/solver && DMQNM_CHI=0.4 DMQNM_A0=100 DMQNM_NX=200 DMQNM_NY=6 DMQNM_MHS=0.001,0.003,0.01,0.03,0.1,0.3,1,3,10 DMQNM_RUNS=../../data/backgrounds/ladder_undep_chi0.40 julia --project=. gen_continuation_spin.jl
```

METRICS on one background, (2,2,0) axial-led (lead 5) or polar-led (lead 1), against the redshifted local Kerr mode, scanning the weight of the fluid rows:

```bash
python codes/metrics/diag_weight.py "data/backgrounds/runs_lib_nx260/j=0.401, Mh=9.491, a0=94.698, Nx=260, Ny=8" 8 "40 48" 5 cap 0.1 0.03 0.01
```

Figures (from the repository root):

```bash
python codes/scripts/make_figures_fluid.py && python codes/scripts/make_figure_hartle_thorne.py && python codes/scripts/make_figure_ht_cardoso.py
```

The equation generator behind `codes/metrics/eqs_2033_coeffs.json` is A. K.-W. Chung's notebook `Kerr_Eq_2033.nb`, which is not included; the halo runs use the numerical operator (`numeric_operator.py`) and do not need it.

## Running on a cloud VM

The fixed-spin ladders and their METRICS runs are independent single-core jobs (about 3 GB per ladder, 4.5 GB per METRICS
job), so they parallelise across a large machine. On a Linux VM with at least 32 vCPUs and 128 GB (e.g. AWS m7i.8xlarge,
GCP n2-standard-32, Azure D32s v5; Ubuntu 22.04 or 24.04):

```bash
git clone git@github.com:leiflui/QNMF_in_DM_Halo.git && cd QNMF_in_DM_Halo
bash codes/cloud/setup.sh        # Julia 1.11.6 + solver environment, Python venv, two quick checks (~20 min)
tmux new -s halo                 # keeps the runs alive if the SSH connection drops
bash codes/cloud/run_all.sh      # 11 ladders at once, METRICS pools, the chi = 0.9 angular spot check
```

Progress: `tail -f data/logs/queue_spin_ladders.out`, `data/logs/run_spin_metrics.out`, `data/logs/run_polar_closure.out`.
Expected wall time: about 12 h for the ladders and about 6 h more for METRICS. Then commit `data/backgrounds/`,
`data/logs/` and push, or copy them back.

## Citation

If you use this code or data, please cite [arXiv:2612.10179](https://arxiv.org/abs/2612.10179):

```bibtex
@article{Lui_Chung_2026,
  author        = {Lui, Leif and Chung, Adrian Ka-Wai},
  title         = {{Environmental \'Etudes: Quasinormal modes of rotating black holes in astrophysical dark-matter halos}},
  eprint        = {2612.10179},
  archivePrefix = {arXiv},
  year          = {2026}
}
```

## Licence

The code in this repository is released under the MIT License (see `LICENSE`), except `codes/solver/`. That folder
contains the background solver of Fernandes & Cardoso, with our modifications and driver scripts, and is distributed
under the GNU General Public License v3.0 (see `codes/solver/LICENSE`).
