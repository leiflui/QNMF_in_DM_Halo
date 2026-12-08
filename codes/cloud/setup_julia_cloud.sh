#!/usr/bin/env bash
# Julia for the fixed-spin ladders in Claude's cloud environment (30 Oct 2026), where julialang.org has been blocked
# (403) while GitHub and PyPI work.  Tries, in order, until `julia` runs:
#   1. juliaup from install.julialang.org;
#   2. the official tarball from julialang-s3.julialang.org;
#   3. conda-forge's julia through micromamba (micromamba itself comes from GitHub releases);
#   4. a tarball julia-$JV-linux-x86_64.tar.gz attached to a GitHub release tagged "julia-binary" in this repository
#      (gh release download; the user uploads it if 1-3 are blocked).
# Then the solver environment (codes/solver, resolved with Julia 1.11.6): if pkg.julialang.org is unreachable, Pkg is
# pointed at GitHub (JULIA_PKG_SERVER=""), which serves the General registry, the packages and the JLL artifacts.  Ends
# with the solver's static smoke test.  Writes ~/.julia_cloud_env, which codes/cloud/ladders_cloud.py sources.
# usage (repository root):  bash codes/cloud/setup_julia_cloud.sh
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
JV=1.11.6
ENVF="$HOME/.julia_cloud_env"
export PATH="$HOME/.juliaup/bin:$HOME/julia-$JV/bin:$HOME/micromamba/envs/julia/bin:$PATH"
ok() { command -v julia > /dev/null 2>&1 && julia --version > /dev/null 2>&1; }
log() { echo "[setup_julia] $*"; }

if ! ok; then
  log "1: juliaup"; curl -fsSL --max-time 60 https://install.julialang.org | sh -s -- --yes --default-channel "$JV" \
    && log "juliaup ok" || log "juliaup failed"
fi
if ! ok; then
  log "2: julialang-s3 tarball"
  curl -fL --max-time 600 "https://julialang-s3.julialang.org/bin/linux/x64/${JV%.*}/julia-$JV-linux-x86_64.tar.gz" \
    -o /tmp/julia.tgz && tar -xzf /tmp/julia.tgz -C "$HOME" && log "tarball ok" || log "tarball failed"
fi
if ! ok; then
  log "3: conda-forge via micromamba"
  mkdir -p "$HOME/micromamba/bin"
  curl -fL --max-time 300 https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64 \
    -o "$HOME/micromamba/bin/micromamba" && chmod +x "$HOME/micromamba/bin/micromamba" \
    && MAMBA_ROOT_PREFIX="$HOME/micromamba" "$HOME/micromamba/bin/micromamba" create -y -n julia -c conda-forge "julia>=1.10" \
    && log "conda-forge ok" || log "conda-forge failed"
fi
if ! ok; then
  log "4: GitHub release asset 'julia-binary'"
  (command -v gh > /dev/null && gh release download julia-binary -p "julia-$JV-linux-x86_64.tar.gz" -D /tmp --clobber \
    && tar -xzf "/tmp/julia-$JV-linux-x86_64.tar.gz" -C "$HOME" && log "release asset ok") || log "release asset failed"
fi
if ! ok; then
  log "NO JULIA: all four routes failed.  Ask the user to attach julia-$JV-linux-x86_64.tar.gz to a release tagged"
  log "julia-binary in this repository, then rerun this script."
  exit 2
fi
log "julia: $(command -v julia), $(julia --version)"
if curl -fs --max-time 20 https://pkg.julialang.org/registries > /dev/null; then
  PKGS=default; unset JULIA_PKG_SERVER
else
  PKGS=github; export JULIA_PKG_SERVER=""
fi
log "package source: $PKGS"
{ echo "export PATH=\"$(dirname "$(command -v julia)"):\$PATH\""
  [ "$PKGS" = github ] && echo 'export JULIA_PKG_SERVER=""'; } > "$ENVF"
cd "$REPO/codes/solver"
julia --project=. -e 'using Pkg; try Pkg.instantiate() catch e; @warn "instantiate failed, resolving" e; Pkg.resolve(); Pkg.instantiate() end; Pkg.precompile()' \
  || { log "Pkg failed"; exit 3; }
log "smoke test (static, a few minutes)"
DMQNM_NX=40 DMQNM_NY=1 DMQNM_RUNS=/tmp/dmqnm_smoke julia --project=. smoke.jl | tail -3
log "done; environment in $ENVF"
