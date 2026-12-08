# Generate and save one spinning galactic-BH background (optionally depleted inside RCUT) for METRICS.
#   DMQNM_CHI (WBC, J/M^2 input), DMQNM_MH, DMQNM_A0 (solver units, rh = 0.5), DMQNM_RCUT (isotropic r, 0 = none),
#   DMQNM_NX / DMQNM_NY (System.jl), DMQNM_RUNS (output root).  Writes f,g,h,W,T,U.dat + qts/error.dat.
include("System.jl"); include("Solver.jl")
using Printf
chi = parse(Float64, get(ENV, "DMQNM_CHI", "0.8"))
Mh  = parse(Float64, get(ENV, "DMQNM_MH", "0"))
a0  = parse(Float64, get(ENV, "DMQNM_A0", "100"))
@printf("chi=%.4f Mh=%.4f a0=%.4f RCUT=%.4f Nx=%d Ny=%d\n", chi, Mh, a0, RCUT, Nx, Ny)
t0 = time()
out = OneSolution(WBC=Double64(chi), rh=Double64(0.5), Mh=Double64(Mh), a0=Double64(a0), spin=(chi != 0),
                  tol=Double64(1e-22), branch=1, ToPrint=true)
@printf("done in %.0f s; converged = %s\n", time() - t0, string(out === nothing ? false : out[1]))
