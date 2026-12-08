# Re-solve a saved background at a higher resolution, using it as the Newton guess.  OneSolution zero-pads the
# coefficient arrays, which is exact prolongation.  Built because Ny = 4 leaves an angular-truncation floor
# (~1e-8 fake G/8pi near the hole at chi = 0.8; Documentation/metrics_solver.md section 11) and a cold Ny = 8
# continuation is too slow.  The hole spin moves by only the truncation error, so no spin control is needed.
#   DMQNM_GUESS (saved solution dir), DMQNM_WBC, DMQNM_MH, DMQNM_A0 (solver inputs, as in the original run),
#   DMQNM_RCUT, DMQNM_CUTPOW, DMQNM_NX, DMQNM_NY, DMQNM_RUNS.
include("System.jl"); include("Solver.jl"); include("eikonal.jl"); include("guess_tools.jl")
using Printf, DelimitedFiles
src = ENV["DMQNM_GUESS"]
WBC = parse(Float64, ENV["DMQNM_WBC"])
Mh  = parse(Float64, ENV["DMQNM_MH"])
a0  = parse(Float64, ENV["DMQNM_A0"])
guess = load_guess(src)          # back to solver units (saved W is W/M_BH; guess_tools.jl)
@printf("refine %s -> Nx=%d Ny=%d  (WBC=%.6f Mh=%.6g a0=%.3f RCUT=%.4f CUTPOW=%d)\n", basename(src), Nx, Ny, WBC, Mh, a0,
        RCUT, CUTPOW); flush(stdout)
t0 = time()
out = OneSolution(WBC=Double64(WBC), rh=Double64(0.5), Mh=Double64(Mh), a0=Double64(a0), spin=true,
                  tol=Double64(1e-22), branch=1, ToPrint=true, guess=guess)
if out === nothing || !out[1]
    @printf("did not converge (%.0f s)\n", time() - t0)
else
    f, g, h, W = fields_from(out[7:10]...)
    dM, dk = error_estimates(out)
    @printf("done in %.0f s; chi_BH=%.6f Mhalo/M_BH=%.6f  dM=%.1e dk=%.1e%s\n", time() - t0, Float64(bh_spin(f, W, out[2])),
            Float64(out[3]), dM, dk, max(abs(dM), abs(dk)) > 1e-4 ? "  REJECT: spurious branch" : "")
end
