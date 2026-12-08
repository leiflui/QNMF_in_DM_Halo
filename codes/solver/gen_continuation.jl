# Continuation in the halo mass for a depleted spinning background (Newton from Kerr diverges at finite M_h with a
# cutoff).  Each step starts from the previous solution; the last step is saved (ToPrint) under DMQNM_RUNS.
#   DMQNM_CHI, DMQNM_A0, DMQNM_RCUT, DMQNM_NX, DMQNM_NY, DMQNM_RUNS as in gen_background.jl;
#   DMQNM_MHS = comma list of M_h (solver units), increasing.
include("System.jl"); include("Solver.jl"); include("eikonal.jl"); include("guess_tools.jl")
using Printf
chi = parse(Float64, get(ENV, "DMQNM_CHI", "0.8"))
a0  = parse(Float64, get(ENV, "DMQNM_A0", "166.67"))
Mhs = parse.(Float64, split(get(ENV, "DMQNM_MHS", "0.001,0.01,0.1,0.3,1.0,1.6667"), ","))
@printf("continuation chi=%.4f a0=%.3f RCUT=%.4f Nx=%d Ny=%d  Mh steps %s\n", chi, a0, RCUT, Nx, Ny, string(Mhs)); flush(stdout)
guess = nothing
for (i, Mh) in enumerate(Mhs)
    t0 = time()
    out = redirect_stdout(devnull) do
        OneSolution(WBC=Double64(chi), rh=Double64(0.5), Mh=Double64(Mh), a0=Double64(a0), spin=(chi != 0),
                    tol=Double64(1e-22), branch=1, ToPrint=true, guess=guess)   # save every converged step
    end
    if out === nothing
        @printf("step %d Mh=%.4g: did not converge (%.0f s) - stopping\n", i, Mh, time() - t0); flush(stdout)
        break
    end
    global guess = solver_guess(out)      # back to solver units (OneSolution returns W/M_BH); guess_tools.jl
    @printf("step %d Mh=%.4g: converged in %.0f s; Mhalo/M_BH=%.6f a0=%.3f\n", i, Mh, time() - t0, Float64(out[3]), Float64(out[5])); flush(stdout)
end
