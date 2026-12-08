# Mass continuation for a depleted spinning background at FIXED hole spin chi_BH (the input WBC = J/M^2 uses the total
# mass, so at fixed WBC chi_BH drifts upward with M_h).  At each M_h step: solve from the previous solution, measure
# chi_BH, rescale WBC by chi_target/chi_BH and re-solve until |chi_BH - chi_target| < DMQNM_CHITOL.
#
# Every solve is checked (25 Sep 2026, after a silent failure): nlsolve's flag must be set AND the solver's own error
# estimates |M_ADM/M_Komar - 1|, |T_H(0)/T_H(pi/2) - 1| must be below DMQNM_ERRTOL (default 1e-4; truncation error alone
# is ~1e-5 at Nx = 60 and grows with M_h, so do not set it near that).  nlsolve can report convergence on a
# spurious branch with a broken horizon (dk = -0.86).  A failed step is retried after inserting the geometric mean of
# the last good M_h and the target (at most 4 times in a row).  Guesses are converted back to solver units
# (guess_tools.jl): OneSolution returns W / M_BH, and reusing that as a guess is what put Newton on the bad branch.
#
# Spin control (26 Sep): the first WBC of a step is predicted from WBC = chi_t (M_BH/M_tot)^2 times the correction
# factor of the last accepted step, with M_halo/M_BH extrapolated linearly in M_h (at M_h = 0.1 this predicted 0.7298
# against 0.72993).  After two solves the update is a secant; the plain ratio update W <- W chi_t/chi converged too
# slowly (0.894, 0.834, ... at M_h = 0.3) and would have exhausted the iterations.
#
# Each solve saves to <DMQNM_RUNS>_tmp; the accepted one is moved to DMQNM_RUNS.
#   DMQNM_CHI (target chi_BH), DMQNM_A0, DMQNM_RCUT, DMQNM_CUTPOW, DMQNM_NX, DMQNM_NY, DMQNM_RUNS, DMQNM_MHS (comma list),
#   optional restart: DMQNM_GUESS (saved solution dir), DMQNM_WBC0 (its WBC), DMQNM_MH0 (its input M_h).
include("System.jl"); include("Solver.jl"); include("eikonal.jl"); include("guess_tools.jl")
using Printf
chi_t  = parse(Float64, get(ENV, "DMQNM_CHI", "0.8"))
a0     = parse(Float64, get(ENV, "DMQNM_A0", "166.67"))
tol    = parse(Float64, get(ENV, "DMQNM_CHITOL", "1e-3"))
errtol = parse(Float64, get(ENV, "DMQNM_ERRTOL", "1e-4"))   # spurious branch: dk ~ 0.1-1; truncation: <~1e-5 at Nx = 60
Mhs    = parse.(Float64, split(get(ENV, "DMQNM_MHS", "0.001,0.01,0.1,0.3,0.8,1.2,1.6667,2.5"), ","))
RUNS   = get(ENV, "DMQNM_RUNS", "runs")
TMP    = RUNS*"_tmp"
guess  = haskey(ENV, "DMQNM_GUESS") ? load_guess(ENV["DMQNM_GUESS"]) : nothing
WBC    = parse(Float64, get(ENV, "DMQNM_WBC0", string(chi_t)))
Mh_ok  = parse(Float64, get(ENV, "DMQNM_MH0", "0"))
q_ok   = parse(Float64, get(ENV, "DMQNM_Q0", "0"))        # M_halo/M_BH of the restart solution (0: unknown)
maxit  = parse(Int, get(ENV, "DMQNM_SPINIT", "6"))
# first WBC for a step at Mh, from the last accepted (Mh_ok, q_ok, WBC)
function predict_wbc(Mh)
    (Mh_ok > 0 && q_ok > 0) || return WBC
    q = q_ok*Mh/Mh_ok
    return WBC*((1 + q_ok)/(1 + q))^2
end
@printf("fixed-spin continuation chi_BH=%.4f a0=%.3f RCUT=%.4f CUTPOW=%d Nx=%d Ny=%d errtol=%.0e  Mh steps %s  (start: %s)\n",
        chi_t, a0, RCUT, CUTPOW, Nx, Ny, errtol, string(Mhs), get(ENV, "DMQNM_GUESS", "Kerr")); flush(stdout)

function solve_once(Mh, WBC, guess)
    rm(TMP; force=true, recursive=true)
    ENV["DMQNM_RUNS"] = TMP
    OneSolution(WBC=Double64(WBC), rh=Double64(0.5), Mh=Double64(Mh), a0=Double64(a0), spin=true,
                tol=Double64(1e-22), branch=1, ToPrint=true, guess=guess)
end

queue, fails = copy(Mhs), 0
while !isempty(queue)
    Mh = queue[1]
    t0 = time()
    ok, W_try, g_try = false, predict_wbc(Mh), guess
    hist = Tuple{Float64,Float64}[]
    q_try = 0.0
    for it in 1:maxit
        out = solve_once(Mh, W_try, g_try)
        if out === nothing || !out[1]
            @printf("  Mh=%.4g WBC=%.6f: nlsolve did not converge\n", Mh, W_try); flush(stdout)
            break
        end
        dM, dk = error_estimates(out)
        f, g, h, W = fields_from(out[7:10]...)
        chi = Float64(bh_spin(f, W, out[2]))
        @printf("  Mh=%.4g WBC=%.6f -> chi_BH=%.6f  dM=%.1e dk=%.1e\n", Mh, W_try, chi, dM, dk); flush(stdout)
        if max(abs(dM), abs(dk)) > errtol
            @printf("  rejected: error estimates above %.0e (spurious branch)\n", errtol); flush(stdout)
            break
        end
        g_try = solver_guess(out)
        q_try = Float64(out[3])
        push!(hist, (W_try, chi))
        if abs(chi - chi_t) < tol
            ok = true
            break
        end
        if length(hist) >= 2
            (W0, c0), (W1, c1) = hist[end-1], hist[end]
            W_try = W1 + (chi_t - c1)*(W1 - W0)/(c1 - c0)
        else
            W_try = W_try*chi_t/chi
        end
    end
    if ok
        mkpath(RUNS)
        for d in readdir(TMP)
            mv(joinpath(TMP, d), joinpath(RUNS, d); force=true)
            @printf("  saved %s\n", d)
        end
        global WBC, guess, Mh_ok, q_ok, fails = W_try, g_try, Mh, q_try, 0
        popfirst!(queue)
        @printf("step Mh=%.4g: converged in %.0f s; WBC=%.6f\n", Mh, time() - t0, WBC); flush(stdout)
    else
        global fails += 1
        if fails > 4
            @printf("step Mh=%.4g: failed %d times - stopping\n", Mh, fails); flush(stdout)
            break
        end
        mid = Mh_ok > 0 ? sqrt(Mh_ok*Mh) : Mh/3
        pushfirst!(queue, mid)
        @printf("step Mh=%.4g failed (%.0f s); inserting Mh=%.4g\n", Mh, time() - t0, mid); flush(stdout)
    end
end
rm(TMP; force=true, recursive=true)
