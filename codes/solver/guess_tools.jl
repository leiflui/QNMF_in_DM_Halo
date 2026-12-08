# Helpers shared by the continuation / refinement drivers.  Include after System.jl and Solver.jl.
#
# OneSolution returns (and PrintData saves) the fields in M_BH = 1 units: W is divided by M_BH and T, U are multiplied
# by M_BH^2 (Solver.jl, after convergence).  A guess must be in SOLVER units, so undo that before reusing a solution.
# Feeding the rescaled W back (W off by 1/M_BH ~ 0.6 at chi = 0.8) let Newton land on a spurious branch with a broken
# horizon (runs_metrics_v2, M_h = 0.01: dM = -0.09, dk = -0.86, "converged").
using DelimitedFiles, DoubleFloats

# fields in M_BH units + rh/M_BH  ->  guess matrix (6 Nx x Ny) in solver units (rh = 0.5)
function solver_guess(fa, ga, ha, Wa, Ta, Ua, rh_over_MBH; rh=Double64(0.5))
    MBH = rh/Double64(rh_over_MBH)
    return vcat(fa, ga, ha, Wa .* MBH, Ta ./ MBH^2, Ua ./ MBH^2)
end

solver_guess(out) = solver_guess(out[7:12]..., out[2])

function load_guess(dir)
    rd(n) = Double64.(readdlm(joinpath(dir, n*".dat")))
    qts = Double64.(readdlm(joinpath(dir, "qts.dat"), ','))
    return solver_guess(rd("f"), rd("g"), rd("h"), rd("W"), rd("T"), rd("U"), qts[1])
end

# The solver's own error estimates for a returned solution (as OneSolution prints them): M_ADM/M_Komar - 1 on the
# equator and the zeroth-law violation T_H(0)/T_H(pi/2) - 1.  A broken horizon shows up in dk long before anything else.
function error_estimates(out)
    f, g, h, W = fields_from(out[7:10]...)
    rh = Double64(out[2])
    one_, eq = Double64(1), Double64(pi)/2
    dM = grr(one_, eq, f, g, h, W, rh, dx=1)/gtt(one_, eq, f, g, h, W, rh, dx=1) - 1
    Th(th) = f(-one_, th)/sqrt(g(-one_, th)*h(-one_, th))
    dk = Th(Double64(0))/Th(eq) - 1
    return Float64(dM), Float64(dk)
end
