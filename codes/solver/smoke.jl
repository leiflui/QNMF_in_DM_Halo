# Smoke test: the upstream SolNoGuess example (a0=100, Mh=10, rH=0.5, Omega_H rH^2 = 0.01).
include("System.jl")
include("Solver.jl")
using DoubleFloats
t = @elapsed out = OneSolution(WBC=Double64(0.01), rh=Double64(0.5), Mh=Double64(10.0), a0=Double64(100.0),
                               spin=false, tol=Double64(1e-10), branch=1, ToPrint=false)
println("\nSMOKE: converged=", out !== nothing && out[1], "  wall=", round(t, digits=1), " s")
