# Feasibility: does the solver converge for small halos, and do deviations from Kerr scale linearly?
include("System.jl")
include("Solver.jl")
using DoubleFloats, Printf
redirect = devnull
rows = []
for Mh in (1e-3, 1e-2, 1e-1, 1.0, 10.0)
    t = @elapsed out = redirect_stdout(redirect) do
        OneSolution(WBC=Double64(0.01), rh=Double64(0.5), Mh=Double64(Mh), a0=Double64(100.0),
                    spin=false, tol=Double64(1e-12), branch=1, ToPrint=false)
    end
    if out === nothing
        @printf("Mh=%-6g  DID NOT CONVERGE (%.1f s)\n", Mh, t); continue
    end
    ok, rh, Mhalo, Mhg, a0, Ωh, fa, ga, ha, Wa, Ta, Ua = out
    push!(rows, (Mh, Float64(Mhalo), Float64(a0), Float64(rh), Float64(Ωh), t))
end
println("\n  Mh_in    Mhalo/MBH     a0/MBH     C=Mhalo/a0     rh/MBH        Omega_H*MBH   wall[s]")
for (Mh, Mhalo, a0, rh, Ωh, t) in rows
    @printf("%7g  %11.4e  %9.4f  %12.5e  %12.9f  %12.9f  %6.1f\n", Mh, Mhalo, a0, Mhalo/a0, rh, Ωh, t)
end
