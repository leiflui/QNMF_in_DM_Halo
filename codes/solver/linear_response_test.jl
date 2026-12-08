# Is dg/dMh at Mh -> 0 well defined?  Fixed solver inputs (rH, Omega_H rH^2, a0), so every solution
# shares the x = 1 - 2 rH/r grid: comparing at fixed x maps horizon to horizon.  f, g, h are
# dimensionless and untouched by the M_BH rescaling, so they are compared directly, in Double64.
include("System.jl")
include("Solver.jl")
using DoubleFloats, Printf
solve(Mh) = redirect_stdout(devnull) do
    OneSolution(WBC=Double64(0.01), rh=Double64(0.5), Mh=Double64(Mh), a0=Double64(100.0),
                spin=false, tol=Double64(1e-25), branch=1, ToPrint=false)
end
function evalF(a, x, y)                       # sum c[n,m] T_n(x) cos(2 m y), full weight
    s = zero(Double64)
    for n in 1:size(a,1), m in 1:size(a,2)
        s += a[n,m] * cos((n-1)*acos(x)) * cos(2*(m-1)*y)
    end
    s
end
base = solve(0.0)                             # Mh = 0: the solver's own Kerr
@printf("Mh=0 solve: Mhalo/MBH = %.3e (should be 0)\n\n", Float64(base[3]))
pts = [(Double64(-0.9), Double64(0.7)), (Double64(-0.5), Double64(0.7)), (Double64(0.0), Double64(0.7)),
       (Double64(0.5), Double64(1.4))]
@printf("%9s", "Mh")
for (x,y) in pts; @printf("   df/dMh @x=%+.1f,th=%.1f", Float64(x), Float64(y)); end
@printf("   dh/dMh @x=-0.5\n")
ref = nothing
for Mh in (1e-10, 1e-6, 1e-3, 1e-2, 1e-1, 1.0)
    s = solve(Mh)
    df = [ (evalF(s[7], x, y) - evalF(base[7], x, y))/Double64(Mh) for (x,y) in pts ]
    dh = (evalF(s[9], pts[2]...) - evalF(base[9], pts[2]...))/Double64(Mh)
    @printf("%9.0e", Mh); for d in df; @printf("   %+26.18e", Float64(d)); end
    @printf("   %+.15e\n", Float64(dh))
end
