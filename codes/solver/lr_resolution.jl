# Resolution convergence of the linear response df/dMh, dh/dMh at Mh -> 0 (forward difference, Mh = 1e-10).
include("System.jl"); include("Solver.jl")
using DoubleFloats, Printf
solve(Mh) = redirect_stdout(devnull) do
    OneSolution(WBC=Double64(0.01), rh=Double64(0.5), Mh=Double64(Mh), a0=Double64(100.0),
                spin=false, tol=Double64(1e-25), branch=1, ToPrint=false)
end
evalF(a, x, y) = sum(a[n,m]*cos((n-1)*acos(x))*cos(2*(m-1)*y) for n in 1:size(a,1), m in 1:size(a,2))
kerr0, halo = solve(0.0), solve(1e-10)
for (x, y) in ((-0.9, 0.7), (-0.5, 0.7), (0.0, 0.7), (0.5, 1.4))
    X, Y = Double64(x), Double64(y)
    @printf("Nx=%d Ny=%d  x=%+.1f th=%.1f   df/dMh=%+.16e   dh/dMh=%+.16e   dg/dMh=%+.16e\n", Nx, Ny, x, y,
        Float64((evalF(halo[7],X,Y)-evalF(kerr0[7],X,Y))*1e10), Float64((evalF(halo[9],X,Y)-evalF(kerr0[9],X,Y))*1e10),
        Float64((evalF(halo[8],X,Y)-evalF(kerr0[8],X,Y))*1e10))
end
