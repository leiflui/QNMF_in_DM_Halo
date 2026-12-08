# ln(lambda/Omega) and ln(Omega) vs compactness at finite halo mass (static, a0 = 100):
# does the C -> 0 slope connect to the library's C = 0.1 value?
include("System.jl"); include("Solver.jl"); include("eikonal.jl")
using Printf
solve(Mh) = redirect_stdout(devnull) do
    OneSolution(WBC=Double64(0), rh=Double64(0.5), Mh=Double64(Mh), a0=Double64(100), spin=false,
                tol=Double64(1e-25), branch=1, ToPrint=false)
end
S = 1/(3*sqrt(Double64(3)))
for Mh in (0.01, 0.1, 0.3, 1.0, 3.0, 10.0)
    out = solve(Mh); f, g, h, W = fields_from(out[7:10]...)
    lr = pro_retro(lightrings(f, g, h, W, out[2]))[1]
    C = Float64(out[3]/out[5])
    @printf("Nx=%d C=%.6f  dlnOmega=%+.8f (/C=%+.5f)  dlnlambda=%+.8f (/C=%+.5f)  dln(l/O)=%+.6e (/C=%+.5f)\n", Nx, C,
            Float64(log(abs(lr.Omega)/S)), Float64(log(abs(lr.Omega)/S))/C,
            Float64(log(lr.lambda/S)), Float64(log(lr.lambda/S))/C,
            Float64(log(lr.lambda/abs(lr.Omega))), Float64(log(lr.lambda/abs(lr.Omega)))/C)
end
