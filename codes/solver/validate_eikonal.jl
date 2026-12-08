# Validate eikonal.jl: (Ny = 1) Schwarzschild exactly + the library's static C = 0.1 solution;
#                      (Ny > 1) spinning Kerr against an independent Boyer-Lindquist calculation in BigFloat.
include("System.jl"); include("Solver.jl"); include("eikonal.jl")
using DelimitedFiles, Printf, Roots
solve(; WBC, Mh, a0=100.0, rh=0.5, spin=false) = redirect_stdout(devnull) do
    OneSolution(WBC=Double64(WBC), rh=Double64(rh), Mh=Double64(Mh), a0=Double64(a0),
                spin=spin, tol=Double64(1e-25), branch=1, ToPrint=false)
end
rel(a, b) = Float64(a/b - 1)

# Kerr equatorial light rings in Boyer-Lindquist, BigFloat, independent of Fernandes' code
function kerr_bl(chi)
    setprecision(BigFloat, 256)
    M, a = big(1), big(chi)
    gs(r) = (-(1 - 2M/r), -2M*a/r, r^2 + a^2 + 2M*a^2/r, r^2/(r^2 - 2M*r + a^2))
    d(F, r, k) = k == 1 ? (F(r + big(1e-30)) - F(r - big(1e-30)))/big(2e-30) :
                          (F(r + big(1e-25)) - 2F(r) + F(r - big(1e-25)))/big(1e-50)
    res = []
    for s in (1, -1)
        bof(r) = (g = gs(r); (-g[2] + s*sqrt(g[2]^2 - g[1]*g[3]))/g[1])
        Np(r) = (b = bof(r); d(q -> (g = gs(q); g[3] + 2b*g[2] + b^2*g[1]), r, 1))
        r0 = find_zero(Np, (M + sqrt(M^2 - a^2) + big(1e-6), big(5)), Bisection())
        b = bof(r0); g = gs(r0); D = g[2]^2 - g[1]*g[3]; tdot = (g[3] + b*g[2])/D
        Nrr = d(q -> (gg = gs(q); gg[3] + 2b*gg[2] + b^2*gg[1]), r0, 2)
        push!(res, (Omega=-(g[2] + b*g[1])/(g[3] + b*g[2]), lambda=sqrt(Nrr/(2*D*g[4]*tdot^2))))
    end
    sort(res, by=l -> l.Omega)
end

if Ny == 1
    S = 1/(3*sqrt(Double64(3)))
    out = solve(WBC=0.0, Mh=0.0)
    f, g, h, W = fields_from(out[7:10]...)
    lr = pro_retro(lightrings(f, g, h, W, out[2]))[1]
    @printf("Schwarzschild (Nx=%d): Omega/S-1 = %.2e   lambda/S-1 = %.2e\n", Nx, rel(abs(lr.Omega), S), rel(lr.lambda, S))

    dir = get(ENV, "DMQNM_DATA", joinpath(@__DIR__, "..", "..", "data", "Galactic Solutions"))
    lib = joinpath(dir, "j=0.000, Mh=10.038, a0=100.358, Nx=150, Ny=1")
    if Nx == 150 && isdir(lib)
        rd(n) = Double64.(readdlm(joinpath(lib, n)))
        rh = Double64(readdlm(joinpath(lib, "qts.dat"), ',')[1])
        f, g, h, W = fields_from(rd("f.dat"), rd("g.dat"), rd("h.dat"), rd("W.dat"))
        lr = pro_retro(lightrings(f, g, h, W, rh))[1]
        @printf("library static C=0.1:  dOmega = %+.4f%%  dlambda = %+.4f%%  d(lambda/Omega) = %+.4f%%   (Python: -17.1301%%, -17.3091%%, -0.2160%%)\n",
                100*rel(abs(lr.Omega), S), 100*rel(lr.lambda, S), 100*rel(lr.lambda/abs(lr.Omega), 1))
    end
else
    for (WBC, sp) in ((0.02, false), (0.035, false), (0.6, true), (0.8, true))
        out = solve(WBC=WBC, Mh=0.0, spin=sp)
        f, g, h, W = fields_from(out[7:10]...)
        chi = bh_spin(f, W, out[2])
        pro, ret = pro_retro(lightrings(f, g, h, W, out[2]))
        kret, kpro = kerr_bl(Float64(chi))
        @printf("Kerr chi=%.4f (Nx=%d Ny=%d): prograde  dOmega=%.1e dlambda=%.1e | retrograde dOmega=%.1e dlambda=%.1e\n",
                Float64(chi), Nx, Ny, rel(pro.Omega, kpro.Omega), rel(pro.lambda, kpro.lambda),
                rel(ret.Omega, kret.Omega), rel(ret.lambda, kret.lambda))
    end
end
