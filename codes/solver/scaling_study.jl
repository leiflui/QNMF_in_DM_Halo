# Eikonal scaling study: d ln(Omega_LR), d ln(lambda), d ln(lambda/Omega_LR) per unit compactness
# C = M_halo/a0, at C -> 0, from the exact linear response (forward difference in Double64).
#   DMQNM_MODE = static (Ny = 1, spin 0) | spin (spin=true mode: WBC = J/M^2 at infinity)
#   DMQNM_A0S  = comma list of a0 (solver units; = a0/M_BH for static, rH = 0.5)
#   DMQNM_CHIS = comma list of spins (spin mode)
#   DMQNM_EPSC = compactness step for the difference (default 1e-8); M_h input = EPSC * a0
#   DMQNM_OUT  = CSV path (rows appended as they finish)
# Spin drift: at fixed solver inputs chi_BH moves at O(M_h); it is removed with Kerr's
# d(lambda, Omega)/dchi from kerr_lightrings_bl, so results are at fixed (M_BH, chi_BH).
include("System.jl"); include("Solver.jl"); include("eikonal.jl")
using Printf

mode = get(ENV, "DMQNM_MODE", "static")
chis = mode == "spin" ? parse.(Float64, split(get(ENV, "DMQNM_CHIS", "0.6"), ",")) : [0.0]
a0s  = parse.(Float64, split(get(ENV, "DMQNM_A0S", "100"), ","))
epsC = parse(Float64, get(ENV, "DMQNM_EPSC", "1e-8"))
outp = get(ENV, "DMQNM_OUT", "results/eikonal_$(mode)_Nx$(Nx)_Ny$(Ny).csv")
mkpath(dirname(outp))
isfile(outp) || open(outp, "w") do io
    println(io, "mode,Nx,Ny,chi_in,a0,eps,C,chi_BH,branch,Omega0,lambda0,dlnOmega_dC,dlnlambda_dC,dlnratio_dC,dlnratio_dC_raw,wall_s")
end

solve(WBC, Mh, a0) = redirect_stdout(devnull) do
    OneSolution(WBC=Double64(WBC), rh=Double64(0.5), Mh=Double64(Mh), a0=Double64(a0),
                spin=(mode == "spin"), tol=Double64(1e-25), branch=1, ToPrint=false)
end
function eik(out)
    f, g, h, W = fields_from(out[7:10]...)
    rh = out[2]
    pro, ret = pro_retro(lightrings(f, g, h, W, rh))
    return (chi=bh_spin(f, W, rh), pro=pro, ret=ret, Mhalo=out[3], a0=out[5])
end

for chi in chis
    t0 = time(); base = eik(solve(chi, 0.0, a0s[1]))       # M_h = 0 is Kerr: independent of a0
    # Kerr spin derivatives (M_BH = 1) for the drift correction
    dchi = 1e-8
    kp, km = kerr_lightrings_bl(Float64(base.chi) + dchi), kerr_lightrings_bl(Float64(base.chi) - dchi)
    dK = Dict(:ret => ((log(kp[1].lambda/abs(kp[1].Omega)) - log(km[1].lambda/abs(km[1].Omega)))/(2dchi)),
              :pro => ((log(kp[2].lambda/abs(kp[2].Omega)) - log(km[2].lambda/abs(km[2].Omega)))/(2dchi)))
    dKO = Dict(:ret => (log(abs(kp[1].Omega)) - log(abs(km[1].Omega)))/(2dchi), :pro => (log(abs(kp[2].Omega)) - log(abs(km[2].Omega)))/(2dchi))
    dKL = Dict(:ret => (log(kp[1].lambda) - log(km[1].lambda))/(2dchi), :pro => (log(kp[2].lambda) - log(km[2].lambda))/(2dchi))
    @printf("[chi_in=%.3f] baseline chi_BH=%.12f  (%.0f s)\n", chi, Float64(base.chi), time() - t0)
    for a0 in a0s
        t1 = time(); eps = epsC*a0; s = eik(solve(chi, eps, a0))
        C = Float64(s.Mhalo/s.a0); dchiBH = Float64(s.chi - base.chi)
        for (br, b0, b1) in ((:pro, base.pro, s.pro), (:ret, base.ret, s.ret))
            (mode == "static" && br == :ret) && continue       # degenerate with :pro when static
            dO = Float64(log(abs(b1.Omega)/abs(b0.Omega)))
            dL = Float64(log(b1.lambda/b0.lambda))
            dR_raw = dL - dO
            dR = dR_raw - Float64(dK[br])*dchiBH
            dOc = dO - Float64(dKO[br])*dchiBH; dLc = dL - Float64(dKL[br])*dchiBH
            open(outp, "a") do io
                @printf(io, "%s,%d,%d,%.4f,%.6g,%.3g,%.10e,%.12f,%s,%.16f,%.16f,%.10e,%.10e,%.10e,%.10e,%.0f\n",
                        mode, Nx, Ny, chi, Float64(s.a0), eps, C, Float64(s.chi), br,
                        Float64(abs(b0.Omega)), Float64(b0.lambda),
                        dOc/C, dLc/C, dR/C, dR_raw/C, time() - t1)
            end
            @printf("  a0=%-7.4g %s  dlnOmega/dC=%+.6e  dlnlambda/dC=%+.6e  dln(lambda/Omega)/dC=%+.6e  (%.0f s)\n",
                    Float64(s.a0), br, dOc/C, dLc/C, dR/C, time() - t1)
        end
    end
end
