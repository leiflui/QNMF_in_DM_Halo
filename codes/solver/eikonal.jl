# Eikonal (light-ring) quantities for Fernandes' metrics, in Double64 with exact spectral derivatives.
# Include after System.jl.
#
# Equatorial circular null orbits (the solutions are equatorially symmetric), impact parameter b = L/E:
#   N(r; b) = g_phiphi + 2 b g_tphi + b^2 g_tt,     D = g_tphi^2 - g_tt g_phiphi
#   light ring:  N = 0 and dN/dr = 0
#   Omega_LR = dphi/dt = -(g_tphi + b g_tt) / (g_phiphi + b g_tphi)
#   Lyapunov exponent in coordinate time (E = 1):
#       lambda^2 = N_rr / (2 D g_rr tdot^2),   tdot = (g_phiphi + b g_tphi) / D
# (from g_rr rdot^2 = N/D, with N = N_r = 0 on the light ring).  Eikonal QNMs of the l = |m| modes:
#   omega ~ m Omega_LR - i (n + 1/2) lambda.
# Omega and lambda are measured with the asymptotic Killing time, so they are invariants: no
# identification between different backgrounds is needed to compare them.
using Roots, DoubleFloats

const EQ = Double64(pi)/2

function fields_from(fa, ga, ha, Wa)
    F = [Field() for _ in 1:4]
    for (Fi, a) in zip(F, (fa, ga, ha, Wa))
        Fi.a .= a
    end
    return F
end

_g(x, f, g, h, W, rh; dx=0, dr=false) =
    (gtt(x, EQ, f, g, h, W, rh, dx=dx, dr=dr), gtphi(x, EQ, f, g, h, W, rh, dx=dx, dr=dr),
     gphiphi(x, EQ, f, g, h, W, rh, dx=dx, dr=dr))

function _b(x, s, f, g, h, W, rh)
    tt, tp, pp = _g(x, f, g, h, W, rh)
    return (-tp + s*sqrt(tp^2 - tt*pp))/tt
end

function _Nprime(x, s, f, g, h, W, rh)
    b = _b(x, s, f, g, h, W, rh)
    tt, tp, pp = _g(x, f, g, h, W, rh, dx=1)
    return tt*b^2 + 2*tp*b + pp
end

"""
    lightrings(f, g, h, W, rh) -> Vector of NamedTuples (x, r, b, Omega, lambda)

Unstable equatorial light rings outside the horizon, one per branch of b, in the units of the
inputs (M_BH = 1 for normalised solver output).
"""
function lightrings(f, g, h, W, rh; ngrid=400, xmin=-0.995, xmax=0.99)
    out = []
    xs = range(Double64(xmin), Double64(xmax), length=ngrid)
    for s in (1, -1)
        F(x) = _Nprime(x, s, f, g, h, W, rh)
        vals = F.(xs)
        for k in 1:ngrid-1
            vals[k]*vals[k+1] < 0 || continue
            x0 = find_zero(F, (xs[k], xs[k+1]), Bisection())
            b = _b(x0, s, f, g, h, W, rh)
            tt, tp, pp = _g(x0, f, g, h, W, rh)
            D = tp^2 - tt*pp
            tdot = (pp + b*tp)/D
            ttrr, tprr, pprr = _g(x0, f, g, h, W, rh, dx=2, dr=true)
            Nrr = pprr + 2*b*tprr + b^2*ttrr
            Nrr > 0 || continue                          # stable orbits (inner minima) have no QNM analogue
            grr0 = grr(x0, EQ, f, g, h, W, rh)
            push!(out, (x=x0, r=2*rh/(1 - x0), b=b, Omega=-(tp + b*tt)/(pp + b*tp),
                        lambda=sqrt(Nrr/(2*D*grr0*tdot^2))))
        end
    end
    return out
end

"Prograde (largest Omega) and retrograde (most negative Omega) unstable light rings."
function pro_retro(lrs)
    sorted = sort(lrs, by=l -> l.Omega)
    return last(sorted), first(sorted)
end

bh_spin(f, W, rh) = -rh*W(Double64(1), EQ, dx=1)       # J/M_BH^2 in normalised units (M_BH = 1)

"""
    kerr_lightrings_bl(chi) -> (retrograde, prograde)

Kerr (M = 1) equatorial light rings computed independently in Boyer-Lindquist coordinates with
256-bit BigFloat and finite differences: the reference for validation and for removing spin drift.
"""
function kerr_lightrings_bl(chi)
    setprecision(BigFloat, 256) do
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
        Tuple(sort(res, by=l -> l.Omega))
    end
end
