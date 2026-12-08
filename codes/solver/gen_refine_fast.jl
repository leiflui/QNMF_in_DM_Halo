# gen_refine.jl with a faster linear solve (11 Nov 2026): same equations, same tolerance on the answer, same saved output.
# NLsolve does one Double64 Jacobian and one Double64 LU per Newton step, about two hours each at Nx = 260 on the laptop.
# Here: one Jacobian, factorised in Float64 after equilibration, then chord steps with Double64 residuals.  The residual
# decides convergence, so the Jacobian's precision only sets the contraction rate.  Falls back to a Double64 LU if the
# Float64 factor does not contract.  Prints a line per step and checkpoints the iterate in DMQNM_CKPT (a rerun resumes
# from it).  Checked against gen_refine.jl on an Nx = 40 -> 48 refine: coefficients agree to 5e-32, 18 s against 49 s.
# The Nx = 200 -> 260 refines of the a0 ~ 100 ladders at chi = 0.7-0.8 take about 3 minutes each.
#   Same environment variables as gen_refine.jl, plus DMQNM_CKPT.   Run from codes/solver:  julia --project=. gen_refine_fast.jl
include("System.jl"); include("Solver.jl"); include("eikonal.jl"); include("guess_tools.jl")
using Printf, DelimitedFiles, Serialization, LinearAlgebra

# residual_jac! as written only accepts a Matrix for J, so a residual costs a full Jacobian.  Same source, wider signature.
let src = read(joinpath(@__DIR__, "System.jl"), String)
    i = findfirst("function residual_jac!(", src).start
    j = findfirst("#SOLVE THE NON-LINEAR SYSTEM", src).start
    body = replace(src[i:j-1], "residual_jac!(R::Matrix{Double64},J::Matrix{Double64}," => "residual_jac!(R,J,")
    include_string(Main, "@changeprecision Double64 begin\n" * body * "\nend")
end

const CKPT = ENV["DMQNM_CKPT"]

function solve_system(f::Field,g::Field,h::Field,W::Field,T::Field,U::Field,tol::Double64,WBC::Double64,rh::Double64,Mh::Double64,a0::Double64,spin::Bool=false,show_trace::Bool=true,iterations::Int64=30,method = :newton)
    t0 = time()
    stamp(s) = (@printf("[%7.0f s] %s\n", time() - t0, s); flush(stdout))
    a = vcat(f.a, g.a, h.a, W.a, T.a, U.a)
    n = length(a)
    Res = zeros(Double64, size(a))
    J = Matrix{Double64}(undef, n, n)
    res!(x) = residual_jac!(Res, nothing, x, f, g, h, W, T, U, WBC, rh, Mh, a0, spin)
    save!(x) = (serialize(CKPT * ".tmp", x); mv(CKPT * ".tmp", CKPT; force=true))
    res!(a); stamp(@sprintf("start n=%d max|R|=%.3e", n, Float64(maximum(abs, Res))))
    residual_jac!(Res, J, a, f, g, h, W, T, U, WBC, rh, Mh, a0, spin)
    stamp("Jacobian done")
    Jf = Float64.(J)
    r = 1 ./ vec(maximum(abs, Jf; dims=2)); Jf .= r .* Jf
    c = 1 ./ vec(maximum(abs, Jf; dims=1)); Jf .= Jf .* c'
    F = lu!(Jf; check=false)
    stamp(@sprintf("Float64 LU done, issuccess=%s", issuccess(F)))

    # chord iteration: solve returns the Newton-like step from the current residual
    function chord!(solve, label, x)
        rn = Float64(maximum(abs, Res))
        for k in 1:15
            p = reshape(solve(), size(x))
            x .-= p
            res!(x)
            rnew = Float64(maximum(abs, Res)); pn = Float64(maximum(abs, p))
            stamp(@sprintf("%s %2d  max|step|=%.3e  max|R|=%.3e  ratio=%.2e", label, k, pn, rnew, rnew/rn))
            save!(x)
            pn < Float64(tol) && return true
            rnew > 0.5*rn && return rnew < 1e-20      # stopped contracting: done if at the Double64 floor, else failed
            rn = rnew
        end
        return false
    end

    start = copy(a)
    ok = issuccess(F) && chord!(() -> c .* (F \ (r .* Float64.(vec(Res)))), "F64", a)
    if !ok
        stamp("Float64 factor did not contract, falling back to Double64 LU")
        a .= start; res!(a)
        G = lu(J); stamp("Double64 LU done")
        ok = chord!(() -> G \ vec(Res), "D64", a)
    end
    return (f_converged=ok, x_converged=ok)
end

src = ENV["DMQNM_GUESS"]
WBC = parse(Float64, ENV["DMQNM_WBC"])
Mh  = parse(Float64, ENV["DMQNM_MH"])
a0  = parse(Float64, ENV["DMQNM_A0"])
guess = isfile(CKPT) ? deserialize(CKPT) : load_guess(src)
@printf("refine %s -> Nx=%d Ny=%d  (WBC=%.6f Mh=%.6g a0=%.3f RCUT=%.4f CUTPOW=%d) resume=%s\n", basename(src), Nx, Ny, WBC, Mh, a0,
        RCUT, CUTPOW, isfile(CKPT)); flush(stdout)
t0 = time()
out = OneSolution(WBC=Double64(WBC), rh=Double64(0.5), Mh=Double64(Mh), a0=Double64(a0), spin=true,
                  tol=Double64(1e-22), branch=1, ToPrint=true, guess=guess)
if out === nothing || !out[1]
    @printf("did not converge (%.0f s)\n", time() - t0)
else
    f, g, h, W = fields_from(out[7:10]...)
    dM, dk = error_estimates(out)
    @printf("done in %.0f s; chi_BH=%.6f Mhalo/M_BH=%.6f  dM=%.1e dk=%.1e%s\n", time() - t0, Float64(bh_spin(f, W, out[2])),
            Float64(out[3]), dM, dk, max(abs(dM), abs(dk)) > 1e-4 ? "  REJECT: spurious branch" : "")
end
