"""Static Einstein clusters (p_r = 0) around a black hole, for several density profiles, in areal
coordinates.  Independent numerical check of  lambda/Omega_LR = sqrt(1 - 3 m'(R_LR))  (Fonseca et al.
2025, Eq. 51): lambda is obtained by numerically differentiating the actual g_tt, not from the formula.

    ds^2 = -e^{2 Phi} dt^2 + dR^2/(1 - 2m/R) + R^2 dOmega^2,  m' = 4 pi R^2 eps,
    Phi = (1/2) ln(1 - 2m/R) + psi,  psi' = 4 pi R^2 eps/(R - 2m),  psi(inf) = 0.
Units: local horizon mass m(R_H) = 1, R_H = 2.
"""
import mpmath as mp
mp.mp.dps = 30
a0, Mh = mp.mpf(100), mp.mpf(10)          # halo scale and mass (Fernandes' regime)

def hernquist(R):   return Mh*a0/(2*mp.pi*R*(R + a0)**3)*(1 - 2/R)             # Cardoso et al. 2022 form
def nfw(R):         rs = a0; return Mh/(4*mp.pi*rs**3)/((R/rs)*(1 + R/rs)**2)*(1 - 2/R)/5
def spike(R):       return 0 if R <= 4 else 3e-3*(1 - 4/R)**3*(R/4)**(-mp.mpf(7)/3)  # vanishes at 4M (marginally bound)
def shell(R):       return 1e-4*mp.exp(-((R - 30)/5)**2)                          # all matter far outside the LR
def hern_cut(R):    return 0 if R <= 4 else hernquist(R)*(1 - 4/R)**2              # Hernquist with a cutoff at 4M

def build(eps):
    """m(R) and g_tt(R) near the light ring.  psi(R_LR) cancels in lambda/Omega, so A is built from
    integrals over [R_LR, R] only; the second derivative of A is still taken numerically."""
    brk = [2, 3, 4, 6, 10, 30, 100, 1000]
    m_full = lambda R: 1 + mp.quad(lambda q: 4*mp.pi*q**2*eps(q), [q for q in brk if q < R] + [R]) if R > 2 else mp.mpf(1)
    RLR = mp.findroot(lambda R: R - 3*m_full(R), mp.mpf('3.05'))
    mLR = m_full(RLR)
    m = lambda R: mLR + mp.quad(lambda q: 4*mp.pi*q**2*eps(q), [RLR, R])
    A = lambda R: (1 - 2*m(R)/R)*mp.e**(2*mp.quad(lambda q: 4*mp.pi*q**2*eps(q)/(q - 2*m(q)), [RLR, R]))
    return RLR, mLR, A


print(f"{'profile':>22} | {'R_LR':>9} {'m_LR':>9} | {'lambda/Omega (numerical)':>26} {'sqrt(1-3m_LR prime)':>22} | {'diff':>8} | resid=2|ln(l/O)|")
for name, eps in (('Hernquist (C22)', hernquist), ('NFW-like', nfw), ('spike, zero at 4M', spike),
                  ('shell at 30M', shell), ('Hernquist, cut at 4M', hern_cut)):
    RLR, mLR, A = build(eps)
    B = 1/(1 - 2*mLR/RLR)
    Omega = mp.sqrt(A(RLR))/RLR
    b2 = RLR**2/A(RLR)
    V = lambda R: 1/A(R) - b2/R**2
    lam = mp.sqrt(A(RLR)**2/(2*B)*mp.diff(V, RLR, 2))
    pred = mp.sqrt(1 - 3*4*mp.pi*RLR**2*eps(RLR))
    ratio = lam/Omega
    print(f"{name:>22} | {mp.nstr(RLR, 7):>9} {mp.nstr(mLR, 7):>9} | {mp.nstr(ratio, 20):>26} {mp.nstr(pred, 20):>22} | {mp.nstr(ratio - pred, 2):>8} | {mp.nstr(2*abs(mp.log(ratio)), 4)}", flush=True)
