"""Closure and peel for METRICS on a complex contour."""
import os
import numpy as np
import numerical_background as nb
def soft_fluid(p=4):
    """En, P from G/8pi and c_i = P_i/En with the analytic cap c/(1 + (3c)^p)^(1/p), valid off the real axis."""
    base = nb.matter_from_metric(0.0)
    def fluid(r, chi, env, mp=False):
        out = base(r, chi, env, mp=False)
        En = np.asarray(out['En0x00'], complex); ok = np.abs(En) > 1e-250; Es = np.where(ok, En, 1.0)
        for i, P in ((1, 'P10'), (2, 'P20')):
            c = np.where(ok, np.asarray(out[f'{P}x00'], complex)/Es, 0.0)
            if os.environ.get('CAP', '1') == '0':        # uncapped ratio closure c_i = P_i/En (consistent with the background)
                out[f'cs{i}x00'] = c
                for d in ('10', '01'):
                    out[f'cs{i}x{d}'] = np.where(ok, (np.asarray(out[f'{P}x{d}'], complex)*En - out[f'{P}x00']*np.asarray(out[f'En0x{d}'], complex))/Es**2, 0.0)
                continue
            fac = 1 + (3*c)**p
            out[f'cs{i}x00'] = c*fac**(-1/p)
            for d in ('10', '01'):
                dc = np.where(ok, (np.asarray(out[f'{P}x{d}'], complex)*En - out[f'{P}x00']*np.asarray(out[f'En0x{d}'], complex))/Es**2, 0.0)
                out[f'cs{i}x{d}'] = np.nan_to_num(dc*fac**(-1/p - 1))
        return out
    return fluid
class MappedSeries:
    """The Julia fields re-expanded in s = (x - c)/(1 - c x), c = 1/rho_c, rho_c = x_p + sqrt(x_p^2 - 1), x_p = 1 + 2 r_H/a0.
    The fields are singular on x >= x_p (R in [-a0, 0], the pole of the profile), so their Chebyshev series in x converge
    only like rho_c^-n ~ 1.15^-n and, evaluated off the real axis on a contour, lose (rho_x/rho_c)^Nx: 1.6e-4 at Nx = 200
    where the contour leaves the axis (rm = 25).  The Moebius map sends x_p to 1/c and x = infinity to -1/c, both at
    rho = 1.72, and the s-series reach the rounding floor by n ~ 60.  Coefficients beyond the floor are cut, because off
    the axis they are amplified by rho_s^n."""
    def __init__(self, sol, N=200):
        import numpy.polynomial.chebyshev as C
        self.C = C; self.sol = sol
        rh, a0 = float(sol.rh), float(sol.qts['a0'])
        xp = 1 + 2*rh/a0; self.rho_c = xp + np.sqrt(xp**2 - 1); self.c = c = 1/self.rho_c
        k = np.arange(N); sn = np.cos(np.pi*(2*k + 1)/(2*N)); xn = (sn + c)/(1 + c*sn)
        T = C.chebvander(sn, N - 1)
        self.coef, self.ncut = {}, {}
        for name in 'fghW':
            vals = C.chebval(xn, sol.coef[name])                       # (Ny, N)
            cp = (2/N)*(T.T @ vals.T); cp[0] /= 2                      # (N, Ny)
            env = np.abs(cp).max(1); floor = np.median(env[N//2:])
            below = np.where(env < 4*floor)[0]
            n = int(np.clip(below[0] if below.size else N, 40, 120))
            self.coef[name] = [cp[:n]] + [C.chebder(cp[:n], m=m, axis=0) for m in (1, 2, 3)]
            self.ncut[name] = n
    def rho_x(self, x):
        w = x + np.sqrt(x*x - 1 + 0j); a = np.abs(w)
        return np.maximum(a, 1/a)
    def F(self, name, x, th, dx=0, dth=0):
        x, th = np.broadcast_arrays(np.asarray(x, complex), np.asarray(th, float))
        c = self.c; d = 1 - c*x; s = (x - c)/d
        Fs = [self.C.chebval(s, self.coef[name][m]) for m in range(dx + 1)]            # (Ny, *shape) each
        s1, s2, s3 = (1 - c*c)/d**2, 2*c*(1 - c*c)/d**3, 6*c*c*(1 - c*c)/d**4
        if dx == 0: rad = Fs[0]
        elif dx == 1: rad = Fs[1]*s1
        elif dx == 2: rad = Fs[2]*s1**2 + Fs[1]*s2
        else: rad = Fs[3]*s1**3 + 3*Fs[2]*s1*s2 + Fs[1]*s3
        m2 = 2.0*np.arange(self.coef[name][0].shape[1]).reshape((-1,) + (1,)*th.ndim)
        return np.sum(rad*(m2**dth*np.cos(m2*th + dth*np.pi/2)), axis=0)
    def hybrid(self, name, x, th, dx=0, dth=0, tol=1e-10):
        """The x-series wherever its own truncation off the axis, (rho_x/rho_c)^Nx, is below tol (near the real axis,
        where it also has the better derivatives at the two ends), the mapped series elsewhere."""
        x = np.asarray(x, complex)
        thr = max(1.002, self.rho_c*tol**(1/self.sol.coef[name].shape[0]))
        off = self.rho_x(x) > thr
        a = self.sol.F(name, x, th, dx=dx, dth=dth)
        return np.where(off, self.F(name, x, th, dx=dx, dth=dth), a) if np.any(off) else a

def axis_peel_c(bg, chi_axis=1 - 1e-10):
    def peel(r):
        J = bg.jets(np.array([complex(r)]), np.array([chi_axis]))
        G1, G2, G4, G5 = (complex(J[f'G{i}_00'][0]) for i in (1, 2, 4, 5))
        G1r, G2r, G4r, G5r = (complex(J[f'G{i}_10'][0]) for i in (1, 2, 4, 5))
        N2 = G1 + G5*G5/G4
        N2r = G1r + (2*G5*G5r*G4 - G5*G5*G4r)/G4**2
        rs1 = np.sqrt(G2/N2)
        return rs1, 0.5*rs1*(G2r/G2 - N2r/N2)
    return peel

def newton_eq(*args, lead=1, wtol=1e-10, maxit=20, v0=None, rcond=1e-15):
    """newton of metrics_solver with the columns equilibrated before the least-squares step, so that the default
    singular-value cut of lstsq cannot drop directions when the operator's condition number reaches 1e12."""
    *Ds, grid, w0 = args
    fix = grid.index[(lead, 0, abs(grid.m))]
    free = np.array([i for i in range(Ds[0].shape[1]) if i != fix])
    if v0 is None:
        v = np.zeros(Ds[0].shape[1], dtype=complex); v[fix] = 1.0
    else:
        v = np.asarray(v0, dtype=complex)/v0[fix]
    w = complex(w0); hist = []
    for it in range(maxit):
        Dw = sum(w**p*Dp for p, Dp in enumerate(Ds))
        dDw = sum(p*w**(p - 1)*Dp for p, Dp in enumerate(Ds) if p)
        f = Dw @ v
        J = np.hstack([Dw[:, free], (dDw @ v)[:, None]])
        cn = np.linalg.norm(J, axis=0); cn[cn == 0] = 1.0
        dx = np.linalg.lstsq(J/cn, -f, rcond=rcond)[0]/cn
        v[free] += dx[:-1]; w += dx[-1]
        hist.append((w, np.linalg.norm(f), abs(dx[-1])))
        if it >= 1 and abs(dx[-1]) < wtol*abs(w):
            break
    return w, v, hist

def julia_complex(sol, p=4, eta=1e-6, rfar=20.0, noise_tol=None, noise_emax=1e-2):
    """Background from a Julia solution whose jets accept complex r: the Chebyshev series in x is evaluated off the real
    axis directly.  Fluid: analytic cap; the density mask acts on Re r and only inside rfar, where the prescribed
    density vanishes, so the far zone stays analytic.

    noise_tol: if set, also zero the fluid at real-axis nodes where the G/8pi density departs from the prescribed one
    by more than noise_tol (relative) AND the prescribed density is below noise_emax times its peak.  These are the
    innermost one or two nodes, r - r_+ ~ 1e-6..1e-4, where G/8pi is rounding noise (~1.5e-7, independent of M_h)
    and the true density is ~1e-13.  Zeroing there leaves the same node-local mismatch G != 8 pi T that a vacuum run
    on a numerical Kerr series has, which is harmless."""
    from dmqnm.background import energy_density
    mask = nb.profile_mask(sol, 0.0, 6, eta); soft = soft_fluid(p)
    rH_, M_, Mh_in, a0_ = float(sol.rh), float(sol.qts['M']), float(sol.qts['Mh_input']), float(sol.qts['a0'])
    def epres(rr):
        R = ((rr - M_) + np.sqrt(np.maximum((rr - M_)**2 - 4*rH_**2, 0)))/2
        return energy_density(1 - 2*rH_/np.maximum(R, rH_), rH_, Mh_in, a0_)
    fluid_noise_log = []
    def fluid(r, chi, env, mp=False):
        out = soft(r, chi, env, mp=False)
        rr = np.real(r); keep = np.asarray(mask(rr, chi), bool) | (rr > rfar)
        if noise_tol is not None:
            ra = np.asarray(r); near = (np.abs(np.imag(ra)) < 1e-8*np.abs(ra)) & (rr < rfar)
            e = np.where(near, epres(np.where(near, rr, 2*rfar)), 0.0)
            En = np.real(np.asarray(out['En0x00'], complex))
            noisy = near & (np.abs(En - e) > noise_tol*np.abs(e)) & (e < noise_emax*mask.peak)
            keep = keep & ~noisy
            fluid_noise_log.append((int(noisy.sum()), np.unique(np.round(rr[noisy], 8))))
        for k, v in out.items():
            if np.ndim(v):
                v = np.array(v, complex); v[~keep] = 0.0; out[k] = v
        return out
    bg = nb.from_solution(sol, fluid=fluid)
    rH, M = sol.rh, bg.M
    remap = MappedSeries(sol) if os.environ.get('REMAP', '1') == '1' else None
    def jets(r, chi, R=None):
        r, chi = np.broadcast_arrays(np.asarray(r, complex), np.asarray(chi, float))
        if R is None:
            R = ((r - M) + np.sqrt((r - M)**2 - 4*rH**2))/2
        else:
            R = np.broadcast_to(np.asarray(R, complex).reshape(np.shape(R) + (1,)*(r.ndim - np.ndim(R))), r.shape)
        x, th = 1 - 2*rH/R, np.arccos(chi)
        ev = remap.hybrid if remap is not None else sol.F
        vals = [ev(n, x, th, dx=i, dth=j) for (n, i, j) in nb._JET_SYMS]
        return {k: np.broadcast_to(np.asarray(fn(r, chi, rH, M, *vals), complex), r.shape) for k, fn in nb._LAMBDAS.items()}
    bg.jets = jets; bg.jets_R = lambda r, chi, R: jets(r, chi, R); bg.peel = axis_peel_c(bg); bg.noise_log = fluid_noise_log; bg.remap = remap
    return bg
