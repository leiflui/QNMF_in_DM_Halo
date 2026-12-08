"""Fernandes galactic spinning-black-hole backgrounds: loading, evaluation, self-checks.

Conventions follow SpinningGalacticBlackHoles (Fernandes & Cardoso 2025, arXiv:2507.04389),
verified against its Solver.jl / MetricFunctions.jl / Quantities.jl:

    x = 1 - 2 rH / r  in [-1, 1]          (x = -1 horizon, x = +1 spatial infinity)
    F(x, th) = sum_{n,m} c[n, m] T_n(x) cos(2 m th)     every coefficient at full weight
    stored fields  f, g, h, W, p1 (T.dat), p2 (U.dat);   omega = W / r^2

    ds^2 = -f N-^2/N+^2 dt^2 + (g/f) N+^4 [h (dr^2 + r^2 dth^2) + r^2 sin^2 th (dphi - omega dt)^2]
    N+- = 1 +- rH/r

Units: M_BH = 1, the Smarr mass of the hole alone (M_BH = kappa A_H / 4pi + 2 Omega_H J).
The halo is an Einstein cluster (p_r = 0) co-rotating with the ZAMO (Omega = omega), so it
carries no angular momentum and J = J_H.  The cos(2 m th) basis makes every solution
equatorially symmetric by construction.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as C

DEFAULT_DATA = Path(os.environ.get(
    'DMQNM_DATA', str(Path(__file__).resolve().parents[2]/'data'/'Galactic Solutions')))

FIELDS = ('f', 'g', 'h', 'W', 'p1', 'p2')
_FILES = {'f': 'f.dat', 'g': 'g.dat', 'h': 'h.dat', 'W': 'W.dat', 'p1': 'T.dat', 'p2': 'U.dat'}
_QTS = ('rh', 'M', 'Mhalo', 'Mh_input', 'a0', 'chi', 'T_H', 'A_H', 'Omega_H')


def _read_row(p: Path) -> list[float]:
    return [float(v) for v in p.read_text().replace(',', ' ').split()]


@dataclass
class Solution:
    path: Path
    coef: dict[str, np.ndarray]
    qts: dict[str, float]
    error: tuple[float, float] | None = None     # (dM, dk) from error.dat, if written
    lr: tuple[float, ...] | None = None          # lrqts.dat
    _dcoef: dict = field(default_factory=dict, repr=False)

    # ---- metadata -------------------------------------------------------------------
    @property
    def name(self) -> str:
        return self.path.name

    @property
    def rh(self) -> float:
        return self.qts['rh']

    @property
    def Nx(self) -> int:
        return self.coef['f'].shape[0]

    @property
    def Ny(self) -> int:
        return self.coef['f'].shape[1]

    @property
    def compactness(self) -> float:
        return self.qts['Mhalo'] / self.qts['a0']

    @property
    def is_vacuum(self) -> bool:
        return abs(self.qts['Mhalo']) < 1e-9

    # ---- field evaluation -----------------------------------------------------------
    def _c(self, name: str, dx: int) -> np.ndarray:
        key = (name, dx)
        if key not in self._dcoef:
            c = self.coef[name]
            self._dcoef[key] = C.chebder(c, m=dx, axis=0) if dx else c
        return self._dcoef[key]

    def F(self, name: str, x, th, dx: int = 0, dth: int = 0):
        """Field `name` (or its x/theta derivatives) at (x, th); broadcasts; complex x allowed."""
        x, th = np.broadcast_arrays(np.asarray(x), np.asarray(th, dtype=float))
        c = self._c(name, dx)
        radial = C.chebval(x, c)                               # (Ny, *shape)
        m2 = 2.0*np.arange(c.shape[1]).reshape((-1,) + (1,)*th.ndim)
        angular = m2**dth * np.cos(m2*th + dth*np.pi/2)        # d^k cos(2m th)/dth^k
        return np.sum(radial*angular, axis=0)

    def r_of_x(self, x):
        return 2.0*self.rh/(1.0 - np.asarray(x))

    def x_of_r(self, r):
        return 1.0 - 2.0*self.rh/np.asarray(r)

    def omega(self, x, th):
        """Frame-dragging angular velocity omega = W / r^2."""
        return self.F('W', x, th)*(1.0 - np.asarray(x))**2/(4.0*self.rh**2)

    # ---- metric in (t, r, th, phi) --------------------------------------------------
    def metric(self, x, th) -> dict[str, np.ndarray]:
        """Non-zero components g_tt, g_tphi, g_phiphi, g_rr, g_thth (r-coordinate, not x)."""
        rh = self.rh
        f, g, h, W = (self.F(n, x, th) for n in 'fghW')
        s2 = np.sin(th)**2
        xm3, xm1 = np.asarray(x) - 3.0, np.asarray(x) - 1.0
        return {
            'tt': -((1 + x)**2*f)/xm3**2 + xm3**4*xm1**2*g*s2*W**2/(64*rh**2*f),
            'tphi': -xm3**4*g*s2*W/(16*f),
            'phiphi': rh**2*xm3**4*g*s2/(4*xm1**2*f),
            'rr': xm3**4*g*h/(16*f),
            'thth': rh**2*xm3**4*g*h/(4*xm1**2*f),
        }

    # ---- horizon and asymptotic quantities (Fernandes 2025 Eqs. 5-6) ----------------
    def kappa(self, th=np.pi/2):
        """Surface gravity kappa = f / (8 rH sqrt(g h)) at x = -1."""
        f, g, h = (self.F(n, -1.0, th) for n in 'fgh')
        return f/(8*self.rh*np.sqrt(g*h))

    def horizon_temperature(self, th=np.pi/2):
        return self.kappa(th)/(2*np.pi)

    def horizon_omega(self, th=np.pi/2):
        return self.F('W', -1.0, th)/self.rh**2

    def horizon_area(self, n: int = 64) -> float:
        """A_H = 2 rH / T_H * int_0^pi sin th sqrt(g(-1, th)) dth  (Quantities.jl)."""
        t, w = np.polynomial.legendre.leggauss(n)
        th = 0.5*np.pi*(t + 1)
        integral = 0.5*np.pi*np.sum(w*np.sin(th)*np.sqrt(self.F('g', -1.0, th)))
        return 2*self.rh/self.horizon_temperature(0.0)*integral

    def adm_mass(self, th=0.0):
        """M = rH (2 + df/dx) at x = 1; Solver.jl evaluates on the axis."""
        return self.rh*(2.0 + self.F('f', 1.0, th, dx=1))

    def angular_momentum(self, th=np.pi/2):
        return -self.rh*self.F('W', 1.0, th, dx=1)

    def _dx_complex_step(self, comp: str, x0: float, th: float, step: float = 1e-30):
        return np.imag(self.metric(x0 + 1j*step, th)[comp])/step

    def delta_M(self, th=np.pi/2) -> float:
        """M_ADM / M_Komar - 1 from the metric falloff (Solver.jl error estimate)."""
        return self._dx_complex_step('rr', 1.0, th)/self._dx_complex_step('tt', 1.0, th) - 1.0

    def delta_kappa(self) -> float:
        """T_H(0) / T_H(pi/2) - 1: violation of the zeroth law (Solver.jl error estimate)."""
        return float(self.horizon_temperature(0.0)/self.horizon_temperature(np.pi/2) - 1.0)

    def smarr_bh_mass(self) -> float:
        """M_BH = kappa A_H / 4pi + 2 Omega_H J; equals 1 in library units."""
        return float(0.5*self.horizon_temperature(0.0)*self.horizon_area()
                     + 2*self.horizon_omega()*self.angular_momentum())

    # ---- halo source (Fernandes 2025 Eq. 7 and Supplemental Material) ---------------
    def energy_density(self, x, th=None):
        return energy_density(x, self.rh, self.qts['Mh_input'], self.qts['a0'])


def energy_density(x, rh, Mh, a0):
    """Prescribed halo energy density eps(x); port of `e` and `b` in Solver.jl (units M_BH = 1)."""
    x = np.asarray(x, dtype=float)
    c1, c2 = Mh*(a0 + rh), a0
    num = c2*(-1 + x)*(-24*rh**2 + c2**2*(-3 + x) + c2*rh*(-17 + 11*x))/(-2*rh + c2*(-1 + x))
    logs = 2*rh*(3*rh*(-1 + x)*np.log(rh/(c2 + rh))
                 - 2*(2*c2 + 3*rh)*np.log(2*rh/(c2 + 2*rh - c2*x))
                 + c2*(-1 + x)*np.log(2*rh**2/((c2 + rh)*(c2 + 2*rh - c2*x))))
    b = (3 - x)*(1 + c1*(num + logs)/(2*c2**4*(-3 + x)))/2
    return (-1 + x)**4*(1 + x)**2*c1/(16*np.pi*rh*(2*rh + c2 - x*c2)**3*b**5)


def kerr_fields(x, th, rh: float, chi: float) -> dict[str, np.ndarray]:
    """Closed-form Kerr in the quasi-isotropic ansatz (KerrNewman.jl, q = 0); g = 1 exactly."""
    x, th = np.broadcast_arrays(np.asarray(x, float), np.asarray(th, float))
    M = 2*rh/np.sqrt(1 - chi**2)
    P = (6*M**2*(-1 + x)**2 - 4*M*rh*(-1 + x)*(5 + (-2 + x)*x)
         + rh**2*(17 + (-2 + x)*x*(2 + (-2 + x)*x)) + 2*(M**2 - 4*rh**2)*(-1 + x)**2*np.cos(2*th))
    D = ((8*M**2*(-1 + x)**2 + rh**2*(-3 + x)**2*(1 + x)**2 - 4*M*rh*(-1 + x)*(5 + (-2 + x)*x))**2
         - 4*rh**2*(M**2 - 4*rh**2)*(-3 + x)**2*(-1 + x)**2*(1 + x)**2*np.sin(th)**2)
    W = (64*M*rh**2*np.sqrt(M**2 - 4*rh**2)*(1 - x)*(-2*M*(-1 + x) + rh*(5 - 2*x + x**2))) / D
    return {'f': rh**2*(-3 + x)**4*P/D, 'g': np.ones_like(x), 'h': P**2/D, 'W': W}


def load(path) -> Solution:
    path = Path(path)
    # a static (Ny = 1) solution is stored as one column, which loadtxt returns 1-D
    coef = {n: np.loadtxt(path/fn, ndmin=2) if np.loadtxt(path/fn).ndim == 2
            else np.loadtxt(path/fn).reshape(-1, 1) for n, fn in _FILES.items()}
    shapes = {c.shape for c in coef.values()}
    if len(shapes) != 1:
        raise ValueError(f'{path.name}: inconsistent coefficient shapes {shapes}')
    qts = dict(zip(_QTS, _read_row(path/'qts.dat')))
    err = _read_row(path/'error.dat') if (path/'error.dat').exists() else None
    lr = tuple(_read_row(path/'lrqts.dat')) if (path/'lrqts.dat').exists() else None
    return Solution(path, coef, qts, (err[2], err[3]) if err else None, lr)


def library(root: Path = DEFAULT_DATA) -> list[Solution]:
    """Every solution directory under `root` (recursive), sorted by (chi, compactness)."""
    sols = []
    for q in sorted(Path(root).rglob('qts.dat')):
        try:
            sols.append(load(q.parent))
        except (ValueError, OSError):
            continue
    return sorted(sols, key=lambda s: (s.qts['chi'], s.compactness))
