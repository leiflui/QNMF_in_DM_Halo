"""Fisher forecasts for black-hole spectroscopy with a dark-matter environment and a massive-scalar (dCS) coupling.

Run with the pulsar_plunge environment (qnm, lalsimulation):  ~/anaconda3/envs/pulsar_plunge/bin/python

Signal (one detector, detector-frame, t >= 0):  h(t) = sum_k A_k e^{-t/tau_k} cos(2 pi f_k t + phi_k),  so
    h~(f) = sum_k (A_k/2) [ e^{i phi_k}/(1/tau_k - 2 pi i (f_k - f)) + e^{-i phi_k}/(1/tau_k + 2 pi i (f_k + f)) ].
Default (convention='FH', Flanagan & Hughes 1998; Berti, Cardoso & Will 2006 Eq. 3.x): the two-sided waveform
e^{-|t|/tau} divided by sqrt(2) (same energy), so  h~ = sum_k (A_k/sqrt 2)[e^{i phi_k} b(f - f_k) + e^{-i phi_k} b(f + f_k)],
b(x) = (1/tau)/((1/tau)^2 + 4 pi^2 x^2).  The one-sided form above ('EF') has a 1/f tail from the sharp turn-on at t = 0,
which leaks SNR (and spurious information) into the band when the mode itself lies below it; do not use it for mass scans.
Fisher F_ij = 4 Re int dh~/d theta_i conj(dh~/d theta_j) / S_n df over the band; the amplitude is normalised to a given
ringdown SNR rho, or physical (rho=None).  Derivatives by central differences (the model is smooth; steps checked in validate()).
Mode model (M = detector-frame mass; the halo's redshift is absorbed into it):
    M omega_lmn = omega^Kerr_lmn(chi) + zeta omega^dCS_lmn(chi; mu) + C omega^halo_lmn(chi),
    f = Re(omega)/(2 pi M_s),  tau = -M_s/Im(omega),  M_s = M G/c^3.
omega^dCS and omega^halo are supplied as callables of chi (inputs.py builds them from our METRICS results).
Parameters theta: ln M, chi, [zeta], [C], then per mode ln A_k, phi_k."""
from __future__ import annotations

import numpy as np

MSUN_S = 4.925490947641267e-06          # G M_sun / c^3 in seconds


# ------------------------------------------------------------------ noise curves (one-sided PSD, 1/Hz)
_PSD_CACHE = {}


def psd(detector, f):
    f = np.asarray(f, float)
    if detector in SPACE:
        return SPACE[detector](f)
    if detector not in _PSD_CACHE:
        import lal
        import lalsimulation as ls
        fn = {'APlus': ls.SimNoisePSDaLIGOAPlusDesignSensitivityT1800042,
              'ET': ls.SimNoisePSDEinsteinTelescopeP1600143,
              'CE': ls.SimNoisePSDCosmicExplorerP1600143,
              'aLIGO': ls.SimNoisePSDaLIGODesignSensitivityT1800044,
              'O4': ls.SimNoisePSDaLIGOAdVO4T1800545}[detector]          # LIGO O4 projection (LIGO-T1800545)
        dfs, n = 0.125, 32769                                        # 0 .. 4096 Hz
        ser = lal.CreateREAL8FrequencySeries('psd', lal.LIGOTimeGPS(0), 0.0, dfs, lal.DimensionlessUnit, n)
        fn(ser, 1.0)                                                # these "FromFile" PSDs fill a series
        fg, Sg = np.arange(n)*dfs, np.array(ser.data.data)
        ok = Sg > 0
        _PSD_CACHE[detector] = (fg[ok], np.log(Sg[ok]))
    fg, lS = _PSD_CACHE[detector]
    return np.exp(np.interp(np.log(f), np.log(fg), lS))


C_SI = 299792458.0


def _robson(f, L, oms, acc=3e-15):
    """Sky-averaged sensitivity of a LISA-like triangle (Robson, Cornish & Liu 2019, arXiv 1803.01944, Eq. 13; the
    10/3 = 1/R includes the sky/polarisation average and the two independent TDI channels)."""
    fstar = C_SI/(2*np.pi*L)
    Poms = oms**2*(1 + (2e-3/f)**4)
    Pacc = acc**2*(1 + (0.4e-3/f)**2)*(1 + (f/8e-3)**4)
    return 10/(3*L**2)*(Poms + 2*(1 + np.cos(f/fstar)**2)*Pacc/(2*np.pi*f)**4)*(1 + 0.6*(f/fstar)**2)


def _galaxy(f, Tobs_yr=4):
    """Galactic white-dwarf confusion noise, Robson et al. 2019 Eq. (14) (4-yr fit unless Tobs_yr = 1)."""
    al, be, ka, ga, fk = {1: (0.171, 292.0, 1020.0, 1680.0, 2.15e-3), 2: (0.165, 299.0, 611.0, 1340.0, 1.73e-3),
                          4: (0.138, -221.0, 521.0, 1680.0, 1.13e-3)}[Tobs_yr]
    return 9e-45*f**(-7/3)*np.exp(-f**al + be*f*np.sin(ka*f))*(1 + np.tanh(ga*(fk - f)))


def _lisa(f):
    return _robson(f, 2.5e9, 1.5e-11) + _galaxy(f)


def _taiji(f):
    """Taiji: Robson form with L = 3e9 m, 8 pm/sqrt(Hz) OMS (Ruan et al. 2020, IJMPA 35 2050075); Galactic foreground as
    for LISA."""
    return _robson(f, 3e9, 8e-12) + _galaxy(f)


def _tianqin(f):
    """TianQin sky-averaged sensitivity (Wang et al. 2019, PRD 100 043003, Eq. 2): L = sqrt(3) 1e5 km, S_a^1/2 = 1e-15
    m s^-2 Hz^-1/2, S_x^1/2 = 1 pm Hz^-1/2.  Its Galactic foreground is weaker and not included."""
    L = np.sqrt(3)*1e8
    fstar = C_SI/(2*np.pi*L)
    return 10/(3*L**2)*(4*1e-30/(2*np.pi*f)**4*(1 + 1e-4/f) + 1e-24)*(1 + 0.6*(f/fstar)**2)


SPACE = {'LISA': _lisa, 'TianQin': _tianqin, 'Taiji': _taiji}
BAND = {'APlus': (10.0, 4096.0), 'ET': (3.0, 4096.0), 'CE': (5.0, 4096.0), 'aLIGO': (10.0, 4096.0), 'O4': (10.0, 4096.0),
        'LISA': (1e-5, 1.0), 'TianQin': (1e-5, 1.0), 'Taiji': (1e-5, 1.0)}
# sky/polarisation-averaged response R = <F_+^2>: the ground PSDs are per instrument (L-shaped: 1/5; ET: three 60-degree
# interferometers, 3 x 3/4 x 1/5); the space curves above are already sky-averaged (R folded in).
SKY_R = {'APlus': 0.2, 'aLIGO': 0.2, 'O4': 0.2, 'CE': 0.2, 'ET': 0.45, 'LISA': 1.0, 'TianQin': 1.0, 'Taiji': 1.0}
MPC_S = 3.0856775814913673e22/C_SI       # 1 Mpc in seconds


def luminosity_distance_mpc(z):
    from astropy.cosmology import Planck18
    return float(Planck18.luminosity_distance(z).value)


def physical_amplitude(M_src, z, eta=2.5/3.5**2):
    """Orientation- and sky-averaged detector-frame amplitude of the (2,2,0) mode, as the amplitude of the single real
    damped cosine that RingdownModel uses, for a merger remnant of source-frame mass M_src at redshift z.
    Kamaretsos et al. 2012 (PRD 85 024018): A_22 = 0.864 eta at t_peak + 10 M, in h_+ - i h_x = (M_z/D_L) sum A Y_lm e^{-i w t}.
    Averaging |h_+|^2 + |h_x|^2 over the phase and over inclination (m = +-2: 2 x 1/4pi) gives the single-cosine
    amplitude (M_z/D_L) A_22/sqrt(pi); with the sky-averaged PSD S_n/R the SNR is then 4 int |h~|^2 R/S_n df.
    Default eta: mass ratio 2.5, consistent with chi_f ~ 0.6 and A_33/A_22 = 0.44 (1 - 4 eta)^0.45 = 0.21."""
    Mz_s = (1 + z)*M_src*MSUN_S
    DL_s = luminosity_distance_mpc(z)*MPC_S
    return Mz_s/DL_s*0.864*eta/np.sqrt(np.pi)


# ------------------------------------------------------------------ Kerr frequencies
_KERR = {}


def kerr_omega(l, m, n, chi):
    import qnm
    if (l, m, n) not in _KERR:
        _KERR[(l, m, n)] = qnm.modes_cache(s=-2, l=l, m=m, n=n)
    return complex(_KERR[(l, m, n)](a=float(chi))[0])


# ------------------------------------------------------------------ model
class RingdownModel:
    """modes: list of (l, m, n).  shifts: dict name -> {mode: callable(chi) -> complex dimensionless shift per unit
    parameter}.  Physical parameters: lnM, chi, then the shift parameters in the order of `shifts`."""

    def __init__(self, modes, shifts=None, convention='FH', extra=None, extra_params=()):
        self.modes = list(modes)
        self.convention = convention
        self.shifts = dict(shifts or {})
        self.extra = extra                  # optional non-linear term: extra(mode, chi, pars) -> complex shift
        self.phys = ['lnM', 'chi'] + list(self.shifts) + list(extra_params)
        self.names = self.phys + [f'{p}_{l}{m}{n}' for (l, m, n) in self.modes for p in ('lnA', 'phi')]

    def omegas(self, chi, pars):
        out = []
        for mode in self.modes:
            w = kerr_omega(*mode, chi)
            for name, table in self.shifts.items():
                if mode in table:
                    w += pars[name]*table[mode](chi)
            if self.extra is not None:
                w += self.extra(mode, chi, pars)
            out.append(w)
        return out

    def htilde(self, f, theta):
        d = dict(zip(self.names, theta))
        Ms = np.exp(d['lnM'])*MSUN_S
        h = np.zeros_like(f, dtype=complex)
        for (l, m, n), w in zip(self.modes, self.omegas(d['chi'], d)):
            fk, tk = w.real/(2*np.pi*Ms), -Ms/w.imag
            A, ph = np.exp(d[f'lnA_{l}{m}{n}']), d[f'phi_{l}{m}{n}']
            if self.convention == 'FH':
                bm, bp = [(1/tk)/((1/tk)**2 + 4*np.pi**2*(f + s*fk)**2) for s in (-1, 1)]
                h += A/np.sqrt(2)*(np.exp(1j*ph)*bm + np.exp(-1j*ph)*bp)
            else:
                h += 0.5*A*(np.exp(1j*ph)/(1/tk - 2j*np.pi*(fk - f)) + np.exp(-1j*ph)/(1/tk + 2j*np.pi*(fk + f)))
        return h


def fisher(model, theta0, detector, rho, amp_ratios=None, nf=40000, steps=None, window=3.0):
    """Fisher matrix at theta0 (list, in model.names order).  rho = number: amplitudes are rescaled so the total SNR is
    rho; rho = None: theta0's amplitudes are physical (e.g. physical_amplitude) and the sky-averaged SNR follows from
    the PSD and SKY_R.  amp_ratios: {mode: A_k/A_first} overriding theta0's lnA's.  Returns (F, theta0_used, snr).
    window: integrate only over [min f_k/window, max f_k*window] (fiducial frequencies) intersected with the band.  The
    isolated-ringdown spectrum has power-law tails from its start at t = 0 (both conventions); far from the modes they
    are artefacts (the real signal there is the merger), and for a mode below the band they otherwise dominate the SNR.
    For a mode in the band the window changes rho by < 1%.  window=None integrates over the whole band."""
    theta0 = np.array(theta0, float)
    idx = {n: i for i, n in enumerate(model.names)}
    if amp_ratios:
        base = theta0[idx[f'lnA_{"".join(map(str, model.modes[0]))}']]
        for mode, rr in amp_ratios.items():
            theta0[idx['lnA_' + ''.join(map(str, mode))]] = base + np.log(rr)
    f1, f2 = BAND[detector]
    if window:
        d0 = dict(zip(model.names, theta0))
        fk = [w.real/(2*np.pi*np.exp(d0['lnM'])*MSUN_S) for w in model.omegas(d0['chi'], d0)]
        f1, f2 = max(f1, min(fk)/window), min(f2, max(fk)*window)
        if f1 >= f2:
            nP = len(model.names)
            return (np.zeros((nP, nP)), theta0, 0.0) if rho is None else (np.zeros((nP, nP)), theta0)
    f = np.geomspace(f1, f2, nf)
    Sn = psd(detector, f)/SKY_R[detector]
    df = np.gradient(f)
    def inner(a, b):
        return 4*np.real(np.sum(a*np.conj(b)/Sn*df))
    h0 = model.htilde(f, theta0)
    snr = np.sqrt(inner(h0, h0))
    if rho is not None:
        shift = np.log(rho/snr)
        for mode in model.modes:
            theta0[idx['lnA_' + ''.join(map(str, mode))]] += shift
        snr = rho
    steps = steps or {}
    derivs = []
    for i, name in enumerate(model.names):
        e = steps.get(name, 1e-6 if name in ('lnM', 'chi') else 1e-5)
        tp, tm = theta0.copy(), theta0.copy()
        tp[i] += e
        tm[i] -= e
        derivs.append((model.htilde(f, tp) - model.htilde(f, tm))/(2*e))
    F = np.array([[inner(a, b) for b in derivs] for a in derivs])
    return (F, theta0, snr) if rho is None else (F, theta0)


def covariance(F, names, keep=None):
    """Inverse Fisher, normalised before inversion (the matrix is badly scaled: ln A vs zeta)."""
    s = 1/np.sqrt(np.diag(F))
    C = np.linalg.inv(F*s[:, None]*s[None, :])*s[:, None]*s[None, :]
    return C


def sigma(F, names):
    C = covariance(F, names)
    return {n: float(np.sqrt(C[i, i])) for i, n in enumerate(names)}, C


def bias(F, names, dhdtheta_true):
    """Cutler-Vallisneri-type linear bias on all parameters from an unmodelled signal component (handled by callers)."""
    raise NotImplementedError


def validate():
    """1) sigma scales as 1/rho; 2) derivative step independence; 3) single-mode (f, tau) Fisher vs the white-noise
    closed form of Berti, Cardoso & Will 2006 (their Eqs. for Q >> 1: rho sigma_f / f -> 1/(sqrt(2) pi Q) ... checked
    numerically here only through scaling)."""
    model = RingdownModel([(2, 2, 0)])
    th = [np.log(60.0), 0.69, 0.0, 0.0]
    out = []
    for rho in (10.0, 100.0):
        F, t0 = fisher(model, th, 'APlus', rho)
        s, _ = sigma(F, model.names)
        out.append(s)
        print(f'rho={rho:5.0f}: sigma(lnM) = {s["lnM"]:.4e}  sigma(chi) = {s["chi"]:.4e}')
    print(f'ratio (should be 10): {out[0]["lnM"]/out[1]["lnM"]:.4f} {out[0]["chi"]/out[1]["chi"]:.4f}')
    for st in (1e-5, 1e-6, 1e-7):
        F, t0 = fisher(model, th, 'APlus', 100.0, steps={'lnM': st, 'chi': st})
        s, _ = sigma(F, model.names)
        print(f'step {st:.0e}: sigma(lnM) = {s["lnM"]:.6e}  sigma(chi) = {s["chi"]:.6e}')


if __name__ == '__main__':
    validate()
