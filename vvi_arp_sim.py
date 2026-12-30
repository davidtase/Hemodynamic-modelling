"""vvi_arp_sim.py
Hemodynamic plant + VVI pacing timed from the end of the absolute refractory period
(ARP-V) in atrial fibrillation with preserved LVEF, with breathing and heart-rate
variability (HRV).

Version 2: respiration and HRV
  * Plant (8 states). Simaan's left heart and systemic arteries [1], unchanged, plus a
    right ventricle, systemic veins and pulmonary arteries from Smith et al. [2]. The
    two ventricles, the pulmonary vessels, the left atrium and the aortic root sit in
    the thorax and feel the pleural pressure P_th(t); the systemic arteries and veins
    do not [2, 3]. Each breath therefore changes venous return, RV and LV filling and
    LV afterload, as in a breathing patient.
  * Breathing. Every breath has its own random duration, inspiratory fraction and
    depth (means: Tobin 1983; breath-to-breath CVs: Tobin 1988). The pleural swing is
    3 cmH2O = 2.2 mmHg for a breath of nominal depth (West). P_th is modelled as its
    deviation from the mean: a constant pleural pressure only shifts the operating
    point, which the circulating volume already sets.
  * ARP-V delay with HRV:
        D*_k = D0 - 2 A_RSA (b(t_flag) - 1/2) + x_pink(t_flag)
    b(t) is the breathing signal (0 at end-expiration, the breath depth at
    end-inspiration). The first term is respiratory sinus arrhythmia (RSA) locked to
    breathing: the delay is shortest at end-inspiration. x_pink is 1/f noise in
    0.003-0.4 Hz made by spectral synthesis (Timmer & Koenig 1995).
    Two versions of the noise term: A (default) is the 1/f noise above, which stops at
    0.4 Hz; B has the same 1/f part up to a corner f_c = 0.15 Hz and is flat (white)
    from there to the highest frequency a beat-by-beat delay can carry, 1/(2*mean RR).
    The version-1 terms (a free-running sinusoid and white noise) are kept for
    comparison: d_amp, d_freq, d_sd.

The timing reference is still only the absolute refractory period (ARP), counted
from each ventricular event t_k: its end, t_k + ARP, is the flag point from which the
pacemaker may deliver the stimulus, after the delay D*_k. T_end is not measured.

The rhythm model (AF conduction), the breathing generator and the controller (VVI,
ARP-V timing, RSA and pink-noise delay) are modelling assumptions written for this
simulation, built on the cited data, not taken from one paper.

Aortic valve closure is still located on every beat, but only to report QT and the
diastolic interval DI, and to check that no stimulus lands before the end of
systole. The pacer never uses it.

[1] Simaan, Ferreira, Chen, Antaki & Galati, IEEE Trans Control Syst Technol
    17(1):15-28, 2009.
[2] Smith, Chase, Nokes, Shaw & Wake, Med Eng Phys 26(2):131-139, 2004. Values from
    the authors' CellML version; that file labels the units kPa, but the numbers are
    the paper's mmHg values (P_th = -4, E_es,lvf = 2.88, R_sys = 1.09 only make sense
    in mmHg).
[3] Lu, Clark, Ghorbel, Ware & Bidani, Am J Physiol Heart Circ Physiol
    281:H2661-H2679, 2001.
[4] Kovacs, Berghold, Scheidl & Olschewski, Eur Respir J 34(4):888-894, 2009
    (mean PAP at rest in healthy subjects 14.0 +- 3.3 mmHg).
[5] Humbert et al., 2022 ESC/ERS Guidelines for pulmonary hypertension, Eur Heart J
    43(38):3618-3731, 2022 (PH: mean PAP > 20 mmHg; pre-capillary PH: PVR > 2 WU).

Run:  python3 vvi_arp_sim.py      (needs numpy, scipy; about 2-3 min on 8 cores)
Writes scenario_summary_arp.csv (seed 1, 180 s per scenario, first 15 s discarded).
"""
import csv
import math
import os
from bisect import bisect_right

import numpy as np
from dataclasses import dataclass
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

_trapz = getattr(np, "trapezoid", None) or np.trapz

# ---------------------------------------------------------------- plant
@dataclass
class Plant:
    # left heart and systemic arteries: Simaan et al. 2009
    Rs: float = 1.0      # systemic vascular resistance, arteries -> veins  [mmHg*s/ml]
    Rm: float = 0.005    # mitral valve resistance
    Ra: float = 0.001    # aortic valve resistance
    Rc: float = 0.0398   # characteristic (aortic) resistance
    Cr: float = 4.4      # left atrium + pulmonary veins, passive = no atrial kick (AF)  [ml/mmHg]
    Cs: float = 1.33     # systemic arterial compliance
    Ca: float = 0.08     # aortic root compliance
    Ls: float = 0.0005   # aortic inertance                    [mmHg*s^2/ml]
    Emax: float = 2.5    # LV end-systolic elastance [mmHg/ml]. Simaan's healthy value 2.0 gives
                         # EF ~52% with a passive LA; 2.5 gives EF ~57% (preserved LVEF)
    Emin: float = 0.06   # LV diastolic elastance (raise for a stiffer, HFpEF-like LV)
    V0: float = 10.0     # unstressed LV volume [ml]
    # right heart, systemic veins and pulmonary arteries: Smith et al. 2004
    Csv: float = 169.5   # systemic venous compliance, 1/E_vc (E_vc = 0.0059 mmHg/ml)  [ml/mmHg]
    Rt: float = 0.0237   # tricuspid valve resistance (veins -> RV)  [mmHg*s/ml]
    Rpv: float = 0.0055  # pulmonary valve resistance
    Cpa: float = 2.71    # pulmonary arterial compliance, 1/E_pa (E_pa = 0.369 mmHg/ml)
    Rp: float = 0.06     # pulmonary vascular resistance: 1 Wood unit, a normal value (PH needs > 2 WU) [5].
                         # Gives a mean PAP of 14.6 mmHg (normal 14.0 +- 3.3 [4]). Smith's 0.1552
                         # (2.6 WU) gives 22 mmHg, above the 20 mmHg that defines PH [5]
    EesR: float = 0.585  # RV end-systolic elastance [mmHg/ml]
    P0R: float = 0.2157  # RV end-diastolic pressure scale [mmHg]
    lamR: float = 0.023  # RV end-diastolic stiffness [1/ml]


STATE = ("V_LV", "P_LA", "P_A", "P_Ao", "Q_T", "P_SV", "V_RV", "P_PA")
THORAX = (1, 3, 7)       # pressure states inside the thorax (besides the two ventricles)


def En(tn):
    """Double-Hill normalized elastance, tn = (t - t_onset) / Tmax; peaks at 1."""
    tn = max(tn, 0.0)
    a = (tn / 0.7) ** 1.9
    return 1.55 * a / (1.0 + a) / (1.0 + (tn / 1.17) ** 21.9)


def activation(t, p, acts):
    """acts = [(t_onset, Tmax, Emax), ...] for the previous and current beat; the
    previous beat's relaxation tail is kept if the next beat arrives early.
    Returns the LV elastance E(t) and the activation e(t) in [0, 1] that drives the RV
    (both ventricles are activated together)."""
    aL = e = 0.0
    for t0, Tmax, Em in acts:
        if t >= t0:
            en = En((t - t0) / Tmax)
            aL = max(aL, (Em - p.Emin) * en)
            e = max(e, en)
    return p.Emin + aL, min(e, 1.0)


def elastance(t, p, acts):
    return activation(t, p, acts)[0]


def p_rv(Vr, e, p):
    """RV transmural pressure, Smith et al.: e*E_es*V + (1-e)*P0*(exp(lambda*V) - 1)."""
    return e * p.EesR * Vr + (1.0 - e) * p.P0R * (math.exp(p.lamR * Vr) - 1.0)


def stressed_volume(x, p, pth=0.0):
    """Circulating (stressed) volume; constant along a run. Intrathoracic compliances
    hold C*(P - P_th)."""
    V, Pla, Pa, Pao, Q, Psv, Vr, Ppa = x
    return (V - p.V0 + Vr + p.Cr * (Pla - pth) + p.Cs * Pa + p.Ca * (Pao - pth)
            + p.Csv * Psv + p.Cpa * (Ppa - pth))


def rhs(t, x, p, acts, br):
    V, Pla, Pa, Pao, Q, Psv, Vr, Ppa = x
    E, e = activation(t, p, acts)
    pth, dpth = br.pth(t)
    Plv = E * (V - p.V0) + pth                 # absolute pressures = transmural + P_th
    Prv = p_rv(Vr, e, p) + pth
    Qm = max(Pla - Plv, 0.0) / p.Rm            # mitral valve: ideal diode + Rm
    Qa = max(Plv - Pao, 0.0) / p.Ra            # aortic valve
    Qt = max(Psv - Prv, 0.0) / p.Rt            # tricuspid valve (venous return)
    Qpv = max(Prv - Ppa, 0.0) / p.Rpv          # pulmonary valve
    Qs = (Pa - Psv) / p.Rs                     # systemic arteries -> veins
    Qp = (Ppa - Pla) / p.Rp                    # pulmonary arteries -> left atrium
    return [Qm - Qa,                            # dV_LV/dt
            (Qp - Qm) / p.Cr + dpth,            # dP_LA/dt
            (Q - Qs) / p.Cs,                    # dP_A/dt
            (Qa - Q) / p.Ca + dpth,             # dP_Ao/dt
            (Pao - Pa - p.Rc * Q) / p.Ls,       # dQ_T/dt
            (Qs - Qt) / p.Csv,                  # dP_SV/dt
            Qt - Qpv,                           # dV_RV/dt
            (Qpv - Qp) / p.Cpa + dpth]          # dP_PA/dt


def avc_gap(t, x, p, acts, br):
    """P_LV - P_Ao: positive while the aortic valve is open."""
    return elastance(t, p, acts) * (x[0] - p.V0) + br.pth(t)[0] - x[3]


def find_avc(sol, t0, t1, p, acts, br, dt=1e-3):
    """First aortic valve closure after t0 + 50 ms: the first downward crossing of
    P_LV - P_Ao, bracketed on a 1-ms grid and refined with brentq, both on the dense
    output. Returns None if the valve does not close before t1."""
    tg = np.arange(t0 + 0.05, t1, dt)
    if len(tg) < 2:
        return None
    y = sol.sol(tg)
    g = np.array([avc_gap(t, y[:, i], p, acts, br) for i, t in enumerate(tg)])
    idx = np.nonzero((g[:-1] > 0) & (g[1:] <= 0))[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    if g[i + 1] == 0.0:
        return tg[i + 1]
    return brentq(lambda t: avc_gap(t, sol.sol(t), p, acts, br), tg[i], tg[i + 1], xtol=1e-7)

# ---------------------------------------------------------------- breathing
def _lognormal(rng, mean, cv):
    s2 = math.log(1.0 + cv * cv)
    return float(rng.lognormal(math.log(mean) - s2 / 2.0, math.sqrt(s2)))


@dataclass
class Breathing:
    on: bool = True
    period: float = 3.75      # mean breath duration T_br [s] = 16 breaths/min [Tobin 1983]
    period_cv: float = 0.21   # breath-to-breath CV of the duration [Tobin 1988]
    ti_frac: float = 0.42     # mean inspiratory fraction Ti/Ttot [Tobin 1983]
    ti_cv: float = 0.18       # its breath-to-breath CV [Tobin 1988]
    depth_cv: float = 0.33    # CV of the breath depth, as for tidal volume [Tobin 1988]
    dP: float = 2.2           # pleural swing of a nominal breath [mmHg] (3 cmH2O) [West]

    def make(self, rng, T):
        return BreathTrain(self, rng, T)


class BreathTrain:
    """One realization of breathing. Breath i starts at t_on[i], inspires for Ti[i]
    and expires for Te[i]; depth a[i] (mean 1). The breathing signal is
        b(t) = a_i * (1 - cos(pi*tau/Ti)) / 2           inspiration, tau = t - t_on
        b(t) = a_i * (1 + cos(pi*(tau - Ti)/Te)) / 2    expiration
    (time mean 1/2) and the pleural pressure P_th(t) = -dP * (b(t) - 1/2)."""

    def __init__(self, cfg, rng, T):
        self.on, self.dP = cfg.on, (cfg.dP if cfg.on else 0.0)
        self.t_on, self.ti, self.te, self.a = [], [], [], []
        if not self.on:
            return
        t = -float(rng.uniform(0.0, cfg.period))          # random phase at t = 0
        while t < T + 10.0:
            dur = _lognormal(rng, cfg.period, cfg.period_cv)
            fr = float(np.clip(rng.normal(cfg.ti_frac, cfg.ti_frac * cfg.ti_cv), 0.25, 0.65))
            self.t_on.append(t)
            self.ti.append(fr * dur)
            self.te.append((1.0 - fr) * dur)
            self.a.append(_lognormal(rng, 1.0, cfg.depth_cv))
            t += dur

    def b(self, t):
        """Breathing signal b(t), its time derivative, breath index, inspiring?"""
        if not self.on:
            return 0.5, 0.0, 0, False
        i = max(bisect_right(self.t_on, t) - 1, 0)
        tau, ti, te, a = t - self.t_on[i], self.ti[i], self.te[i], self.a[i]
        if tau < ti:
            return (a * 0.5 * (1.0 - math.cos(math.pi * tau / ti)),
                    a * 0.5 * math.pi / ti * math.sin(math.pi * tau / ti), i, True)
        s = min((tau - ti) / te, 1.0)
        return (a * 0.5 * (1.0 + math.cos(math.pi * s)),
                -a * 0.5 * math.pi / te * math.sin(math.pi * s), i, False)

    def pth(self, t):
        """Pleural pressure P_th(t) [mmHg, deviation from its mean] and dP_th/dt."""
        if not self.on:
            return 0.0, 0.0
        b, db, _, _ = self.b(t)
        return -self.dP * (b - 0.5), -self.dP * db

# ---------------------------------------------------------------- HRV: pink noise
def pink_noise(rng, T, sd, f_lo=0.003, f_hi=0.4, fs=4.0, beta=1.0):
    """1/f^beta Gaussian noise by spectral synthesis (Timmer & Koenig 1995): random
    Fourier coefficients with E|X_k|^2 = S(f_k) = f_k^-beta in [f_lo, f_hi], zero
    outside, then an inverse FFT. The record spans at least 2/f_lo, so a short run
    sees the slow components as a drift, not as a forced periodic wave. Scaled so the
    process SD over the band is `sd`. Returns the time grid and the samples."""
    n = 1 << int(math.ceil(math.log2(max(T + 20.0, 2.0 / f_lo) * fs)))
    f = np.fft.rfftfreq(n, 1.0 / fs)
    S = np.zeros_like(f)
    band = (f >= f_lo) & (f <= f_hi)
    S[band] = f[band] ** -beta
    X = (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)) * np.sqrt(S / 2.0)
    x = np.fft.irfft(X, n)
    x *= sd / math.sqrt(2.0 * S.sum() / n ** 2)    # E[x^2] = 2*sum(S)/n^2 (S = 0 at f = 0, fs/2)
    return np.arange(n) / fs, x

def pink_k(sd, f_lo=0.003, f_hi=0.4):
    """Constant K [s^2] of the version-A spectrum S(f) = K/f with SD `sd` in [f_lo, f_hi]."""
    return sd ** 2 / math.log(f_hi / f_lo)


def floor_sd(sd, fc, rr, f_lo=0.003):
    """SD of the version-B noise: variance K*(ln(fc/f_lo) + fN/fc - 1), with fN = 1/(2*rr)."""
    return math.sqrt(pink_k(sd) * (math.log(fc / f_lo) + 0.5 / rr / fc - 1.0))


def floor_noise(rng, n_beats, sd, fc, rr, f_lo=0.003):
    """Version B: 1/f noise with a white floor, one value per beat. One-sided spectrum
        S(f) = K/f  for f_lo <= f < fc,     S(f) = K/fc  for fc <= f <= fN = 1/(2*rr),
    with the K of version A (`sd` is the SD of version A), so both share the 1/f part.
    Spectral synthesis on the beat index k, sampling interval rr = nominal RR: the
    sequence has no aliasing and needs no interpolation, because the pacemaker uses
    exactly one value per beat. In cycles per beat the spectrum is exact; in Hz it holds
    for the nominal RR."""
    n = 1 << int(math.ceil(math.log2(max(n_beats, 2.0 / (f_lo * rr)))))
    f = np.fft.rfftfreq(n, rr)
    S = np.zeros_like(f)
    band = f >= f_lo
    S[band] = pink_k(sd) / np.minimum(f[band], fc)
    X = (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)) * np.sqrt(S * n / (4.0 * rr))
    X[-1] = math.sqrt(2.0) * X[-1].real            # the Nyquist coefficient is real: same mean power
    return np.fft.irfft(X, n)

# ---------------------------------------------------------------- rhythm
@dataclass
class AFConduction:
    conducts: bool = True     # False = complete AV block / AV-node ablation: every beat paced
    mean_rr: float = 1.15     # mean conducted RR [s] (slow ventricular response)
    cv: float = 0.30          # coefficient of variation of the conducted RR

    def draw(self, rng):
        if not self.conducts:
            return np.inf
        s2 = np.log(1.0 + self.cv ** 2)
        return rng.lognormal(np.log(self.mean_rr) - s2 / 2.0, np.sqrt(s2))

# ---------------------------------------------------------------- pacemaker
@dataclass
class Pacer:
    mode: str = "fixed"       # "fixed": classic VVI; "arp": ARP-V, pace timed from the end of the ARP
    LR: float = 70.0          # lower rate [bpm]; LRI = 60/LR is the longest V-V interval
    URL: float = 120.0        # highest paced rate in "arp" mode [bpm]; URI = 60/URL
    VRP: float = 0.25         # device ventricular refractory period: sensed events ignored [s]
    ARP: float = 0.25         # absolute refractory period counted from each V event [s];
                              # t_k + ARP is the flag point from which a pace may be delivered
    D0: float = 60 / 70 - 0.25  # nominal delay from the end of the ARP to the pace [s];
                              # ARP + D0 = 0.857 s, the LRI of VVI 70
    rsa_amp: float = 0.0      # A_RSA [s]: delay shortening at end-inspiration of a nominal breath
                              # (half the peak-to-trough swing), locked to the breathing signal
    rsa_sign: float = 1.0     # +1: shorter delay in inspiration (natural RSA); -1: anti-phase
    pink_sd: float = 0.0      # sigma_pink [s]: SD of the 1/f delay component
    floor_fc: float = 0.0     # version B: corner f_c [Hz] where the 1/f noise becomes white; 0 = version A
    d_amp: float = 0.0        # version 1: free-running delay sinusoid, NOT locked to breathing [s]
    d_freq: float = 0.25      # its frequency [Hz]
    d_sd: float = 0.0         # version 1: SD of a white beat-to-beat delay component [s]
    Emax_paced: float = 1.0   # contractility factor of paced beats (<1: RV-pacing dyssynchrony)

    def delay_target(self, t_flag, b, pink, rng):
        """Delay D*_k from the flag point (end of the ARP) to the pace. b: breathing
        signal at t_flag (1/2 on average); pink: the noise component of this beat."""
        return (self.D0 - 2.0 * self.rsa_sign * self.rsa_amp * (b - 0.5) + pink
                + self.d_amp * np.sin(2 * np.pi * self.d_freq * t_flag)
                + self.d_sd * rng.standard_normal())

    def noise(self, seed, T):
        """Noise term of the delay as a function of (t_flag, beat index k)."""
        if self.pink_sd <= 0:
            return lambda t, k: 0.0
        if self.floor_fc > 0:                                             # version B, per beat
            x = floor_noise(np.random.default_rng([seed, 4]), T * self.URL / 60.0 + 20.0,
                            self.pink_sd, self.floor_fc, self.ARP + self.D0)
            return lambda t, k: float(x[k])
        tg, xp = pink_noise(np.random.default_rng([seed, 3]), T, self.pink_sd)   # version A
        return lambda t, k: float(np.interp(t, tg, xp))


HRV = dict(rsa_amp=0.04, pink_sd=0.03)   # HRV version A: RSA 40 ms + pink 30 ms (SD ~44 ms)
HRV_B = dict(HRV, floor_fc=0.15)         # HRV version B: the same plus a white floor above 0.15 Hz (SD ~48 ms)

# steady state of VVI 70, all paced, no breathing (state at a beat onset). It fixes the
# circulating volume of every run: stressed_volume(X0) = 1214 ml, chosen so that the LV
# works where it did in the left-heart-only version (EDV ~125 ml, mean LAP ~9.5 mmHg).
X0 = np.array([124.92, 6.97, 74.74, 74.89, 3.97, 4.93, 106.33, 7.93])

# ---------------------------------------------------------------- closed loop
def simulate(plant=None, pacer=None, af=None, breathing=None, T=120.0, seed=0, kappa_pot=0.0,
             x0=None, record=False):
    """Beat-by-beat closed-loop simulation; returns one dict per beat.
    seed: the AF draws, the white delay noise, the breaths and the pink noise use
        separate random streams, so every scenario run with the same seed meets the
        same AF intervals and the same breaths.
    breathing: Breathing() by default (on); Breathing(on=False) for apnoea.
    kappa_pot (optional, default off): post-extrasystolic potentiation,
        Emax_k = Emax * clip(1 + kappa_pot*(RR_{k-1}/RR_{k-2} - 1), 0.7, 1.3).
    x0: initial state (see STATE), given at P_th = 0; the intrathoracic pressures are
        shifted by P_th(0), so the circulating volume does not depend on the breathing
        phase at t = 0. The model is closed: x0 fixes the circulating volume and
        therefore the level of cardiac output.
    record: also keep each beat's waveforms (key 'wave')."""
    p = plant or Plant()
    pc = pacer or Pacer()
    af = af or AFConduction()
    br = (breathing or Breathing()).make(np.random.default_rng([seed, 2]), T)
    rng_af = np.random.default_rng(seed)              # conducted AF intervals
    rng_d = np.random.default_rng([seed, 1])          # white delay noise (version 1)
    noise = pc.noise(seed, T)
    x = np.array(x0 if x0 is not None else X0, dtype=float)
    x[list(THORAX)] += br.pth(0.0)[0]
    t_k, rr1, rr2, kind, k = 0.0, 0.8, 0.8, "paced", 0
    LRI, URI = 60.0 / pc.LR, 60.0 / pc.URL
    acts, beats = [], []
    while t_k < T:
        Em = p.Emax * np.clip(1 + kappa_pot * (rr1 / rr2 - 1), 0.7, 1.3)
        Em *= pc.Emax_paced if kind == "paced" else 1.0
        Tmax = 0.2 + 0.15 * np.clip(rr1, 0.3, 1.5)        # activation length follows preceding RR
        acts = acts[-1:] + [(t_k, Tmax, Em)]
        t_int = t_k + af.draw(rng_af)                       # next conducted AF beat
        sol = solve_ivp(rhs, (t_k, t_k + LRI), x, method="LSODA", dense_output=True,
                        max_step=2e-3, rtol=1e-6, atol=1e-6, args=(p, acts, br))
        t_flag = t_k + pc.ARP                               # end of the ARP: pacing allowed from here
        b_flag = br.b(t_flag)[0]
        dstar = pc.delay_target(t_flag, b_flag, noise(t_flag, k), rng_d)
        if pc.mode == "arp":
            t_pace = float(np.clip(t_flag + dstar, t_k + URI, t_k + LRI))
        else:
            t_pace = t_k + LRI
        if t_k + pc.VRP < t_int < t_pace:
            t_next, nxt = t_int, "sensed"                   # intrinsic beat inhibits the pace
        else:
            t_next, nxt = t_pace, "paced"
        # observed only, never used by the pacer: aortic valve closure = end of systole
        t_avc = find_avc(sol, t_k, t_k + LRI, p, acts, br)
        if t_avc is None:
            t_avc = t_k + 1.1 * Tmax
        tt = np.linspace(t_k, t_next, 600)
        y = sol.sol(tt)
        ae = [activation(ti, p, acts) for ti in tt]
        pth = np.array([br.pth(ti)[0] for ti in tt])
        Plv = np.array([E for E, _ in ae]) * (y[0] - p.V0) + pth
        Prv = np.array([p_rv(v, e, p) for v, (_, e) in zip(y[6], ae)]) + pth
        Qa = np.maximum(Plv - y[3], 0.0) / p.Ra          # aortic valve flow [ml/s]
        Qpv = np.maximum(Prv - y[7], 0.0) / p.Rpv         # pulmonary valve flow [ml/s]
        edv, esv, rr = y[0, 0], y[0].min(), t_next - t_k
        b0, _, ib, insp = br.b(t_k)
        # RR_prev = interval ending at this beat (its filling time); RR, DI, D = intervals after it.
        # DI < 0 would mean the next beat started before this one finished ejecting.
        beats.append(dict(t=t_k, kind=kind, next=nxt, RR_prev=rr1, RR=rr, QT=t_avc - t_k,
                          DI=t_next - t_avc, D=t_next - t_flag, Dstar=dstar,
                          EDV=edv, ESV=esv, SV=edv - esv, EF=(edv - esv) / edv,
                          SBP=y[3].max(), DBP=y[3].min(), MAP=_trapz(y[3], tt) / rr,
                          LAP=_trapz(y[1], tt) / rr, LVEDP=Plv[0], Emax=Em,
                          SV_ej=_trapz(Qa, tt),          # volume ejected through the aortic valve
                          EDV_RV=y[6].max(), SV_RV=_trapz(Qpv, tt),   # RV: pulmonary valve flow
                          CVP=_trapz(y[5], tt) / rr, PAP=_trapz(y[7], tt) / rr,
                          PAS=y[7].max(), b=b0, breath=ib, insp=insp, Pth=pth[0]))
        if record:
            beats[-1]["wave"] = dict(t=tt, Plv=Plv, Pao=y[3], Pla=y[1], V=y[0], Qa=Qa,
                                     Prv=Prv, Ppa=y[7], Vrv=y[6], Psv=y[5], Pth=pth)
        x = sol.sol(t_next)
        rr2, rr1, t_k, kind, k = rr1, rr, t_next, nxt, k + 1
    return beats


def rr_intervals(pc, T, seed=0, af=None, breathing=None):
    """Beat times alone: the timing loop of simulate() without the plant, which never feeds
    back on the pacing (ARP-V mode). Same random streams, so it gives the same beats as
    simulate(). Returns arrays: t_k, RR_k [s], the RSA and noise terms of the delay [s],
    and 1 if beat k+1 is paced, 0 if it is a conducted AF beat."""
    af = af or AFConduction()
    br = (breathing or Breathing()).make(np.random.default_rng([seed, 2]), T)
    rng_af, rng_d, noise = np.random.default_rng(seed), np.random.default_rng([seed, 1]), pc.noise(seed, T)
    t, k, out = 0.0, 0, []
    while t < T:
        t_int, t_flag = t + af.draw(rng_af), t + pc.ARP
        b, x = br.b(t_flag)[0], noise(t_flag, k)
        dstar = pc.delay_target(t_flag, b, x, rng_d)
        t_next = float(np.clip(t_flag + dstar, t + 60.0 / pc.URL, t + 60.0 / pc.LR))
        paced = not t + pc.VRP < t_int < t_next
        t_next = t_next if paced else t_int
        out.append((t, t_next - t, -2.0 * pc.rsa_sign * pc.rsa_amp * (b - 0.5), x, paced))
        t, k = t_next, k + 1
    return tuple(np.array(out, dtype=float).T)


def resp_stats(b):
    """Respiratory variation over the beats b: within-breath systolic pressure variation
    SPV = max - min SBP, and LV / RV stroke volume variation (max - min) / mean, averaged
    over the breaths that hold at least 2 beats; and dSV_insp, the mean LV SV of beats
    that start in inspiration minus that of beats that start in expiration."""
    groups = {}
    for d in b:
        groups.setdefault(d["breath"], []).append(d)
    g = [v for v in groups.values() if len(v) >= 2]
    if not g or not any(d["insp"] for d in b) or all(d["insp"] for d in b):
        return dict(SPV_mmHg=0.0, SVV_pct=0.0, SVV_RV_pct=0.0, dSV_insp=0.0)
    rng_ = lambda v, k: (max(d[k] for d in v) - min(d[k] for d in v))
    ins = [d for d in b if d["insp"]]
    exp = [d for d in b if not d["insp"]]
    m = lambda v, k: float(np.mean([d[k] for d in v]))
    return dict(SPV_mmHg=float(np.mean([rng_(v, "SBP") for v in g])),
                SVV_pct=float(np.mean([100 * rng_(v, "SV") / m(v, "SV") for v in g])),
                SVV_RV_pct=float(np.mean([100 * rng_(v, "SV_RV") / m(v, "SV_RV") for v in g])),
                dSV_insp=m(ins, "SV") - m(exp, "SV"))


def summary(beats, skip=15.0):
    b = [d for d in beats if d["t"] >= skip]
    a = {key: np.array([d[key] for d in b]) for key in b[0] if key not in ("kind", "next", "wave")}
    dur = a["RR"].sum()                                  # RR = interval after each beat
    rr_ms = 1000 * a["RR"]
    di_pace = [d["DI"] for d in b if d["next"] == "paced"]
    tw = lambda k: np.sum(a[k] * a["RR"]) / dur          # time-weighted mean
    return dict(HR=60 * len(b) / dur, RR_SD_ms=rr_ms.std(ddof=1),
                RMSSD_ms=np.sqrt(np.mean(np.diff(rr_ms) ** 2)),
                paced_pct=100 * np.mean([d["kind"] == "paced" for d in b]),
                SV=a["SV"].mean(), SV_CV_pct=100 * a["SV"].std(ddof=1) / a["SV"].mean(),
                EF_pct=100 * a["EF"].mean(), EDV=a["EDV"].mean(),
                CO_Lmin=a["SV"].sum() / dur * 60 / 1000,
                MAP=tw("MAP"), SBP=a["SBP"].mean(), DBP=a["DBP"].mean(),
                LAP=tw("LAP"), CVP=tw("CVP"), PAP=tw("PAP"), SV_RV=a["SV_RV"].mean(),
                QT_ms=1000 * a["QT"].mean(), DI_ms=1000 * a["DI"].mean(),
                DI_pace_min_ms=1000 * min(di_pace) if di_pace else np.nan,
                **resp_stats(b))


D70 = 60 / 70 - 0.25          # ARP + D0 = 857 ms = the LRI of VVI 70, so rates can be compared
SCENARIOS = {
    "AF, backup VVI 40":              dict(pacer=Pacer(mode="fixed", LR=40)),
    "AF + VVI 70 (fixed LRI)":        dict(pacer=Pacer(mode="fixed", LR=70)),
    "AF + VVI ARP-V, fixed delay":    dict(pacer=Pacer(mode="arp", LR=50, D0=D70)),
    "AF + VVI ARP-V, HRV delay":      dict(pacer=Pacer(mode="arp", LR=50, D0=D70, **HRV)),
    "AF + VVI ARP-V, HRV delay + white floor": dict(pacer=Pacer(mode="arp", LR=50, D0=D70, **HRV_B)),
    "AV block + VVI 70 (fixed LRI)":  dict(pacer=Pacer(mode="fixed", LR=70),
                                           af=AFConduction(conducts=False)),
    "AV block + VVI ARP-V, HRV delay": dict(pacer=Pacer(mode="arp", LR=50, D0=D70, **HRV),
                                            af=AFConduction(conducts=False)),
    "AV block + VVI ARP-V, HRV delay + white floor": dict(pacer=Pacer(mode="arp", LR=50, D0=D70, **HRV_B),
                                                          af=AFConduction(conducts=False)),
}


def _run(name):
    return name, summary(simulate(T=180.0, seed=1, **SCENARIOS[name]))


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor() as ex:
        rows = dict(ex.map(_run, SCENARIOS))
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scenario_summary_arp.csv")
    keys = list(next(iter(rows.values())))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scenario"] + keys)
        for name, s in rows.items():
            w.writerow([name] + [f"{s[k]:.1f}" for k in keys])
    for name, s in rows.items():
        print(f"{name:46s} " + "  ".join(f"{k}={v:.1f}" for k, v in s.items()))
    print("wrote", os.path.basename(path))
