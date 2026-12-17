"""vvi_tend_sim.py
Hemodynamic plant + VVI pacing with post-T-wave diastolic timing (T_end-V)
in atrial fibrillation with preserved LVEF.

Plant: Simaan, Ferreira, Chen, Antaki & Galati, IEEE Trans. Control Syst. Technol.
17(1):15-28 (2009): 5-state lumped model = time-varying-elastance LV (double-Hill
activation), passive left-atrial compliance, 4-element Windkessel afterload.
The rhythm model (AF conduction) and the controller (VVI, T_end-V timing) are
modelling assumptions written for this simulation, not taken from a paper.

Run:  python vvi_tend_sim.py      (needs numpy, scipy)
"""
import numpy as np
from dataclasses import dataclass
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

_trapz = getattr(np, "trapezoid", None) or np.trapz

# ---------------------------------------------------------------- plant
@dataclass
class Plant:
    Rs: float = 1.0      # systemic vascular resistance        [mmHg*s/ml]
    Rm: float = 0.005    # mitral valve resistance
    Ra: float = 0.001    # aortic valve resistance
    Rc: float = 0.0398   # characteristic (aortic) resistance
    Cr: float = 4.4      # left-atrial compliance, passive = no atrial kick (AF)  [ml/mmHg]
    Cs: float = 1.33     # systemic arterial compliance
    Ca: float = 0.08     # aortic compliance
    Ls: float = 0.0005   # aortic inertance                    [mmHg*s^2/ml]
    Emax: float = 2.5    # end-systolic elastance [mmHg/ml]. Simaan's healthy value 2.0 gives
                         # EF ~52% here with a passive LA; 2.5 gives EF ~57% (preserved LVEF)
    Emin: float = 0.06   # diastolic elastance (raise for a stiffer, HFpEF-like LV)
    V0: float = 10.0     # unstressed LV volume [ml]


def En(tn):
    """Double-Hill normalized elastance, tn = (t - t_onset) / Tmax."""
    tn = np.maximum(tn, 0.0)
    a = (tn / 0.7) ** 1.9
    return 1.55 * a / (1.0 + a) / (1.0 + (tn / 1.17) ** 21.9)


def elastance(t, p, acts):
    """acts = [(t_onset, Tmax, Emax), ...] for the previous and current beat; the
    previous beat's relaxation tail is kept if the next beat arrives early."""
    act = 0.0
    for t0, Tmax, Em in acts:
        if t >= t0:
            act = max(act, (Em - p.Emin) * En((t - t0) / Tmax))
    return p.Emin + act


def rhs(t, x, p, acts):
    V, Pla, Pa, Pao, Q = x
    Plv = elastance(t, p, acts) * (V - p.V0)
    Qm = max(Pla - Plv, 0.0) / p.Rm            # mitral valve: ideal diode + Rm
    Qa = max(Plv - Pao, 0.0) / p.Ra            # aortic valve: ideal diode + Ra
    return [Qm - Qa,                            # dV_LV/dt
            ((Pa - Pla) / p.Rs - Qm) / p.Cr,    # dP_LA/dt
            (Q - (Pa - Pla) / p.Rs) / p.Cs,     # dP_A/dt
            (Qa - Q) / p.Ca,                    # dP_Ao/dt
            (Pao - Pa - p.Rc * Q) / p.Ls]       # dQ_T/dt


def avc_event(t, x, p, acts):
    """Aortic valve closure (A2 of S2): P_LV falls below P_Ao."""
    return elastance(t, p, acts) * (x[0] - p.V0) - x[3]
avc_event.direction = -1


def find_avc(sol, t0, t1, p, acts, dt=1e-3):
    """First aortic valve closure after t0 + 50 ms: the first downward crossing of
    P_LV - P_Ao, bracketed on a 1-ms grid and refined with brentq, both on the dense
    output. (solve_ivp's own event search can raise 'f(a) and f(b) must have different
    signs' with LSODA, because it brackets with step values and refines on the
    interpolant.) Returns None if the valve does not close before t1."""
    tg = np.arange(t0 + 0.05, t1, dt)
    if len(tg) < 2:
        return None
    y = sol.sol(tg)
    g = np.array([elastance(t, p, acts) for t in tg]) * (y[0] - p.V0) - y[3]
    idx = np.nonzero((g[:-1] > 0) & (g[1:] <= 0))[0]
    if len(idx) == 0:
        return None
    i = idx[0]
    if g[i + 1] == 0.0:
        return tg[i + 1]
    return brentq(lambda t: avc_event(t, sol.sol(t), p, acts), tg[i], tg[i + 1], xtol=1e-7)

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
    mode: str = "fixed"       # "fixed": classic VVI; "tend": escape timed from T_end
    LR: float = 70.0          # lower rate [bpm]; LRI = 60/LR is the longest V-V interval
    URL: float = 120.0        # highest paced rate in "tend" mode [bpm]; URI = 60/URL
    VRP: float = 0.25         # ventricular refractory period [s]
    DI0: float = 0.50         # nominal T_end -> V interval [s]
    di_amp: float = 0.0       # amplitude of the imposed DI oscillation [s]
    di_freq: float = 0.25     # its frequency [Hz]
    di_sd: float = 0.0        # SD of a random beat-to-beat DI component [s]
    tend_offset: float = 0.0  # sensed T_end marker minus aortic valve closure [s] (e.g. P2 lag)
    Emax_paced: float = 1.0   # contractility factor of paced beats (<1: RV-pacing dyssynchrony)

    def di_target(self, k, t_tend, rng):
        """Target diastolic interval of beat k. Replace with the HRV predictor's output."""
        return (self.DI0 + self.di_amp * np.sin(2 * np.pi * self.di_freq * t_tend)
                + self.di_sd * rng.standard_normal())

# ---------------------------------------------------------------- closed loop
def simulate(plant=None, pacer=None, af=None, T=120.0, seed=0, kappa_pot=0.0, x0=None,
             record=False):
    """Beat-by-beat closed-loop simulation; returns one dict per beat.
    kappa_pot (optional, default off): post-extrasystolic potentiation,
    Emax_k = Emax * clip(1 + kappa_pot*(RR_{k-1}/RR_{k-2} - 1), 0.7, 1.3).
    x0: initial state [V_LV, P_LA, P_A, P_Ao, Q_T]. The model is closed, so
        V_LV + C_R*P_LA + C_S*P_A + C_A*P_Ao stays constant: x0 fixes the circulating
        volume and therefore the level of cardiac output.
    record: also keep each beat's waveforms (key 'wave': t, P_LV, P_Ao, P_LA, V_LV, Q_A)."""
    p = plant or Plant()
    pc = pacer or Pacer()
    af = af or AFConduction()
    rng = np.random.default_rng(seed)
    x = np.array(x0 if x0 is not None else [120.0, 8.0, 80.0, 80.0, 0.0], dtype=float)
    t_k, rr1, rr2, kind, k = 0.0, 0.8, 0.8, "paced", 0
    LRI, URI = 60.0 / pc.LR, 60.0 / pc.URL
    acts, beats = [], []
    while t_k < T:
        Em = p.Emax * np.clip(1 + kappa_pot * (rr1 / rr2 - 1), 0.7, 1.3)
        Em *= pc.Emax_paced if kind == "paced" else 1.0
        Tmax = 0.2 + 0.15 * np.clip(rr1, 0.3, 1.5)        # activation length follows preceding RR
        acts = acts[-1:] + [(t_k, Tmax, Em)]
        t_int = t_k + af.draw(rng)                          # next conducted AF beat
        sol = solve_ivp(rhs, (t_k, t_k + LRI), x, method="LSODA",
                        dense_output=True, max_step=2e-3, rtol=1e-6, atol=1e-6, args=(p, acts))
        t_avc = find_avc(sol, t_k, t_k + LRI, p, acts)
        t_tend = (t_avc if t_avc is not None else t_k + 1.1 * Tmax) + pc.tend_offset
        if pc.mode == "tend":
            t_pace = float(np.clip(t_tend + pc.di_target(k, t_tend, rng), t_k + URI, t_k + LRI))
        else:
            t_pace = t_k + LRI
        if t_k + pc.VRP < t_int < t_pace:
            t_next, nxt = t_int, "sensed"                   # intrinsic beat inhibits the pace
        else:
            t_next, nxt = t_pace, "paced"
        tt = np.linspace(t_k, t_next, 600)
        y = sol.sol(tt)
        Plv = np.array([elastance(ti, p, acts) for ti in tt]) * (y[0] - p.V0)
        Qa = np.maximum(Plv - y[3], 0.0) / p.Ra          # aortic valve flow [ml/s]
        edv, esv, rr = y[0, 0], y[0].min(), t_next - t_k
        # RR_prev = interval ending at this beat (its filling time); RR, DI = intervals after it
        beats.append(dict(t=t_k, kind=kind, RR_prev=rr1, RR=rr, QT=t_tend - t_k, DI=t_next - t_tend,
                          EDV=edv, ESV=esv, SV=edv - esv, EF=(edv - esv) / edv,
                          SBP=y[3].max(), DBP=y[3].min(), MAP=_trapz(y[3], tt) / rr,
                          LAP=_trapz(y[1], tt) / rr, LVEDP=Plv[0], Emax=Em,
                          SV_ej=_trapz(Qa, tt)))        # volume ejected through the aortic valve
        if record:
            beats[-1]["wave"] = dict(t=tt, Plv=Plv, Pao=y[3], Pla=y[1], V=y[0], Qa=Qa)
        x = sol.sol(t_next)
        rr2, rr1, t_k, kind, k = rr1, rr, t_next, nxt, k + 1
    return beats


def summary(beats, skip=15.0):
    b = [d for d in beats if d["t"] >= skip]
    a = {key: np.array([d[key] for d in b]) for key in b[0] if key not in ("kind", "wave")}  # RR = interval after each beat
    dur = a["RR"].sum()
    rr_ms = 1000 * a["RR"]
    return dict(HR=60 * len(b) / dur, RR_SD_ms=rr_ms.std(ddof=1),
                RMSSD_ms=np.sqrt(np.mean(np.diff(rr_ms) ** 2)),
                paced_pct=100 * np.mean([d["kind"] == "paced" for d in b]),
                SV=a["SV"].mean(), SV_CV_pct=100 * a["SV"].std(ddof=1) / a["SV"].mean(),
                EF_pct=100 * a["EF"].mean(), EDV=a["EDV"].mean(),
                CO_Lmin=a["SV"].sum() / dur * 60 / 1000,
                MAP=np.sum(a["MAP"] * a["RR"]) / dur, SBP=a["SBP"].mean(), DBP=a["DBP"].mean(),
                LAP=np.sum(a["LAP"] * a["RR"]) / dur,
                QT_ms=1000 * a["QT"].mean(), DI_ms=1000 * a["DI"].mean())


SCENARIOS = {
    "AF, backup VVI 40":             dict(pacer=Pacer(mode="fixed", LR=40)),
    "AF + VVI 70 (fixed LRI)":       dict(pacer=Pacer(mode="fixed", LR=70)),
    "AF + VVI T_end-V, fixed DI":    dict(pacer=Pacer(mode="tend", LR=50, DI0=0.50)),
    "AF + VVI T_end-V, variable DI": dict(pacer=Pacer(mode="tend", LR=50, DI0=0.50,
                                                      di_amp=0.06, di_sd=0.015)),
    "AV block + VVI 70 (fixed LRI)": dict(pacer=Pacer(mode="fixed", LR=70),
                                          af=AFConduction(conducts=False)),
    "AV block + VVI T_end-V, variable DI": dict(pacer=Pacer(mode="tend", LR=50, DI0=0.50,
                                                            di_amp=0.06, di_sd=0.015),
                                                af=AFConduction(conducts=False)),
}

if __name__ == "__main__":
    for name, kw in SCENARIOS.items():
        s = summary(simulate(T=180.0, seed=1, **kw))      # settings of scenario_summary.csv
        print(f"{name:31s} " + "  ".join(f"{k}={v:.1f}" for k, v in s.items()))
