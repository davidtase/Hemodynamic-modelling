"""cardiac_output_sim.py
Cardiac output (CO) of the Simaan plant under VVI and ARP-V pacing
(pace timed from the end of the absolute refractory period; T_end is not measured).

Uses the plant, rhythm model and pacemaker of vvi_arp_sim.py unchanged.
CO is computed from the model's own aortic valve flow,
    Q_A(t) = max(P_LV - P_Ao, 0) / R_A,      CO = (1/T) * integral of Q_A dt,
reported in L/min. Four analyses:

  1. CO of the six scenarios, mean and SD over several AF seeds,
     plus the CO trace (10-beat moving average) of the four AF scenarios.
  2. CO against paced rate (all beats paced, fixed-rate VVI 40-160 bpm)
     and against the ARP-V delay D0 (all paced, D0 0.125-1.25 s, i.e. 160-40 bpm),
     with the observed QT and diastolic interval (stimulus after valve closure?).
  3. CO cost of the imposed delay variability (all paced, D0 = 607 ms, 70 bpm).
  4. Sensitivity of CO at 70 bpm to E_max, E_min and circulating volume.

Run:  python cardiac_output_sim.py     (numpy, scipy, matplotlib; ~3-5 min on 8 cores)
Writes co_scenarios.csv, co_sweeps.csv, co_sensitivity.csv, co_results.png
"""
import csv
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from vvi_arp_sim import D70, SCENARIOS, AFConduction, Pacer, Plant, simulate

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (1, 2, 3, 4, 5, 6)
SKIP = 15.0                         # s of start-up discarded, as in scenario_summary.csv
X0 = np.array([120.0, 8.0, 80.0, 80.0, 0.0])
AV_BLOCK = AFConduction(conducts=False)


def co_stats(beats, skip=SKIP):
    """CO from the integral of aortic valve flow, after `skip` seconds."""
    b = [d for d in beats if d["t"] >= skip]
    dur = sum(d["RR"] for d in b)
    co_beat = np.array([d["SV_ej"] / d["RR"] * 0.06 for d in b])     # ml/s -> L/min
    di_pace = [d["DI"] for d in b if d["next"] == "paced"]           # valve closure -> pace
    return dict(HR=60 * len(b) / dur,
                CO_Lmin=sum(d["SV_ej"] for d in b) / dur * 0.06,
                CO_beat_CV_pct=100 * co_beat.std(ddof=1) / co_beat.mean() if len(b) > 1 else 0.0,
                SV=np.mean([d["SV_ej"] for d in b]),
                EF_pct=100 * np.mean([d["EF"] for d in b]),
                MAP=sum(d["MAP"] * d["RR"] for d in b) / dur,
                LAP=sum(d["LAP"] * d["RR"] for d in b) / dur,
                QT_ms=1000 * np.mean([d["QT"] for d in b]),
                DI_ms=1000 * np.mean([d["DI"] for d in b]),
                DI_pace_min_ms=1000 * min(di_pace) if di_pace else np.nan)


def co_trace(beats, n=10):
    """CO [L/min] over the last n beats: sum of ejected volumes / sum of their cycle
    lengths. Beat-aligned, so a beat never enters or leaves the window half-counted."""
    sv = np.array([d["SV_ej"] for d in beats])
    rr = np.array([d["RR"] for d in beats])
    t_end = np.array([d["t"] + d["RR"] for d in beats])
    csv_, crr = np.cumsum(sv), np.cumsum(rr)
    co = (csv_[n - 1:] - np.r_[0, csv_[:-n]]) / (crr[n - 1:] - np.r_[0, crr[:-n]]) * 0.06
    return t_end[n - 1:], co


# ------------------------------------------------------------------ jobs
def job_scenario(args):
    name, seed = args
    beats = simulate(T=180.0, seed=seed, **SCENARIOS[name])
    out = dict(analysis="scenario", case=name, seed=seed, **co_stats(beats))
    if seed == 1:
        out["trace"] = co_trace(beats)
    return out


def job_rate(lr):
    beats = simulate(T=60.0, pacer=Pacer(mode="fixed", LR=lr), af=AV_BLOCK)
    return dict(analysis="rate sweep, fixed-rate VVI, all paced", x=lr, **co_stats(beats, skip=30.0))


def job_delay(d0):
    pacer = Pacer(mode="arp", LR=30.0, URL=250.0, D0=d0)           # wide limits: no clipping
    beats = simulate(T=60.0, pacer=pacer, af=AV_BLOCK)
    return dict(analysis="delay sweep, ARP-V fixed delay, all paced", x=round(1000 * d0),
                **co_stats(beats, skip=30.0))


def job_var(amp):
    pacer = Pacer(mode="arp", LR=50, D0=D70, d_amp=amp, d_sd=0.015 if amp > 0 else 0.0)
    beats = simulate(T=180.0, seed=1, pacer=pacer, af=AV_BLOCK)
    return dict(analysis="delay variability, ARP-V D0=607 ms, all paced", x=1000 * amp,
                **co_stats(beats))


def job_sens(args):
    label, plant, scale = args
    x0 = X0.copy()
    x0[0] = plant.V0 + scale * (X0[0] - plant.V0)
    x0[1:4] *= scale
    beats = simulate(T=60.0, plant=plant, pacer=Pacer(mode="fixed", LR=70), af=AV_BLOCK, x0=x0)
    vol = x0[0] + plant.Cr * x0[1] + plant.Cs * x0[2] + plant.Ca * x0[3]
    return dict(analysis="sensitivity, VVI 70 all paced", case=label, volume_ml=vol,
                **co_stats(beats, skip=30.0))


# ------------------------------------------------------------------ output
def write_csv(path, rows, first):
    keys = first + [k for k in rows[0] if k not in first]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            w.writerow([f"{r[k]:.3f}" if isinstance(r[k], (float, np.floating)) else r[k] for k in keys])


def plot(scen_rows, rate, di, var, path):
    """di: the ARP-V delay sweep (fixed delay D0, all paced)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    c = ["#257de0", "#f47230", "#00b894", "#f2a600"]          # categorical slots 1-4
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink,
                         "xtick.color": ink2, "ytick.color": ink2, "text.color": ink})
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.2), dpi=200)
    for a in ax.flat:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(True, color=grid, lw=0.6)
        a.set_axisbelow(True)

    # a: CO vs rate
    a = ax[0, 0]
    a.axvspan(50, 120, color="#f4f4f4", zorder=0)
    a.text(85, 0.97, "ARP-V pacing range\n50-120 bpm", transform=a.get_xaxis_transform(),
           ha="center", va="top", color=ink2, fontsize=7.5)
    a.plot([r["HR"] for r in rate], [r["CO_Lmin"] for r in rate], "-o", color=c[0], lw=1.5, ms=4,
           label="fixed-rate VVI (rate set)")
    a.plot([r["HR"] for r in di], [r["CO_Lmin"] for r in di], "s", color=c[1], ms=5, mfc="white",
           mew=1.5, label="ARP-V, fixed delay (D0 set)")
    for r in di:
        if r["x"] in (150, 300, 607, 1000):
            a.annotate(f"D0 {r['x']:.0f} ms", (r["HR"], r["CO_Lmin"]), textcoords="offset points",
                       xytext=(4, -11), fontsize=7, color=ink2)
    a.set(xlabel="Heart rate, all beats paced (bpm)", ylabel="Cardiac output (L/min)")
    a.legend(frameon=False, loc="lower right")
    a.set_title("a  CO against paced rate", loc="left", fontweight="bold")

    # b: SV vs rate
    a = ax[0, 1]
    a.axvspan(50, 120, color="#f4f4f4", zorder=0)
    a.plot([r["HR"] for r in rate], [r["SV"] for r in rate], "-o", color=c[0], lw=1.5, ms=4,
           label="fixed-rate VVI")
    a.plot([r["HR"] for r in di], [r["SV"] for r in di], "s", color=c[1], ms=5, mfc="white",
           mew=1.5, label="ARP-V, fixed delay")
    a.set(xlabel="Heart rate, all beats paced (bpm)", ylabel="Stroke volume (ml)")
    a.legend(frameon=False, loc="upper right")
    a.set_title("b  Stroke volume falls as filling time shortens", loc="left", fontweight="bold")

    # c: CO(t) traces, AF scenarios, seed 1
    a = ax[1, 0]
    short = {"AF, backup VVI 40": "backup VVI 40",
             "AF + VVI 70 (fixed LRI)": "VVI 70 = ARP-V, fixed delay (identical)",
             "AF + VVI ARP-V, variable delay": "ARP-V, variable delay"}
    for i, (name, lab) in enumerate(short.items()):
        r = next(r for r in scen_rows if r["case"] == name and "trace" in r)
        tg, co = r["trace"]
        a.plot(tg, co, color=c[[0, 1, 3][i]], lw=1.5, label=lab)
    a.set(xlabel="Time (s)", ylabel="CO, 10-beat moving average (L/min)", xlim=(15, 180), ylim=(4.0, 5.75))
    a.legend(frameon=False, ncol=2, loc="upper left", fontsize=8)
    a.set_title("c  CO over time in AF (seed 1)", loc="left", fontweight="bold")

    # d: CO vs DI variability, as % change from fixed DI
    a = ax[1, 1]
    amp = [r["x"] for r in var]
    hr_di = np.array([r["HR"] for r in di]); co_di = np.array([r["CO_Lmin"] for r in di])
    o = np.argsort(hr_di)
    series = [("Heart rate", [r["HR"] for r in var]),
              ("Stroke volume", [r["SV"] for r in var]),
              ("Cardiac output", [r["CO_Lmin"] for r in var]),
              ("CO vs fixed delay\nat the same mean rate",
               [r["CO_Lmin"] / np.interp(r["HR"], hr_di[o], co_di[o]) for r in var])]
    a.axhline(0, color=ink2, lw=0.8)
    for i, (lab, v) in enumerate(series):
        v = np.asarray(v)
        y = 100 * (v / v[0] - 1)
        a.plot(amp, y, "-o", color=c[i], lw=1.5, ms=4)
        a.annotate(lab, (amp[-1], y[-1]), textcoords="offset points", xytext=(6, (0, 0, 8, -12)[i]),
                   va="center", fontsize=7.5, color=ink)              # offsets keep the two CO labels apart
    a.set(xlabel="Amplitude of the delay oscillation (ms), all beats paced",
          ylabel="Change vs fixed delay (%)", xlim=(-5, 230), ylim=(-3, 3), xticks=amp)
    a.set_title("d  CO cost of the imposed delay variability", loc="left", fontweight="bold")

    fig.text(0.01, 0.005, "Simulated with the Simaan plant (vvi_arp_sim.py). CO = time average of "
             "aortic valve flow. Circulating volume set by the initial state (V_LV + sum C*P = 268 ml).",
             fontsize=7, color=ink2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path)


def run_all():
    scen_jobs = [(n, s) for n in SCENARIOS for s in SEEDS]
    sens_jobs = [("baseline (Emax 2.5, Emin 0.06, 268 ml)", Plant(), 1.0),
                 ("Emax 2.0 (Simaan healthy)", Plant(Emax=2.0), 1.0),
                 ("Emax 3.0", Plant(Emax=3.0), 1.0),
                 ("Emin 0.12 (stiffer, HFpEF-like)", Plant(Emin=0.12), 1.0),
                 ("volume -10% (stressed)", Plant(), 0.9),
                 ("volume +10% (stressed)", Plant(), 1.1)]
    with ProcessPoolExecutor() as ex:
        f_scen = ex.map(job_scenario, scen_jobs)
        f_rate = ex.map(job_rate, [40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160])
        f_di = ex.map(job_delay, [0.125, 0.15, 0.20, 0.30, 0.40, 0.50, D70, 0.80, 1.00, 1.25])
        f_var = ex.map(job_var, [0.0, 0.03, 0.06, 0.09, 0.12, 0.15])
        f_sens = ex.map(job_sens, sens_jobs)
        return tuple(list(f) for f in (f_scen, f_rate, f_di, f_var, f_sens))


def report(scen, rate, di, var, sens):
    # scenario table: mean and SD over seeds
    agg = []
    for name in SCENARIOS:
        rs = [r for r in scen if r["case"] == name]
        row = dict(case=name, n_seeds=len(rs))
        for k in ("HR", "CO_Lmin", "CO_beat_CV_pct", "SV", "EF_pct", "MAP"):
            v = np.array([r[k] for r in rs])
            row[k] = v.mean()
            row[k + "_SD"] = v.std(ddof=1)
        row["DI_pace_min_ms"] = min(r["DI_pace_min_ms"] for r in rs)     # over all seeds
        agg.append(row)
    write_csv(os.path.join(HERE, "co_scenarios.csv"), agg, ["case", "n_seeds"])
    write_csv(os.path.join(HERE, "co_sweeps.csv"), rate + di + var, ["analysis", "x"])
    write_csv(os.path.join(HERE, "co_sensitivity.csv"), sens, ["case", "volume_ml"])
    plot(scen, rate, di, var, os.path.join(HERE, "co_results.png"))

    print("CO by scenario (mean +- SD over seeds %s):" % (SEEDS,))  # beat CV: per-beat SV/RR
    for r in agg:
        print(f"  {r['case']:38s} HR {r['HR']:5.1f}  CO {r['CO_Lmin']:.2f} +- {r['CO_Lmin_SD']:.2f} L/min"
              f"  beat-to-beat CO CV {r['CO_beat_CV_pct']:4.1f}%  min DI before a pace {r['DI_pace_min_ms']:.0f} ms")
    for title, rows in (("Rate sweep", rate), ("Delay sweep", di), ("Variability", var)):
        print(title + ":")
        for r in rows:
            print(f"  x={r['x']:6.0f}  HR {r['HR']:5.1f}  SV {r['SV']:5.1f}  CO {r['CO_Lmin']:.3f}"
                  f"  MAP {r['MAP']:5.1f}  LAP {r['LAP']:4.1f}  QT {r['QT_ms']:5.1f}  DI {r['DI_ms']:6.1f}")
    print("Sensitivity at 70 bpm:")
    for r in sens:
        print(f"  {r['case']:40s} vol {r['volume_ml']:5.0f} ml  CO {r['CO_Lmin']:.2f}  EF {r['EF_pct']:.1f}%"
              f"  MAP {r['MAP']:.1f}  LAP {r['LAP']:.1f}")


if __name__ == "__main__":
    report(*run_all())
