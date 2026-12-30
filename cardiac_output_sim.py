"""cardiac_output_sim.py
Cardiac output (CO) of the plant under VVI and ARP-V pacing (pace timed from the end
of the absolute refractory period; T_end is not measured), with breathing and HRV.

Uses the plant, breathing, rhythm model and pacemaker of vvi_arp_sim.py unchanged.
CO is computed from the model's own aortic valve flow,
    Q_A(t) = max(P_LV - P_Ao, 0) / R_A,      CO = (1/T) * integral of Q_A dt,
reported in L/min. Every run breathes (Breathing() defaults) unless stated. Analyses:

  1. CO of the eight scenarios, mean and SD over six seeds (AF beats and breaths),
     plus the CO trace (10-beat moving average) of the AF scenarios.
  2. CO against paced rate (all beats paced, fixed-rate VVI 40-160 bpm)
     and against the ARP-V delay D0 (all paced, D0 0.125-1.25 s, i.e. 160-40 bpm),
     with the observed QT and diastolic interval (stimulus after valve closure?).
  3. HRV: CO change against the SD of the delay for four laws with the same SD
     (all paced, D0 = 607 ms, 70 bpm): RSA locked to breathing (natural phase),
     RSA in anti-phase, a free-running 0.25 Hz sinusoid (the version-1 law), and pink
     noise alone, without and with the white floor above 0.15 Hz; plus the two HRV
     versions (A: RSA 40 ms + pink 30 ms; B: the same plus the white floor) and the
     version-1 law (sinusoid 60 ms + white 15 ms). Paired by seed against the fixed delay.
  4. Breathing: the same comparison (fixed delay, RSA in phase, RSA anti-phase) with
     the pleural swing scaled x0 to x2, to show where the phase effect comes from.
  5. Sensitivity of CO at 70 bpm to E_max, E_min, circulating volume and the right
     heart (RV E_es, pulmonary resistance) and the LA + pulmonary-vein compliance.

Run:  python3 cardiac_output_sim.py     (numpy, scipy, matplotlib; about 30 min on 8 cores)
Writes co_scenarios.csv, co_sweeps.csv, co_hrv.csv, co_breathing.csv,
co_sensitivity.csv, co_results.png, and co_seeds.csv (per-seed HRV and breathing runs)
"""
import csv
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.interpolate import CubicSpline

from vvi_arp_sim import (D70, HRV, HRV_B, SCENARIOS, X0, AFConduction, Breathing, Pacer, Plant,
                         floor_sd, simulate, stressed_volume, resp_stats)

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (1, 2, 3, 4, 5, 6)
SKIP = 15.0                         # s of start-up discarded
AV_BLOCK = AFConduction(conducts=False)
SD_PER_A = 2 * np.sqrt((1 + Breathing().depth_cv ** 2) * 3 / 8 - 1 / 4)   # SD of the RSA term / A_RSA
FC = HRV_B["floor_fc"]              # corner of the white floor [Hz]
FLOOR_GAIN = floor_sd(1.0, FC, 60 / 70)     # SD with the floor / SD of the 1/f noise alone
LAWS = ("rsa_in", "rsa_anti", "free_sin", "pink", "pink_floor")
LEVELS_MS = (0, 15, 30, 45, 60, 75)  # SD of the delay [ms] in the HRV comparison


def co_stats(beats, skip=SKIP):
    """CO from the integral of aortic valve flow, after `skip` seconds."""
    b = [d for d in beats if d["t"] >= skip]
    dur = sum(d["RR"] for d in b)
    co_beat = np.array([d["SV_ej"] / d["RR"] * 0.06 for d in b])     # ml/s -> L/min
    di_pace = [d["DI"] for d in b if d["next"] == "paced"]           # valve closure -> pace
    rr_ms = 1000 * np.array([d["RR"] for d in b])
    tw = lambda k: sum(d[k] * d["RR"] for d in b) / dur
    return dict(HR=60 * len(b) / dur,
                CO_Lmin=sum(d["SV_ej"] for d in b) / dur * 0.06,
                CO_beat_CV_pct=100 * co_beat.std(ddof=1) / co_beat.mean() if len(b) > 1 else 0.0,
                SV=np.mean([d["SV_ej"] for d in b]),
                EF_pct=100 * np.mean([d["EF"] for d in b]),
                RR_SD_ms=rr_ms.std(ddof=1),
                MAP=tw("MAP"), LAP=tw("LAP"), CVP=tw("CVP"), PAP=tw("PAP"),
                QT_ms=1000 * np.mean([d["QT"] for d in b]),
                DI_ms=1000 * np.mean([d["DI"] for d in b]),
                DI_pace_min_ms=1000 * min(di_pace) if di_pace else np.nan,
                **resp_stats(b))


def co_trace(beats, n=10):
    """CO [L/min] over the last n beats: sum of ejected volumes / sum of their cycle
    lengths. Beat-aligned, so a beat never enters or leaves the window half-counted."""
    sv = np.array([d["SV_ej"] for d in beats])
    rr = np.array([d["RR"] for d in beats])
    t_end = np.array([d["t"] + d["RR"] for d in beats])
    csv_, crr = np.cumsum(sv), np.cumsum(rr)
    co = (csv_[n - 1:] - np.r_[0, csv_[:-n]]) / (crr[n - 1:] - np.r_[0, crr[:-n]]) * 0.06
    return t_end[n - 1:], co


def law_pacer(law, sd_ms):
    """ARP-V pacer at D0 = 607 ms whose delay has SD `sd_ms` with the given structure."""
    s = sd_ms / 1000.0
    kw = {"rsa_in": dict(rsa_amp=s / SD_PER_A),
          "rsa_anti": dict(rsa_amp=s / SD_PER_A, rsa_sign=-1.0),
          "free_sin": dict(d_amp=s * np.sqrt(2)),
          "pink": dict(pink_sd=s),
          "pink_floor": dict(pink_sd=s / FLOOR_GAIN, floor_fc=FC),
          "hrv": HRV,
          "hrv_b": HRV_B,
          "v1": dict(d_amp=0.06, d_sd=0.015)}[law]
    return Pacer(mode="arp", LR=50, D0=D70, **({} if sd_ms == 0 and law not in ("hrv", "hrv_b", "v1") else kw))

# ------------------------------------------------------------------ jobs
def job_scenario(args):
    name, seed = args
    beats = simulate(T=180.0, seed=seed, **SCENARIOS[name])
    out = dict(analysis="scenario", case=name, seed=seed, **co_stats(beats))
    if seed == 1:
        out["trace"] = co_trace(beats)
    return out


def job_rate(lr):
    beats = simulate(T=90.0, seed=1, pacer=Pacer(mode="fixed", LR=lr), af=AV_BLOCK)
    return dict(analysis="rate sweep, fixed-rate VVI, all paced", x=lr, **co_stats(beats))


def job_delay(d0):
    pacer = Pacer(mode="arp", LR=30.0, URL=250.0, D0=d0)           # wide limits: no clipping
    beats = simulate(T=90.0, seed=1, pacer=pacer, af=AV_BLOCK)
    return dict(analysis="delay sweep, ARP-V fixed delay, all paced", x=round(1000 * d0),
                **co_stats(beats))


def job_hrv(args):
    law, sd_ms, seed = args
    beats = simulate(T=180.0, seed=seed, pacer=law_pacer(law, sd_ms), af=AV_BLOCK)
    return dict(law=law, x=sd_ms, seed=seed, **co_stats(beats))


def job_breath(args):
    gain, law, seed = args
    br = Breathing(dP=Breathing().dP * gain)
    pacer = law_pacer(law, 30.0) if law != "fixed" else law_pacer("rsa_in", 0)
    beats = simulate(T=180.0, seed=seed, pacer=pacer, af=AV_BLOCK, breathing=br)
    return dict(gain=gain, law=law, seed=seed, **co_stats(beats))


def job_sens(args):
    label, plant, scale = args
    x0 = X0.copy()
    x0[0] = plant.V0 + scale * (X0[0] - plant.V0)
    x0[[1, 2, 3, 5, 6, 7]] *= scale
    beats = simulate(T=90.0, seed=1, plant=plant, pacer=Pacer(mode="fixed", LR=70), af=AV_BLOCK, x0=x0)
    return dict(analysis="sensitivity, VVI 70 all paced", case=label,
                volume_ml=stressed_volume(x0, plant), **co_stats(beats))

# ------------------------------------------------------------------ output
def write_csv(path, rows, first):
    keys = first + [k for k in rows[0] if k not in first]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            w.writerow([f"{r[k]:.4f}" if isinstance(r[k], (float, np.floating)) else r[k] for k in keys])


def co_at(sweeps):
    """CO(HR) of the fixed-interval sweeps, to compare laws at equal mean rate. A smooth
    curve through all points: straight lines between them would put a kink at 70 bpm,
    a sweep point, and give 0.21 % per bpm there instead of about 0.33 %."""
    h = np.round([r["HR"] for r in sweeps], 3)
    c = np.array([r["CO_Lmin"] for r in sweeps])
    u = np.unique(h)
    return CubicSpline(u, [c[h == v].mean() for v in u])


def paired(rows, base, keyf, names, coat):
    """Mean and SD over seeds of the change vs the paired fixed-delay run."""
    out = []
    for key in sorted({keyf(r) for r in rows}, key=lambda k: tuple(str(v) for v in k)):
        rs = [r for r in rows if keyf(r) == key]
        b = {r["seed"]: base(r) for r in rs}
        d_co = np.array([100 * (r["CO_Lmin"] / b[r["seed"]]["CO_Lmin"] - 1) for r in rs])
        d_adj = np.array([100 * ((r["CO_Lmin"] / coat(r["HR"])) /
                                 (b[r["seed"]]["CO_Lmin"] / coat(b[r["seed"]]["HR"])) - 1) for r in rs])
        row = dict(zip(names, key), n_seeds=len(rs))
        for k in ("HR", "CO_Lmin", "SV", "RR_SD_ms", "SPV_mmHg", "SVV_pct", "SVV_RV_pct", "DI_pace_min_ms"):
            row[k] = float(np.mean([r[k] for r in rs]))
        row.update(dCO_pct=d_co.mean(), dCO_pct_SD=d_co.std(ddof=1),
                   dCO_adj_pct=d_adj.mean(), dCO_adj_pct_SD=d_adj.std(ddof=1))
        out.append(row)
    return out


def compare(sweeps, hrv_raw, br_raw):
    """Change of CO against the fixed delay, paired by seed: HRV laws and breathing depth."""
    coat = co_at(sweeps)
    fixed = {r["seed"]: r for r in hrv_raw if r["law"] == "rsa_in" and r["x"] == 0}
    hrv = paired([r for r in hrv_raw if not (r["law"] == "rsa_in" and r["x"] == 0)] +
                 [dict(r, law=law) for law in LAWS for r in fixed.values()],
                 lambda r: fixed[r["seed"]], lambda r: (r["law"], r["x"]), ("law", "x"), coat)
    hrv.sort(key=lambda r: ((*LAWS, "hrv", "hrv_b", "v1").index(r["law"]), r["x"]))
    bfix = {(r["gain"], r["seed"]): r for r in br_raw if r["law"] == "fixed"}
    breath = paired(br_raw, lambda r: bfix[(r["gain"], r["seed"])], lambda r: (r["gain"], r["law"]),
                    ("gain", "law"), coat)
    return hrv, breath


def seed_rows(hrv_raw, br_raw):
    """Per-seed results behind co_hrv.csv and co_breathing.csv."""
    return ([dict(r, analysis="hrv", gain=1.0) for r in hrv_raw] +
            [dict(r, analysis="breathing", x=0 if r["law"] == "fixed" else 30) for r in br_raw])


def plot(scen_rows, rate, di, hrv, breath, trace, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    c = ["#257de0", "#f47230", "#00b894", "#f2a600"]          # categorical slots 1-4
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink,
                         "xtick.color": ink2, "ytick.color": ink2, "text.color": ink})
    fig, ax = plt.subplots(3, 2, figsize=(10, 10.6), dpi=200)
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
    co_all = [r["CO_Lmin"] for r in rate] + [r["CO_Lmin"] for r in di]
    a.set(xlabel="Heart rate, all beats paced (bpm)", ylabel="Cardiac output (L/min)",
          ylim=(min(co_all) - 0.75, max(co_all) + 0.35))      # room for the legend and the range label
    a.legend(frameon=False, loc="lower left", fontsize=8)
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
             "AF + VVI ARP-V, HRV delay": "ARP-V, HRV version A (pink noise)",
             "AF + VVI ARP-V, HRV delay + white floor": "ARP-V, HRV version B (white floor)"}
    for i, (name, lab) in enumerate(short.items()):
        r = next(r for r in scen_rows if r["case"] == name and "trace" in r)
        tg, co = r["trace"]
        a.plot(tg, co, color=c[i], lw=1.5, label=lab)
    a.set(xlabel="Time (s)", ylabel="CO, 10-beat moving average (L/min)", xlim=(15, 180), ylim=(3.6, 6.4))
    a.legend(frameon=False, loc="upper left", fontsize=7.5, labelspacing=0.3)
    a.set_title("c  CO over time in AF (seed 1)", loc="left", fontweight="bold")

    # d: CO change vs delay SD, five laws, at equal mean rate; the two noises share a colour
    a = ax[1, 1]
    labs = {"rsa_in": "RSA locked to breathing", "rsa_anti": "RSA in anti-phase",
            "free_sin": "free 0.25 Hz sinusoid (v1)", "pink": "pink noise",
            "pink_floor": "pink noise with a white floor"}
    a.axhline(0, color=ink2, lw=0.8)
    for i, (law, lab) in enumerate(labs.items()):
        rs = [r for r in hrv if r["law"] == law]
        a.errorbar([r["x"] for r in rs], [r["dCO_adj_pct"] for r in rs], yerr=[r["dCO_adj_pct_SD"] for r in rs],
                   fmt="--o" if law == "pink_floor" else "-o", mfc="white" if law == "pink_floor" else None,
                   color=c[min(i, 3)], lw=1.5, ms=4, capsize=2, label=lab)
    a.set(xlabel="SD of the imposed delay (ms), all beats paced", ylabel="CO change at equal mean rate (%)",
          xticks=LEVELS_MS)
    a.legend(frameon=False, fontsize=7.5, loc="lower left")
    a.set_title("d  Same variability, different structure", loc="left", fontweight="bold")

    # e: phase effect vs pleural swing
    a = ax[2, 0]
    a.axhline(0, color=ink2, lw=0.8)
    for i, (law, lab) in enumerate((("rsa_in", "RSA locked to breathing"), ("rsa_anti", "RSA in anti-phase"))):
        rs = sorted([r for r in breath if r["law"] == law], key=lambda r: r["gain"])
        a.errorbar([r["gain"] for r in rs], [r["dCO_adj_pct"] for r in rs], yerr=[r["dCO_adj_pct_SD"] for r in rs],
                   fmt="-o", color=c[i], lw=1.5, ms=4, capsize=2, label=lab)
    a.set(xlabel="Pleural pressure swing (x nominal 2.2 mmHg)", ylabel="CO change vs fixed delay, equal rate (%)",
          xticks=[0, 0.5, 1, 1.5, 2])
    a.legend(frameon=False, fontsize=8, loc="upper left")
    a.set_title("e  The phase effect needs breathing in the plant", loc="left", fontweight="bold")

    # f: breathing trace
    a = ax[2, 1]
    t, pth, bt, svl, svr = trace
    a.plot(bt, svl, "-o", color=c[0], lw=1.2, ms=3, label="LV stroke volume")
    a.plot(bt, svr, "-s", color=c[1], lw=1.2, ms=3, label="RV stroke volume")
    # shade inspiration (pleural pressure falling) instead of a second y axis
    fall = np.diff(pth) < -1e-4
    edges = np.flatnonzero(np.diff(np.r_[0, fall.astype(int), 0]))
    for k, (i0, i1) in enumerate(zip(edges[::2], edges[1::2])):
        a.axvspan(t[i0], t[min(i1, len(t) - 1)], color="#ececec", lw=0, zorder=0,
                  label="inspiration" if k == 0 else None)
    a.set(xlabel="Time (s)", ylabel="Stroke volume (ml)", xlim=(t[0], t[-1]),
          ylim=(min(svl + svr) - 3, max(svl + svr) + 8))      # headroom for the legend
    a.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=3, columnspacing=1.0, handlelength=1.5)
    a.set_title("f  Breathing at VVI 70, all paced (seed 1)", loc="left", fontweight="bold")

    fig.text(0.01, 0.004, "Simulated with vvi_arp_sim.py: Simaan left heart + Smith right heart and lungs, "
             "breathing on. CO = time average of aortic valve flow. Circulating volume 1214 ml. "
             "Error bars: SD over 6 seeds (4 in e).", fontsize=7, color=ink2)
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    fig.savefig(path)


def breathing_trace(t0=30.0, t1=50.0):
    beats = simulate(T=t1 + 2, seed=1, pacer=Pacer(mode="fixed", LR=70), af=AV_BLOCK, record=True)
    b = [d for d in beats if t0 <= d["t"] <= t1]
    t = np.concatenate([d["wave"]["t"][::10] for d in b])
    pth = np.concatenate([d["wave"]["Pth"][::10] for d in b])
    return t, pth, [d["t"] for d in b], [d["SV_ej"] for d in b], [d["SV_RV"] for d in b]


def run_all():
    scen_jobs = [(n, s) for n in SCENARIOS for s in SEEDS]
    hrv_jobs = [("rsa_in", 0, s) for s in SEEDS] + [
        (law, x, s) for law in LAWS for x in LEVELS_MS[1:] for s in SEEDS] + [
        (law, 0, s) for law in ("hrv", "hrv_b", "v1") for s in SEEDS]
    br_jobs = [(g, law, s) for g in (0.0, 0.5, 1.0, 1.5, 2.0) for law in ("fixed", "rsa_in", "rsa_anti")
               for s in SEEDS[:4]]
    sens_jobs = [("baseline (Emax 2.5, Emin 0.06, 1214 ml)", Plant(), 1.0),
                 ("Emax 2.0 (Simaan healthy)", Plant(Emax=2.0), 1.0),
                 ("Emax 3.0", Plant(Emax=3.0), 1.0),
                 ("Emin 0.12 (stiffer, HFpEF-like)", Plant(Emin=0.12), 1.0),
                 ("volume -10% (stressed)", Plant(), 0.9),
                 ("volume +10% (stressed)", Plant(), 1.1),
                 ("LA + pulmonary-vein compliance 30 ml/mmHg", Plant(Cr=30.0), 1.0),
                 ("RV Ees 0.29 (half: RV dysfunction)", Plant(EesR=0.2925), 1.0),
                 ("pulmonary resistance x3 (3 WU: pulmonary hypertension)", Plant(Rp=3 * Plant().Rp), 1.0)]
    with ProcessPoolExecutor() as ex:
        f_hrv = ex.map(job_hrv, hrv_jobs)
        f_br = ex.map(job_breath, br_jobs)
        f_scen = ex.map(job_scenario, scen_jobs)
        f_rate = ex.map(job_rate, [40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160])
        f_di = ex.map(job_delay, [0.125, 0.15, 0.20, 0.30, 0.40, 0.50, D70, 0.80, 1.00, 1.25])
        f_sens = ex.map(job_sens, sens_jobs)
        f_tr = ex.submit(breathing_trace)
        return tuple(list(f) for f in (f_scen, f_rate, f_di, f_hrv, f_br, f_sens)) + (f_tr.result(),)


def report(scen, rate, di, hrv_raw, br_raw, sens, trace):
    # scenario table: mean and SD over seeds
    agg = []
    for name in SCENARIOS:
        rs = [r for r in scen if r["case"] == name]
        row = dict(case=name, n_seeds=len(rs))
        for k in ("HR", "CO_Lmin", "CO_beat_CV_pct", "SV", "EF_pct", "MAP", "SPV_mmHg"):
            v = np.array([r[k] for r in rs])
            row[k] = v.mean()
            row[k + "_SD"] = v.std(ddof=1)
        row["DI_pace_min_ms"] = min(r["DI_pace_min_ms"] for r in rs)     # over all seeds
        agg.append(row)
    hrv, breath = compare(rate + di, hrv_raw, br_raw)
    write_csv(os.path.join(HERE, "co_seeds.csv"), seed_rows(hrv_raw, br_raw), ["analysis", "law", "x", "gain", "seed"])
    write_csv(os.path.join(HERE, "co_scenarios.csv"), agg, ["case", "n_seeds"])
    write_csv(os.path.join(HERE, "co_sweeps.csv"), rate + di, ["analysis", "x"])
    write_csv(os.path.join(HERE, "co_hrv.csv"), hrv, ["law", "x", "n_seeds"])
    write_csv(os.path.join(HERE, "co_breathing.csv"), breath, ["gain", "law", "n_seeds"])
    write_csv(os.path.join(HERE, "co_sensitivity.csv"), sens, ["case", "volume_ml"])
    plot(scen, rate, di, hrv, breath, trace, os.path.join(HERE, "co_results.png"))

    print("CO by scenario (mean +- SD over seeds %s):" % (SEEDS,))
    for r in agg:
        print(f"  {r['case']:38s} HR {r['HR']:5.1f}  CO {r['CO_Lmin']:.3f} +- {r['CO_Lmin_SD']:.3f} L/min"
              f"  beat CV {r['CO_beat_CV_pct']:4.1f}%  SPV {r['SPV_mmHg']:.1f}  min DI before a pace {r['DI_pace_min_ms']:.0f} ms")
    for title, rows in (("Rate sweep", rate), ("Delay sweep", di)):
        print(title + ":")
        for r in rows:
            print(f"  x={r['x']:6.0f}  HR {r['HR']:5.1f}  SV {r['SV']:5.1f}  CO {r['CO_Lmin']:.3f}"
                  f"  MAP {r['MAP']:5.1f}  LAP {r['LAP']:4.1f}  CVP {r['CVP']:4.1f}  PAP {r['PAP']:4.1f}"
                  f"  QT {r['QT_ms']:5.1f}  DI {r['DI_ms']:6.1f}  SPV {r['SPV_mmHg']:.1f}")
    print("HRV laws (change vs fixed delay, paired by seed):")
    for r in hrv:
        print(f"  {r['law']:9s} SD {r['x']:3.0f}  HR {r['HR']:5.2f}  RR SD {r['RR_SD_ms']:5.1f}  CO {r['CO_Lmin']:.3f}"
              f"  dCO {r['dCO_pct']:+.2f} +- {r['dCO_pct_SD']:.2f}%  at equal rate {r['dCO_adj_pct']:+.2f} +- {r['dCO_adj_pct_SD']:.2f}%"
              f"  SVV {r['SVV_pct']:.1f}  min DI {r['DI_pace_min_ms']:.0f}")
    print("Breathing depth:")
    for r in breath:
        print(f"  gain {r['gain']:.1f} {r['law']:9s} CO {r['CO_Lmin']:.3f}  dCO {r['dCO_pct']:+.2f} +- {r['dCO_pct_SD']:.2f}%"
              f"  at equal rate {r['dCO_adj_pct']:+.2f} +- {r['dCO_adj_pct_SD']:.2f}%  SPV {r['SPV_mmHg']:.1f}")
    print("Sensitivity at 70 bpm:")
    for r in sens:
        print(f"  {r['case']:40s} vol {r['volume_ml']:5.0f} ml  CO {r['CO_Lmin']:.2f}  EF {r['EF_pct']:.1f}%"
              f"  MAP {r['MAP']:.1f}  LAP {r['LAP']:.1f}  CVP {r['CVP']:.1f}  PAP {r['PAP']:.1f}  SPV {r['SPV_mmHg']:.1f}")


if __name__ == "__main__":
    report(*run_all())
