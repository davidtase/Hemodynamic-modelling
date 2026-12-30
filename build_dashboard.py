"""build_dashboard.py
Refresh the data embedded in dashboard.html (English) and dashboard_es.html (Spanish).

Each page is self-contained: all numbers sit in one JSON block,
<script id="data" type="application/json"> ... </script>, which this script rewrites.
It reads the CSV files written by vvi_arp_sim.py / cardiac_output_sim.py and runs
the few seed-1 simulations whose beat-by-beat data and waveforms the charts need,
plus the pacing law alone (no heart) for the spectra of the two HRV versions.

Run:  python3 build_dashboard.py      (numpy, scipy; about 1-2 min)
Run vvi_arp_sim.py and cardiac_output_sim.py first if you changed the model.
"""
import csv
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.signal import welch

from cardiac_output_sim import co_trace
from vvi_arp_sim import D70, HRV, HRV_B, SCENARIOS, AFConduction, Breathing, Pacer, rr_intervals, simulate

HERE = os.path.dirname(os.path.abspath(__file__))
HTML = [os.path.join(HERE, n) for n in ("dashboard.html", "dashboard_es.html")]
HERO = "AF + VVI ARP-V, HRV delay"
AV_BLOCK = AFConduction(conducts=False)


def r(x, n=2):
    """Round floats (also inside lists) to keep the JSON small."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r(v, n) for v in x]
    return round(float(x), n)


def read_csv(name):
    with open(os.path.join(HERE, name)) as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k, v in row.items():
            try:
                row[k] = float(v)
            except ValueError:
                pass
    return rows


def run_scenario(name):
    beats = simulate(T=180.0, seed=1, record=(name == HERO), **SCENARIOS[name])
    b = [d for d in beats if d["t"] >= 15.0]
    sv = np.array([d["SV"] for d in b])
    rrp = np.array([d["RR_prev"] for d in b])
    corr = float(np.corrcoef(sv, rrp)[0, 1]) if rrp.std() > 1e-6 and sv.std() > 1e-6 else None
    tc, co = co_trace(b)
    out = dict(t=r([d["t"] for d in b]), rrp=r(1000 * rrp, 0), sv=r(sv, 1),
               kind="".join("P" if d["kind"] == "paced" else "S" for d in b),
               cot=r(tc), co=r(co, 3), corr=None if corr is None else r(corr, 3))
    if name == HERO:                                   # 4-5 beats around the first sensed beat after 60 s
        i = next(j for j, d in enumerate(beats) if d["t"] > 60 and d["kind"] == "sensed")
        seg = beats[i - 2:i + 3]
        t0, arp = seg[0]["t"], SCENARIOS[HERO]["pacer"].ARP
        w = {k: np.concatenate([d["wave"][k][:-1:3] for d in seg]) for k in ("t", "Plv", "Pao", "Pla")}
        out["hero"] = dict(t=r(w["t"] - t0, 4), plv=r(w["Plv"], 1), pao=r(w["Pao"], 1), pla=r(w["Pla"], 1),
                           beats=[dict(tk=r(d["t"] - t0, 4), tarp=r(d["t"] + arp - t0, 4),
                                       tavc=r(d["t"] + d["QT"] - t0, 4),
                                       tn=r(d["t"] + d["RR"] - t0, 4), kind=d["kind"],
                                       sv=r(d["SV"], 1)) for d in seg])
    return name, out


def steady_beat():
    """One steady-state beat at 70 bpm, all paced, without breathing: waveforms and PV loop."""
    beats = simulate(T=20.0, pacer=Pacer(mode="fixed", LR=70), af=AV_BLOCK,
                     breathing=Breathing(on=False), record=True)
    d = beats[-2]
    w = d["wave"]
    k = slice(None, None, 2)
    return dict(t=r(w["t"][k] - d["t"], 4), plv=r(w["Plv"][k], 1), pao=r(w["Pao"][k], 1),
                pla=r(w["Pla"][k], 2), v=r(w["V"][k], 1), qa=r(w["Qa"][k], 0),
                prv=r(w["Prv"][k], 1), ppa=r(w["Ppa"][k], 1), psv=r(w["Psv"][k], 2), vrv=r(w["Vrv"][k], 1),
                edv=r(d["EDV"], 1), esv=r(d["ESV"], 1), sv=r(d["SV_ej"], 1), qt=r(1000 * d["QT"], 0),
                rr=r(1000 * d["RR"], 0), svrv=r(d["SV_RV"], 1), edvrv=r(d["EDV_RV"], 1))


def breathing_trace(t0=30.0, t1=60.0):
    """VVI 70, all paced, breathing (seed 1): pleural pressure and beat-by-beat LV/RV output."""
    beats = simulate(T=t1 + 2, seed=1, pacer=Pacer(mode="fixed", LR=70), af=AV_BLOCK, record=True)
    b = [d for d in beats if t0 <= d["t"] <= t1]
    t = np.concatenate([d["wave"]["t"][::20] for d in b])
    pth = np.concatenate([d["wave"]["Pth"][::20] for d in b])
    return dict(t=r(t - t0, 2), pth=r(pth, 2), bt=r([d["t"] - t0 for d in b], 3),
                svl=r([d["SV_ej"] for d in b], 1), svr=r([d["SV_RV"] for d in b], 1),
                sbp=r([d["SBP"] for d in b], 1), insp=[int(d["insp"]) for d in b])


# the two versions of the HRV delay, and the fixed delay (= VVI 70)
LAW = {k: Pacer(mode="arp", LR=50, D0=D70, **kw) for k, kw in (("A", HRV), ("B", HRV_B), ("fix", {}))}
F_PSD = np.geomspace(0.006, 0.58, 110)           # up to half the heart rate at 70 bpm (0.583 Hz)
PSD_SEEDS = range(1, 13)


def rr_spectrum(args):
    """One 1-h record of RR intervals: Welch spectrum of the beat series [ms^2/Hz], with
    f = (cycles per beat) / mean RR. No resampling to a fixed time grid, which would act
    as a low-pass filter. Also HR, RR SD, RMSSD [ms] and the share of paced beats."""
    law, conducts, seed = args
    _, rr, _, _, paced = rr_intervals(LAW[law], 3600.0, seed, af=AFConduction(conducts=conducts))
    f, p = welch(1000 * rr, fs=1 / rr.mean(), nperseg=512)
    return np.interp(F_PSD, f, p), (60 / rr.mean(), 1000 * rr.std(),
                                    1000 * np.sqrt(np.mean(np.diff(rr) ** 2)), 100 * paced.mean())


def hrv_versions(ex):
    """RR spectra of versions A and B with every beat paced, and of A, B and the fixed
    delay in AF (mean of 12 records of 1 h); plus the delay terms over 120 s (seed 1)."""
    cases = [("A", False), ("B", False), ("A", True), ("B", True), ("fix", True)]
    res = list(ex.map(rr_spectrum, [(k, c, s) for k, c in cases for s in PSD_SEEDS], chunksize=4))
    out, n = dict(f=r(F_PSD, 5)), len(PSD_SEEDS)
    for i, (k, c) in enumerate(cases):
        rs = res[i * n:(i + 1) * n]
        key = ("af" if c else "av") + k
        out[key] = r(np.mean([x[0] for x in rs], 0), 1)
        out[key + "_stats"] = dict(zip(("HR", "SD", "RMSSD", "paced"), r(np.mean([x[1] for x in rs], 0), 2)))
    for k in ("A", "B"):
        t, _, rsa, x, _ = rr_intervals(LAW[k], 120.0, 1, af=AV_BLOCK)
        out["tr" + k] = dict(t=r(t, 2), rsa=r(1000 * rsa, 1), x=r(1000 * x, 1))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor() as ex:
        f_beat = ex.submit(steady_beat)
        f_resp = ex.submit(breathing_trace)
        runs = dict(ex.map(run_scenario, SCENARIOS))
        psd = hrv_versions(ex)
        beat70, resp = f_beat.result(), f_resp.result()
    sweeps = read_csv("co_sweeps.csv")
    data = dict(
        scen=read_csv("scenario_summary_arp.csv"),
        coScen=read_csv("co_scenarios.csv"),
        rate=[x for x in sweeps if x["analysis"].startswith("rate")],
        delay=[x for x in sweeps if x["analysis"].startswith("delay sweep")],
        hrv=read_csv("co_hrv.csv"),
        breath=read_csv("co_breathing.csv"),
        sens=read_csv("co_sensitivity.csv"),
        beats={k: {kk: vv for kk, vv in v.items() if kk != "hero"} for k, v in runs.items()},
        hero=runs[HERO]["hero"],
        beat70=beat70,
        resp=resp,
        psd=psd,
    )
    blob = json.dumps(data, separators=(",", ":"))
    pat = re.compile(r'(<script id="data" type="application/json">)(.*?)(</script>)', re.S)
    for path in HTML:
        if not os.path.exists(path):
            continue
        name = os.path.basename(path)
        html = open(path, encoding="utf-8").read()
        assert pat.search(html), f"data block not found in {name}"
        html = pat.sub(lambda m: m.group(1) + blob + m.group(3), html, count=1)
        open(path, "w", encoding="utf-8").write(html)
        print(f"{name} updated: {len(blob) / 1024:.0f} KB of data")
