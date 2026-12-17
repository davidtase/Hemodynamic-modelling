"""build_dashboard.py
Refresh the data embedded in dashboard.html (English) and dashboard_es.html (Spanish).

Each page is self-contained: all numbers sit in one JSON block,
<script id="data" type="application/json"> ... </script>, which this script rewrites.
It reads the CSV files written by vvi_arp_sim.py / cardiac_output_sim.py and runs
the few seed-1 simulations whose beat-by-beat data and waveforms the charts need.

Run:  python build_dashboard.py      (numpy, scipy; about 1 min)
Run vvi_arp_sim.py and cardiac_output_sim.py first if you changed the model.
"""
import csv
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from cardiac_output_sim import co_trace
from vvi_arp_sim import SCENARIOS, AFConduction, Pacer, simulate

HERE = os.path.dirname(os.path.abspath(__file__))
HTML = [os.path.join(HERE, n) for n in ("dashboard.html", "dashboard_es.html")]
HERO = "AF + VVI ARP-V, variable delay"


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
    corr = float(np.corrcoef(sv, rrp)[0, 1]) if rrp.std() > 1e-6 and sv.std() > 1e-6 else None  # None: constant rhythm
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
    """One steady-state beat at 70 bpm, all paced: waveforms and PV loop."""
    beats = simulate(T=20.0, pacer=Pacer(mode="fixed", LR=70), af=AFConduction(conducts=False),
                     record=True)
    d = beats[-2]
    w = d["wave"]
    k = slice(None, None, 2)
    return dict(t=r(w["t"][k] - d["t"], 4), plv=r(w["Plv"][k], 1), pao=r(w["Pao"][k], 1),
                pla=r(w["Pla"][k], 2), v=r(w["V"][k], 1), qa=r(w["Qa"][k], 0),
                edv=r(d["EDV"], 1), esv=r(d["ESV"], 1), sv=r(d["SV_ej"], 1), qt=r(1000 * d["QT"], 0),
                rr=r(1000 * d["RR"], 0))


if __name__ == "__main__":
    with ProcessPoolExecutor() as ex:
        f_beat = ex.submit(steady_beat)
        runs = dict(ex.map(run_scenario, SCENARIOS))
        beat70 = f_beat.result()
    sweeps = read_csv("co_sweeps.csv")
    data = dict(
        scen=read_csv("scenario_summary_arp.csv"),
        coScen=read_csv("co_scenarios.csv"),
        rate=[x for x in sweeps if x["analysis"].startswith("rate")],
        delay=[x for x in sweeps if x["analysis"].startswith("delay sweep")],
        var=[x for x in sweeps if x["analysis"].startswith("delay variability")],
        sens=read_csv("co_sensitivity.csv"),
        beats={k: {kk: vv for kk, vv in v.items() if kk != "hero"} for k, v in runs.items()},
        hero=runs[HERO]["hero"],
        beat70=beat70,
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
