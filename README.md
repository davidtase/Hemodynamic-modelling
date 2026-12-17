# ARP-V pacing model

### [▶ Open the interactive dashboard](https://davidtase.github.io/Hemodynamic-modelling/) · [Versión en español](https://davidtase.github.io/Hemodynamic-modelling/dashboard_es.html)

[![Dashboard preview: simulated pressures under ARP-V pacing. Click to open the interactive dashboard.](dashboard_preview.png)](https://davidtase.github.io/Hemodynamic-modelling/)

A lumped hemodynamic model of the left heart and arteries (Simaan 2009: time-varying elastance and Windkessel), driven by atrial fibrillation and a VVI pacemaker. The end of the T wave is not measured, so each pace is timed from the end of the absolute refractory period (ARP) of the last ventricular event, plus a delay (ARP-V). The dashboard explains the theory, derives the equations, shows the simulated pressures and cardiac output, and has a searchable glossary of every symbol.

## Main results

- Pacing in AF raises cardiac output from 4.545 L/min (backup VVI 40) to 5.045 L/min (VVI 70 or ARP-V).
- With a fixed delay, ARP-V is a VVI escape interval (ARP + D₀ = 857 ms = 70 bpm) and reproduces VVI 70 exactly.
- A variable delay costs 0.06% of cardiac output at ±60 ms, at the same mean rate.
- No pace fell inside systole: the shortest time from aortic valve closure to a pace was 420 ms.

Model results, not clinical data.

## Run it

Python 3 with numpy, scipy and matplotlib (on Windows, type `python` instead of `python3`):

```
python3 vvi_arp_sim.py           # six scenarios -> scenario_summary_arp.csv
python3 cardiac_output_sim.py    # cardiac-output analyses -> co_*.csv, co_results.png
python3 build_dashboard.py       # refresh the data in dashboard.html and dashboard_es.html
```

## Files

| File | Content |
|---|---|
| `dashboard.html`, `dashboard_es.html` | The dashboard in English and Spanish: single files that also open offline |
| `vvi_arp_sim.py` | Plant, AF rhythm, VVI and ARP-V pacemaker, six scenarios |
| `cardiac_output_sim.py` | Cardiac output by scenario, rate and delay sweeps, variability, sensitivity |
| `build_dashboard.py` | Writes the simulation results into both dashboards |
| `scenario_summary_arp.csv`, `co_*.csv`, `co_results.png` | Results of the scripts above |
| `vvi_tend_sim.py`, `scenario_summary.csv`, `rr_sv_scenarios.png` | Earlier T_end-V version, kept for the verification log |
| `index.html` | Start page of the website: it opens `dashboard.html` |
