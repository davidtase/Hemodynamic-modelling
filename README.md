# ARP-V pacing model

### [▶ Open the interactive dashboard](https://davidtase.github.io/Hemodynamic-modelling/) · [Versión en español](https://davidtase.github.io/Hemodynamic-modelling/dashboard_es.html)

[![Dashboard preview: simulated pressures under ARP-V pacing. Click to open the interactive dashboard.](dashboard_preview.png)](https://davidtase.github.io/Hemodynamic-modelling/)

A lumped model of the whole circulation, driven by atrial fibrillation and a VVI pacemaker:

- **Left heart and systemic arteries:** Simaan (2009), with a time-varying elastance and a Windkessel.
- **Right heart, systemic veins and lungs:** Smith et al. (2004), with a normal pulmonary vascular resistance (1 Wood unit).
- **Breathing thorax:** pleural pressure acts on both ventricles, the left atrium, the aortic root and the pulmonary arteries. Each breath has its own duration, inspiratory fraction and depth (Tobin 1988).

The end of the T wave is not measured, so each pace is timed from the end of the absolute refractory period (ARP) of the last ventricular event, plus a delay (ARP-V). The delay carries heart-rate variability: respiratory sinus arrhythmia locked to breathing, plus noise in one of two versions:

- **Version A:** pink (1/f) noise, as in healthy sinus rhythm.
- **Version B:** the same pink noise up to 0.15 Hz, then a flat (white) floor up to half the heart rate, the fastest variation that one delay per beat can produce.

The dashboard explains the theory, derives the equations, shows the simulated pressures and cardiac output, and has a searchable glossary of every symbol.

## Main results

- Pacing in AF raises cardiac output from 4.321 L/min (backup VVI 40) to 5.037 L/min (VVI 70). ARP-V with the HRV delay gives 5.048 L/min in version A and 5.042 in version B.
- With a fixed delay, ARP-V is a VVI escape interval (ARP + D₀ = 857 ms = 70 bpm) and reproduces VVI 70 exactly, also with breathing.
- At the same mean rate, with every beat paced, version A (delay SD 44 ms) changes cardiac output by +0.08% ± 0.07% and version B (48 ms) by +0.01% ± 0.05%.
- In AF the conducted beats alone already put a white floor in the RR spectrum, about five times that of version B. The two versions look different only when nearly every beat is paced.
- The phase of the delay relative to breathing matters more than its size. At a delay SD of 45 ms, RSA locked to breathing gives +0.11%, pink noise −0.15% and RSA in anti-phase −0.65%. At twice the normal breathing depth the gap grows to +0.54% against −0.70%.
- Breathing is in the normal range: systolic pressure varies by 7.5 mmHg within a breath, and mean pulmonary arterial pressure is 14.6 mmHg.
- Cardiac output peaks at about 80 bpm (5.17 L/min).
- No pace fell inside systole: the shortest time from aortic valve closure to a pace was 347 ms.

These are model results, not clinical data. The dashboard lists the limitations.

## Run it

Python 3 with numpy, scipy and matplotlib (on Windows, type `python` instead of `python3`):

```
python3 vvi_arp_sim.py           # eight scenarios -> scenario_summary_arp.csv  (about 2 min)
python3 cardiac_output_sim.py    # cardiac-output analyses -> co_*.csv, co_results.png  (about 30 min)
python3 build_dashboard.py       # refresh the data in dashboard.html and dashboard_es.html
```

## Files

| File | Content |
|---|---|
| `dashboard.html`, `dashboard_es.html` | The dashboard in English and Spanish: single files that also open offline |
| `vvi_arp_sim.py` | Plant (left and right heart, lungs, breathing thorax), AF rhythm, VVI and ARP-V pacemaker with both versions of the HRV delay, eight scenarios |
| `cardiac_output_sim.py` | Cardiac output by scenario, rate and delay sweeps, HRV structure, breathing depth, sensitivity |
| `build_dashboard.py` | Writes the simulation results into both dashboards |
| `scenario_summary_arp.csv`, `co_*.csv`, `co_results.png` | Results of the scripts above |
| `vvi_tend_sim.py`, `scenario_summary.csv`, `rr_sv_scenarios.png` | Earlier T_end-V version (left heart only), kept for the verification log |
| `index.html` | Start page of the website: it opens `dashboard.html` |
