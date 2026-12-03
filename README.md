# Static meter simulation software (MSTS case study)

Simulation of the measurement chain of static electricity meters: input filter, voltage/current sampling, ADC, power
algorithms, errors against a reference. Two profiles (our baseline and the hardware team's values) can be compared stage
by stage. The engine (`src/meter_sim/`) is used by both the Streamlit UI and the notebook.

```
src/meter_sim/        simulation engine, plain Python (the installable package)
  config.py           every parameter; two profiles (baseline, hardware), selectable per stage
  signals.py          waveforms W1, W2, W3          spectral.py   harmonic phasors and per-harmonic power
  reference.py        true values (640 kS/s, band-limited)
  chain.py            input filter, skew modes (simultaneous/corrected/uncorrected), generic ADC
  algorithms.py       A1, A2, A3                    metrics.py    error measures
  experiments.py      sweeps, stage ablation, skew-mode table
  services.py         what the UI calls: request dict in, JSON-safe results out; validates input (InvalidConfig)
streamlit_app/        Streamlit UI (imports meter_sim.services; no simulation logic of its own)
notebooks/            msts_steps_1_3.ipynb (run and plot, explanation under every table/graph)
results/              CSVs written by the notebook (overwritten on every run, not committed)
tests/                engine and services tests
```

## Setup (once)
```
python -m venv venv && source venv/bin/activate      # Windows: venv\\Scripts\\activate
pip install -r requirements.txt
pip install -e .                                     # makes `import meter_sim` work everywhere
python -m pytest                                     # 60 passed (engine, services, Streamlit smoke test)
```

## Run the UI
From the project root:
```
streamlit run streamlit_app/app.py
```
Opens http://localhost:8501. In the sidebar pick baseline or hardware **per stage** (or "All baseline"/"All hardware"),
fine-tune skew mode, gap, ADC bits, filter and signal level, and choose waveform, parameter, rate and window. Six views
(signal & reference, sampling chain, error sweep, error sources, skew modes, baseline vs hardware), each with an
explanation under every plot and table. Results are cached per request, so going back to a view is instant.
Invalid settings (for example a rate that does not divide 640 kS/s) show a readable error.

## Run the notebook
```
jupyter notebook notebooks/msts_steps_1_3.ipynb
```
Run All. Start Jupyter from the activated `venv` (or pick the `venv` interpreter/kernel in VS Code); otherwise the
notebook cannot find `meter_sim` (`ModuleNotFoundError`). CSVs go to `results/` and are overwritten on every run.

## Use the engine from Python
```python
from meter_sim import make_config
from meter_sim.experiments import w1_table, summary

cfg = make_config("hardware")           # or "baseline", or make_config("baseline", filter="hardware")
print(summary(w1_table(cfg)))
```
