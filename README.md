# Static meter simulation (MSTS case study)

Simulation of the measurement chain of a static electricity meter:

    signal (fine reference grid) -> input filter -> sampling -> ADC -> algorithm -> error vs true value

Two parameter profiles exist and every stage can be switched between them on its own:

* **baseline**: our own choices, taken from research papers.
* **hardware**: the hardware team's values, kept as a comparison option. Updated 2026-12-04:
  384 kS/s (replaces 10 and 6.4 kS/s), 20 ms window, voltage and current sampled at the same time
  (two ADCs, about 17 ns apart), 2.8 Vpp around 1.65 V, 97 ohm shunt with 3.4 mA rms,
  12-bit unipolar 0 to 3.3 V ADC, RC 1 kohm / 6.8 nF (cutoff 23.4 kHz).

The earlier 30 us voltage/current gap is kept only as a **sensitivity study** (skew modes
`uncorrected`, `linear`, `dft`).

## Layout

    src/meter_sim/      the package
        config.py       every parameter, the two profiles, per-stage switching, reference-grid rule
        signals.py      W1 sine phase sweep, W2 5th harmonic, W3 phase-fired current
        reference.py    true P, P1, Q1, P_H, per-harmonic powers (band-limited to 3.15 kHz)
        chain.py        filter (RC, Butterworth, Bessel), sampling gap, ADC (noise, clipping), correction
        algorithms.py   A1 mean(v i), A2 fundamental only (DFT at 50 Hz), A3 sum of harmonic powers
        metrics.py      error % and error as % of S
        experiments.py  sweeps and comparisons (ablation, filters, cutoff, ADC bits, skew, current level)
        services.py     what the UI calls (request dict in, JSON-safe results out)
        spectral.py     DFT helpers
    streamlit_app/      Streamlit UI (no simulation logic). Sidebar: waveform, the four chain stages
                        (baseline or hardware, with the actual values shown) and fine tuning.
                        Sampling rate and window are chosen on the main screen. Only the first-order RC
                        filter is shown; Butterworth and Bessel are in the engine and the notebook.
                        Tabs: Waveforms, Error table (filters for waveform, rate, algorithm and a
                        'whole table' switch), Error sources, Harmonic power, Filter/ADC/timing.
                        The full baseline-vs-hardware comparison is `experiments.profile_comparison`
                        (used in the notebook); the app shows it through Error sources and the
                        'All baseline' / 'All hardware' buttons.
    notebooks/          msts_steps_1_5.ipynb (runs and plots, explanations under every table and graph)
    tests/              engine and service tests
    results/            W1 error tables as CSV

## Run

    python -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    pip install -e .
    streamlit run streamlit_app/app.py        # interface
    jupyter lab notebooks/msts_steps_1_5.ipynb
    pytest                                     # 50 tests
    pytest streamlit_app/test_app.py           # app tests

## Key rules

* **Reference grid** = smallest grid every sampling rate divides, at least 640 kS/s. 3.2, 6.4, 10, 20 kS/s
  give 640 kS/s; adding 384 kS/s gives 1,920 kS/s.
* **True values** are computed on the grid and band-limited to 3.15 kHz (63rd harmonic).
* **Windows**: 20 ms (1 cycle, 50 Hz bins) and 0.2 s (10 cycles, 5 Hz bins). Without noise both give the same result.
* **A3** sums only harmonics below Nyquist and inside the band.
* **Signal levels**: baseline is bipolar and normalised (default: highest peak of each channel = 0.8 of the half range);
  hardware uses fixed volts. The ADC model reports clipped samples.
* **Error** = (reading - true) / true x 100, plus the error as a share of apparent power S where the true value is near zero.
  The +/-0.5 % line is a yardstick from the reference paper (EN 50470-3 not read).
* **Skew sign**: with the current sampled *after* the voltage, a lagging load looks less lagging and P reads *high*.
  (The earlier handoff note had the opposite sign; the simulation and a test confirm plus.)

## Assumptions to confirm
* 2.8 Vpp: on the voltage channel or the generator? (whiteboard calculation gives about 0.8 V peak at X)
* 3.4 mA rms versus 2.9 mA rms from the whiteboard calculation.
* "-0.004 dB" filter target: at which frequency?
* W3 line impedance: 0.1 ohm with placeholders 230 V and 10 A.
* ADC noise: off by default; 1 LSB used only as an example in the notebook.
* Final PCB (shunt, current range, capacitor tolerance) is not decided.
