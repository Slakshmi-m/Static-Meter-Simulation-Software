"""Experiments: sweeps and comparisons built from the chain and the algorithms.

Every function returns a pandas DataFrame (long format) that the notebook, the Streamlit UI
and the CSV export all use.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .algorithms import a1, a2, a3
from .chain import run_chain
from .config import (HARDWARE_BREADBOARD_FILTER, HARDWARE_OFFSET_S, LEGACY_GAP_S, STAGES,
                     Config, FilterStage, make_config, reference_grid_hz, with_stage)
from .metrics import error_pct, error_pct_of_s, is_near_zero
from .reference import reference
from .signals import WAVES, make_signal


# ----------------------------------------------------------------------------- one point
def evaluate(cfg: Config, sig, ref, rate_hz: float, window: str) -> list[dict]:
    """Run one signal through the chain and apply A1, A2, A3. Returns result rows."""
    s = run_chain(cfg, sig, rate_hz, window)
    r1 = a1(s.v, s.i)
    r2 = a2(s.v, s.i, s.cycles)
    r3 = a3(s.v, s.i, s.cycles, rate_hz, cfg.mains_hz, cfg.band_hz)
    items = [
        ("A1", "P", r1["P"], ref.P),
        ("A2", "P1", r2["P1"], ref.P1),
        ("A2", "Q1", r2["Q1"], ref.Q1),
        ("A2", "P (fundamental used as total)", r2["P1"], ref.P),
        ("A3", "P", r3["P"], ref.P),
        ("A3", "P1", r3["P1"], ref.P1),
        ("A3", "Q1", r3["Q1"], ref.Q1),
        ("A3", "P_H", r3["P_H"], ref.P_H),
    ]
    rows = []
    for algo, qty, reading, true in items:
        rows.append({
            "wave": sig.name, "param": sig.param, "rate_kSps": rate_hz / 1000.0,
            "window": window, "algo": algo, "quantity": qty,
            "reading": reading, "true": true,
            "err_pct": error_pct(reading, true),
            "err_pct_of_S": error_pct_of_s(reading, true, ref.S),
            "near_zero": is_near_zero(true, ref.S), "S": ref.S,
            "clipped_v": s.info["clipped_v"], "clipped_i": s.info["clipped_i"],
        })
    return rows


def _rates(cfg, rates):
    return tuple(rates) if rates else tuple(cfg.sampling.rates_hz)


def _windows(cfg, windows):
    return tuple(windows) if windows else tuple(cfg.window.windows)


def sweep(cfg: Config, wave: str, params=None, rates=None, windows=None) -> pd.DataFrame:
    """The full error table for one waveform: every parameter value x rate x window."""
    rates, windows = _rates(cfg, rates), _windows(cfg, windows)
    params = tuple(params) if params is not None else WAVES[wave][1]
    grid = reference_grid_hz(rates)
    rows = []
    for p in params:
        sig = make_signal(wave, p, grid)
        ref = reference(sig, cfg.band_hz)
        for rate in rates:
            for win in windows:
                rows.extend(evaluate(cfg, sig, ref, rate, win))
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Worst error over the sweep, per rate, window, algorithm and quantity."""
    keys = ["wave", "rate_kSps", "window", "algo", "quantity"]
    out = []
    for k, g in df.groupby(keys, sort=False):
        far = g[~g["near_zero"]]
        out.append({**dict(zip(keys, k)),
                    "worst_err_pct_of_S": g["err_pct_of_S"].abs().max(),
                    "worst_err_pct": far["err_pct"].abs().max() if len(far) else np.nan,
                    "points": len(g)})
    return pd.DataFrame(out)


def worst(cfg: Config, wave: str, rate_hz: float, window: str = "20ms", params=None,
          algo: str = "A3", quantity: str = "P") -> float:
    """Worst |error| as a share of S for one algorithm and quantity."""
    df = sweep(cfg, wave, params, (rate_hz,), (window,))
    g = df[(df.algo == algo) & (df.quantity == quantity)]
    return float(g["err_pct_of_S"].abs().max())


# ----------------------------------------------------------------------------- comparisons
def stage_ablation(wave: str = "W1", rate_hz: float = 10000, params=None,
                   algo: str = "A3", quantity: str = "P", window: str = "20ms") -> pd.DataFrame:
    """Start with all baseline, switch one stage at a time to hardware.

    Which stage causes the error? The "sampling" row evaluates at the hardware rate
    (384 kS/s); the other rows at ``rate_hz``. Windows do not change a noiseless result.
    """
    variants = [("all baseline", make_config("baseline"), rate_hz)]
    for st in STAGES:
        cfg = make_config("baseline", **{st: "hardware"})
        variants.append((f"{st} -> hardware", cfg,
                         cfg.sampling.rates_hz[0] if st == "sampling" else rate_hz))
    hw = make_config("hardware")
    variants.append(("all hardware", hw, hw.sampling.rates_hz[0]))
    rows = []
    for label, cfg, rate in variants:
        try:
            err = worst(cfg, wave, rate, window, params, algo, quantity)
        except ValueError as e:      # e.g. hardware signal volts with the ideal ADC is fine
            err, label = float("nan"), f"{label} ({e})"
        rows.append({"variant": label, "rate_kSps": rate / 1000.0,
                     "worst_err_pct_of_S": err})
    return pd.DataFrame(rows)


def profile_comparison(wave: str = "W1", params=None, windows=("20ms",)) -> pd.DataFrame:
    """All baseline vs all hardware, full summary tables stacked."""
    frames = []
    for prof in ("baseline", "hardware"):
        cfg = make_config(prof)
        s = summary(sweep(cfg, wave, params, None, windows))
        s.insert(0, "profile", prof)
        frames.append(s)
    return pd.concat(frames, ignore_index=True)


def skew_comparison(cfg: Config, wave: str = "W1", rate_hz: float = 10000, params=None,
                    gaps=(LEGACY_GAP_S, HARDWARE_OFFSET_S), window: str = "20ms") -> pd.DataFrame:
    rows = []
    cases = [("simultaneous", "simultaneous", 0.0)]
    for g in gaps:
        for mode in ("uncorrected", "linear", "dft"):
            cases.append((f"{mode}, gap {g * 1e6:g} us", mode, g))
    for label, mode, g in cases:
        c = with_stage(cfg, "timing", skew_mode=mode, gap_s=g)
        rows.append({"case": label, "rate_kSps": rate_hz / 1000.0,
                     "worst_err_pct_of_S": worst(c, wave, rate_hz, window, params)})
    return pd.DataFrame(rows)


FILTER_SET = (("rc", 1), ("butterworth", 2), ("butterworth", 4), ("bessel", 2), ("bessel", 4))


def filter_comparison(cfg: Config, rate_hz: float = 10000, fc_hz: float = 3150.0,
                      waves=("W1", "W3"), window: str = "20ms") -> pd.DataFrame:
    rows = []
    for kind, order in FILTER_SET:
        c = with_stage(cfg, "filter", kind=kind, order=order, fc_hz=fc_hz, r_ohm=None, c_f=None)
        for w in waves:
            rows.append({"filter": f"{kind} {order}", "fc_Hz": fc_hz, "wave": w,
                         "rate_kSps": rate_hz / 1000.0,
                         "worst_err_pct_of_S": worst(c, w, rate_hz, window)})
    return pd.DataFrame(rows)


def cutoff_sweep(cfg: Config, wave: str = "W3", rate_hz: float = 10000,
                 cutoffs=(3150, 4000, 5000, 6300), window: str = "20ms") -> pd.DataFrame:
    rows = []
    for fc in cutoffs:
        c = with_stage(cfg, "filter", fc_hz=float(fc), r_ohm=None, c_f=None)
        rows.append({"fc_Hz": fc, "rate_kSps": rate_hz / 1000.0, "wave": wave,
                     "worst_err_pct_of_S": worst(c, wave, rate_hz, window)})
    return pd.DataFrame(rows)


def adc_sweep(cfg: Config, wave: str = "W1", rate_hz: float = 10000,
              bits=(None, 10, 12, 14, 16), noise_lsb: float | None = None,
              window: str = "20ms") -> pd.DataFrame:
    rows = []
    for b in bits:
        kw = {"bits": b}
        if noise_lsb is not None:
            kw["noise_lsb"] = noise_lsb
        c = with_stage(cfg, "adc", **kw)
        rows.append({"bits": "ideal" if b is None else str(b), "rate_kSps": rate_hz / 1000.0,
                     "wave": wave, "worst_err_pct_of_S": worst(c, wave, rate_hz, window)})
    return pd.DataFrame(rows)


def current_sweep(cfg: Config, wave: str = "W1", rate_hz: float | None = None,
                  currents_a=(75e-6, 0.5e-3, 1e-3, 2.9e-3, 3.4e-3, 5e-3, 10e-3),
                  window: str = "20ms") -> pd.DataFrame:
    """Hardware signal stage: how the error grows when the current (through the shunt) is small."""
    rate = rate_hz or cfg.sampling.rates_hz[0]
    rows = []
    for i_a in currents_a:
        c = with_stage(cfg, "signal", current_rms_a=i_a)
        s = c.signal
        rows.append({"current_mA_rms": i_a * 1e3, "shunt_peak_mV": s.shunt_peak_v * 1e3,
                     "codes_at_peak": s.shunt_peak_v / (c.adc.vref_v / 2 ** (c.adc.bits or 12)),
                     "worst_err_pct_of_S": worst(c, wave, rate, window)})
    return pd.DataFrame(rows)


def harmonic_table(cfg: Config, wave: str, param: float, rate_hz: float, window: str = "20ms",
                   top: int = 15) -> pd.DataFrame:
    """Per-harmonic P_h: true value against the A3 reading."""
    grid = reference_grid_hz((rate_hz,))
    sig = make_signal(wave, param, grid)
    ref = reference(sig, cfg.band_hz)
    s = run_chain(cfg, sig, rate_hz, window)
    r3 = a3(s.v, s.i, s.cycles, rate_hz, cfg.mains_hz, cfg.band_hz)
    n = min(len(ref.Ph), len(r3["Ph"]))
    df = pd.DataFrame({"h": np.arange(1, n + 1),
                       "f_Hz": cfg.mains_hz * np.arange(1, n + 1),
                       "P_h true": ref.Ph[:n], "P_h A3": r3["Ph"][:n],
                       "Q_h true": ref.Qh[:n], "Q_h A3": r3["Qh"][:n]})
    df["P_h error (% of S)"] = (df["P_h A3"] - df["P_h true"]) / ref.S * 100.0
    keep = df[(df["P_h true"].abs() > 1e-9) | (df["P_h A3"].abs() > 1e-9)]
    return keep.head(top).reset_index(drop=True)


# ----------------------------------------------------------------------------- export
def export_w1(results_dir: str) -> list[str]:
    """Write the W1 tables (baseline and hardware, long and summary) as CSV files."""
    import os
    os.makedirs(results_dir, exist_ok=True)
    out = []
    for prof in ("baseline", "hardware"):
        df = sweep(make_config(prof), "W1")
        for kind, frame in (("long", df), ("summary", summary(df))):
            path = os.path.join(results_dir, f"w1_errors_{kind}_{prof}.csv")
            frame.to_csv(path, index=False)
            out.append(path)
    return out
