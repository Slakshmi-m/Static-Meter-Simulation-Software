"""What the user interface calls: a request dict goes in, JSON-safe results come out.

The UI has no simulation logic. Wrong input raises ``RequestError`` with a readable message.

Request keys (all optional except where noted):
  wave          "W1" | "W2" | "W3" | "W4" | "W5"
  stages        {stage: "baseline" | "hardware"}  for signal, sampling, timing, adc, filter, window
  tune          fine-tuning of single settings, see TUNE_KEYS
  param         the sweep value shown in single-waveform views (degrees)
  rate_kSps     the sampling rate used in single-rate views
  window        "20ms" | "0.2s"
"""
from __future__ import annotations

import math

import numpy as np

from . import experiments as ex
from .chain import run_chain, transfer
from .config import (HARDWARE_BREADBOARD_FILTER, PROFILES, STAGES, WINDOW_CYCLES, Config,
                     make_config, reference_grid_hz, with_stage)
from .reference import reference
from .signals import WAVES, make_signal

CHOICES = {
    "wave": list(WAVES),
    "profile": list(PROFILES),
    "stages": list(STAGES),
    "skew_mode": ["simultaneous", "uncorrected", "linear", "dft"],
    "filter_kind": ["rc", "butterworth", "bessel"],
    "window": list(WINDOW_CYCLES),
    "bits": ["ideal", 8, 10, 12, 14, 16],
    "level_ref": ["peak", "fundamental"],
}
TUNE_KEYS = ("skew_mode", "gap_us", "bits", "noise_lsb", "filter_kind", "filter_order",
             "cutoff_hz", "mismatch_pct", "level", "level_ref", "voltage_vpp", "shunt_ohm",
             "current_mA", "current_two_channels", "rates_kSps", "windows")


class RequestError(ValueError):
    """Raised for input the user can correct; the message says how."""


# ----------------------------------------------------------------------------- helpers
def _clean(x):
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return None if (math.isnan(x) or math.isinf(x)) else x
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def records(df) -> dict:
    cols = list(df.columns)
    rows = [[_clean(v) for v in row] for row in df.itertuples(index=False, name=None)]
    return {"columns": cols, "rows": rows}


MAX_GRID_HZ = 4_000_000


def _check_grid(rates):
    g = reference_grid_hz(rates)
    if g > MAX_GRID_HZ:
        raise RequestError(
            f"these sampling rates need a {g / 1e6:.1f} MS/s reference grid (the limit is "
            f"{MAX_GRID_HZ / 1e6:.0f} MS/s). Use rates that divide a common grid, "
            "e.g. 3.2, 6.4, 10, 20 and 384 kS/s")


def _num(req, key, lo, hi, what):
    try:
        v = float(req[key])
    except (TypeError, ValueError):
        raise RequestError(f"{what} must be a number") from None
    if not lo <= v <= hi:
        raise RequestError(f"{what} must be between {lo:g} and {hi:g}")
    return v


# ----------------------------------------------------------------------------- config
def build_config(req: dict) -> Config:
    stages = dict(req.get("stages") or {})
    base = stages.pop("all", "baseline")
    for st, prof in stages.items():
        if st not in STAGES:
            raise RequestError(f"unknown stage '{st}'")
        if prof not in PROFILES:
            raise RequestError(f"stage '{st}': profile must be baseline or hardware")
    cfg = make_config(base, **stages)
    t = req.get("tune") or {}
    unknown = set(t) - set(TUNE_KEYS)
    if unknown:
        raise RequestError(f"unknown setting(s): {', '.join(sorted(unknown))}")
    if "skew_mode" in t:
        if t["skew_mode"] not in CHOICES["skew_mode"]:
            raise RequestError("skew_mode must be simultaneous, uncorrected, linear or dft")
        cfg = with_stage(cfg, "timing", skew_mode=t["skew_mode"])
    if "gap_us" in t:
        cfg = with_stage(cfg, "timing", gap_s=_num(t, "gap_us", 0, 1000, "gap (us)") * 1e-6)
    if "bits" in t:
        b = t["bits"]
        if b in (None, "ideal"):
            cfg = with_stage(cfg, "adc", bits=None)
        else:
            cfg = with_stage(cfg, "adc", bits=int(_num(t, "bits", 4, 24, "ADC bits")))
    if "noise_lsb" in t:
        cfg = with_stage(cfg, "adc", noise_lsb=_num(t, "noise_lsb", 0, 50, "noise (LSB)"))
    if "filter_kind" in t:
        if t["filter_kind"] not in CHOICES["filter_kind"]:
            raise RequestError("filter must be rc, butterworth or bessel")
        cfg = with_stage(cfg, "filter", kind=t["filter_kind"])
    if "filter_order" in t:
        cfg = with_stage(cfg, "filter", order=int(_num(t, "filter_order", 1, 8, "filter order")))
    if "cutoff_hz" in t:
        cfg = with_stage(cfg, "filter", fc_hz=_num(t, "cutoff_hz", 100, 1e6, "cutoff (Hz)"),
                         r_ohm=None, c_f=None)
    if "mismatch_pct" in t:
        cfg = with_stage(cfg, "filter",
                         mismatch=_num(t, "mismatch_pct", -50, 50, "mismatch (%)") / 100.0)
    if "level" in t:
        cfg = with_stage(cfg, "signal", level=_num(t, "level", 0.01, 1.0, "signal level"))
    if "level_ref" in t:
        cfg = with_stage(cfg, "signal", level_ref=t["level_ref"])
    if "voltage_vpp" in t:
        cfg = with_stage(cfg, "signal",
                         voltage_peak_v=_num(t, "voltage_vpp", 0.01, 3.3, "voltage (Vpp)") / 2)
    if "shunt_ohm" in t:
        cfg = with_stage(cfg, "signal", shunt_ohm=_num(t, "shunt_ohm", 0.1, 1e5, "shunt (ohm)"))
    if "current_mA" in t:
        cfg = with_stage(cfg, "signal",
                         current_rms_a=_num(t, "current_mA", 0.001, 1000, "current (mA)") * 1e-3)
    if "current_two_channels" in t:
        cfg = with_stage(cfg, "signal", current_from_two_channels=bool(t["current_two_channels"]))
    if "rates_kSps" in t:
        rates = tuple(int(round(float(r) * 1000)) for r in t["rates_kSps"])
        if not rates:
            raise RequestError("choose at least one sampling rate")
        _check_grid(rates)
        cfg = with_stage(cfg, "sampling", rates_hz=rates)
    if "windows" in t:
        w = tuple(t["windows"])
        if not w or any(x not in WINDOW_CYCLES for x in w):
            raise RequestError("windows must be 20ms and/or 0.2s")
        cfg = with_stage(cfg, "window", windows=w)
    return cfg


def _rate(req, cfg) -> float:
    r = req.get("rate_kSps")
    if r is None:
        return float(cfg.sampling.rates_hz[0])
    r = float(r) * 1000.0
    if r <= 0:
        raise RequestError("sampling rate must be positive")
    return r


def _wave(req) -> str:
    w = req.get("wave", "W1")
    if w not in WAVES:
        raise RequestError(f"unknown waveform '{w}'; choose one of {list(WAVES)}")
    return w


def _safe(fn, *a, **k):
    try:
        return fn(*a, **k)
    except RequestError:
        raise
    except ValueError as e:
        raise RequestError(str(e)) from None


# ----------------------------------------------------------------------------- views
def stage_text(cfg: Config, stage: str) -> str:
    """One plain-language line with the actual values of a stage."""
    s, f, a, t, sm, w = cfg.signal, cfg.filter, cfg.adc, cfg.timing, cfg.sampling, cfg.window
    if stage == "signal":
        if s.mode == "normalised":
            return (f"normalised, no volts; each channel scaled to {s.level:g} of the ADC half range "
                    f"({'highest peak' if s.level_ref == 'peak' else 'fundamental peak'})")
        return (f"{s.voltage_peak_v * 2:g} Vpp around {s.offset_v:g} V; {s.current_rms_a * 1e3:g} mA rms "
                f"through a {s.shunt_ohm:g} \u03a9 shunt ({s.shunt_peak_v * 1e3:.0f} mV peak)"
                + ("; current = T - X" if s.current_from_two_channels else ""))
    if stage == "sampling":
        return ", ".join(f"{r / 1000:g}" for r in sm.rates_hz) + " kS/s"
    if stage == "timing":
        if t.skew_mode == "simultaneous":
            return ("voltage and current sampled at the same time"
                    + (" (two ADCs, about 17 ns apart)" if cfg.sources.get("timing") == "hardware" else ""))
        return f"{t.skew_mode}, current sampled {t.gap_s * 1e6:g} us after the voltage"
    if stage == "adc":
        if a.bits is None:
            return "ideal (no amplitude rounding), bipolar"
        rng = "0 to " + f"{a.vref_v:g} V" if a.kind == "unipolar" else "bipolar"
        return f"{a.bits}-bit, {rng}" + (f", noise {a.noise_lsb:g} LSB" if a.noise_lsb else "")
    if stage == "filter":
        what = (f"RC, {f.r_ohm / 1000:g} k\u03a9 + {f.c_f * 1e9:g} nF" if f.r_ohm and f.c_f
                else ("RC, 1st order" if f.kind == "rc" else f"{f.kind}, order {f.order}"))
        return f"{what}, cutoff {f.cutoff_hz / 1000:.3g} kHz" + (
            f", mismatch {f.mismatch * 100:g} %" if f.mismatch else "")
    if stage == "window":
        return ", ".join(w.windows)
    raise ValueError(stage)


def stage_labels(req: dict | None = None) -> dict:
    """{stage: {profile: text}}: what 'baseline' and 'hardware' mean for each stage."""
    cfgs = {p: make_config(p) for p in PROFILES}
    return {st: {p: stage_text(cfgs[p], st) for p in PROFILES} for st in STAGES}


def describe_config(req: dict) -> dict:
    """The resolved values behind the settings."""
    cfg = _safe(build_config, req)
    rates = list(cfg.sampling.rates_hz)
    names = {"signal": "Signal", "sampling": "Sampling rates", "timing": "Timing", "adc": "ADC",
             "filter": "Filter", "window": "Window"}
    rows = [[names[st], stage_text(cfg, st)] for st in STAGES]
    rows[1][1] += f"; reference grid {reference_grid_hz(rates) / 1000:g} kS/s"
    return {"sources": cfg.sources, "rows": rows, "grid_kSps": reference_grid_hz(rates) / 1000.0}


def waveform_view(req: dict) -> dict:
    cfg = _safe(build_config, req)
    wave = _wave(req)
    rate = _rate(req, cfg)
    window = req.get("window", cfg.window.windows[-1])
    param = float(req.get("param", WAVES[wave][1][0]))
    _check_grid(tuple(cfg.sampling.rates_hz) + (int(round(rate)),))
    grid = reference_grid_hz(tuple(cfg.sampling.rates_hz) + (int(round(rate)),))
    sig = _safe(make_signal, wave, param, grid)
    ref = reference(sig, cfg.band_hz)
    s = _safe(run_chain, cfg, sig, rate, window)
    n = int(round(rate / cfg.mains_hz))
    t_ms = (np.arange(n) / rate * 1000.0)
    return {
        "grid_t_ms": (sig.t * 1000.0).tolist()[::max(1, sig.n // 4000)],
        "grid_v": sig.v.tolist()[::max(1, sig.n // 4000)],
        "grid_i": sig.i.tolist()[::max(1, sig.n // 4000)],
        "t_ms": t_ms.tolist(), "v": s.v[:n].tolist(), "i": s.i[:n].tolist(),
        "samples_per_cycle": n,
        "reference": {k: _clean(getattr(ref, k)) for k in ("P", "P1", "Q1", "P_H", "S")},
        "info": {k: _clean(v) for k, v in s.info.items()},
        "wave": wave, "param": param, "rate_kSps": rate / 1000.0, "window": window,
    }


def error_table(req: dict) -> dict:
    cfg = _safe(build_config, req)
    wave = _wave(req)
    df = _safe(ex.sweep, cfg, wave)
    return {"long": records(df), "summary": records(ex.summary(df)),
            "limit_pct": 0.5, "wave": wave}


def _win(req) -> str:
    w = req.get("window", "20ms")
    if w not in WINDOW_CYCLES:
        raise RequestError("window must be 20ms or 0.2s")
    return w


def ablation(req: dict) -> dict:
    wave = _wave(req)
    rate = _rate(req, build_config(req)) if req.get("rate_kSps") else 10000.0
    return records(_safe(ex.stage_ablation, wave, rate, window=_win(req)))


def profile_comparison(req: dict) -> dict:
    return records(_safe(ex.profile_comparison, _wave(req)))


def skew_view(req: dict) -> dict:
    cfg = _safe(build_config, req)
    return records(_safe(ex.skew_comparison, cfg, _wave(req), _rate(req, cfg), window=_win(req)))


def filter_view(req: dict) -> dict:
    cfg = _safe(build_config, req)
    fc = cfg.filter.cutoff_hz
    return records(_safe(ex.filter_comparison, cfg, _rate(req, cfg), fc, window=_win(req)))


def cutoff_view(req: dict) -> dict:
    cfg = _safe(build_config, req)
    return records(_safe(ex.cutoff_sweep, cfg, _wave(req), _rate(req, cfg), window=_win(req)))


def adc_view(req: dict) -> dict:
    cfg = _safe(build_config, req)
    return records(_safe(ex.adc_sweep, cfg, _wave(req), _rate(req, cfg), window=_win(req)))


def current_view(req: dict) -> dict:
    cfg = _safe(build_config, {**req, "stages": {**(req.get("stages") or {}), "signal": "hardware",
                                                 "adc": "hardware"}})
    return records(_safe(ex.current_sweep, cfg, _wave(req), _rate(req, cfg), window=_win(req)))


def harmonic_view(req: dict) -> dict:
    cfg = _safe(build_config, req)
    wave = _wave(req)
    param = float(req.get("param", WAVES[wave][1][0]))
    return records(_safe(ex.harmonic_table, cfg, wave, param, _rate(req, cfg),
                         req.get("window", "20ms")))


def filter_response(req: dict) -> dict:
    """Gain (dB) and phase (deg) of the chosen filter over frequency."""
    cfg = _safe(build_config, req)
    f = np.geomspace(10, 100e3, 400)
    fl = cfg.filter
    h = transfer(f, fl.kind, fl.order, fl.cutoff_hz)
    return {"f_Hz": f.tolist(), "gain_dB": (20 * np.log10(np.abs(h))).tolist(),
            "phase_deg": np.degrees(np.unwrap(np.angle(h))).tolist(),
            "cutoff_Hz": fl.cutoff_hz}
