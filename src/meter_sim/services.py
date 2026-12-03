"""Ready-made calls for a UI (Streamlit): take a plain request dict, return JSON-safe results.

Request = {"profile": "baseline", "stages": {"filter": "hardware"}, "overrides": {"adc_bits": 14}, ...extras}
  profile   default profile for every stage
  stages    per-stage profile (signal, rates, timing, adc, filter, window)
  overrides single parameters, applied last (see OVERRIDES for the allowed keys and ranges)
Bad input raises InvalidConfig (a ValueError) with a readable message.
Not-a-number values come back as None (null).
"""
import math
from dataclasses import replace
from typing import Optional

import numpy as np
import pandas as pd

from . import signals
from .chain import filter_and_shift, sample_chain, to_adc_units
from .config import Config, PROFILES, SKEW_MODES, STAGES, make_config
from .experiments import run_case, skew_modes_table, sweep_table, w1_stage_ablation
from .reference import reference


class InvalidConfig(ValueError):
    pass


# key -> (type, low, high) ; low/high None = unbounded ; exclusive_low for "greater than"
OVERRIDES = {
    "f0": (float, 0, None, True), "level_v": (float, 0, 1.2, True), "level_i": (float, 0, 1.2, True),
    "gap_s": (float, 0, 1e-3, False), "adc_bits": (int, 2, 24, False), "adc_lo": (float, None, None, False),
    "adc_hi": (float, None, None, False), "filter_fc_hz": (float, 0, None, True),
    "w3_line_R_ohm": (float, 0, None, False), "w3_v_nom_rms": (float, 0, None, True),
    "w3_i_nom_rms": (float, 0, None, False),
}
CHOICES = {"skew_mode": SKEW_MODES, "filter_kind": ("rc", "none")}
BOOLS = {"include_dc", "ideal_adc"}
LISTS = {"fs_list", "windows_s"}
PROFILE_NAMES = tuple(PROFILES)


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def _records(df: pd.DataFrame) -> list:
    return clean(df.to_dict(orient="records"))


# ---------------------------------------------------------------- configuration
def build_config(req: dict) -> Config:
    profile = req.get("profile", "baseline")
    stages = dict(req.get("stages") or {})
    for name in [profile, *stages.values()]:
        if name not in PROFILE_NAMES:
            raise InvalidConfig(f"unknown profile '{name}'; choose from {PROFILE_NAMES}")
    for s in stages:
        if s not in STAGES:
            raise InvalidConfig(f"unknown stage '{s}'; stages are {STAGES}")
    cfg = make_config(profile, **stages)
    o = {k: v for k, v in (req.get("overrides") or {}).items() if v is not None}
    fields = {}
    ideal = o.pop("ideal_adc", None)
    for k, v in o.items():
        if k in OVERRIDES:
            typ, lo, hi, excl = OVERRIDES[k]
            try:
                v = typ(v)
            except (TypeError, ValueError):
                raise InvalidConfig(f"{k}: '{v}' is not a number")
            if (lo is not None and (v <= lo if excl else v < lo)) or (hi is not None and v > hi):
                raise InvalidConfig(f"{k}: {v} is outside the allowed range ({'>' if excl else '>='} {lo}"
                                    + (f", <= {hi}" if hi is not None else "") + ")")
        elif k in CHOICES:
            if v not in CHOICES[k]:
                raise InvalidConfig(f"{k}: choose from {CHOICES[k]}")
        elif k in BOOLS:
            v = bool(v)
        elif k in LISTS:
            v = [float(a) for a in v]
        else:
            raise InvalidConfig(f"unknown override '{k}'")
        fields[k] = v
    if ideal:
        fields["adc_bits"] = None
    cfg = replace(cfg, **fields)
    validate(cfg)
    return cfg


def validate(cfg: Config) -> None:
    for fs in cfg.fs_list:
        if fs <= 0 or abs(cfg.fs_ref / fs - round(cfg.fs_ref / fs)) > 1e-9:
            raise InvalidConfig(f"sampling rate {fs:g} Hz must divide the {cfg.fs_ref:.0f} Hz reference grid")
        if fs / 2 <= cfg.f0:
            raise InvalidConfig(f"sampling rate {fs:g} Hz is below 2 x mains frequency")
    for w in cfg.windows_s:
        cycles = w * cfg.f0
        if w <= 0 or abs(cycles - round(cycles)) > 1e-6 or w > cfg.record_s + 1e-12:
            raise InvalidConfig(f"window {w} s must hold a whole number of mains cycles and be <= {cfg.record_s} s")
        for fs in cfg.fs_list:
            if abs(w * fs - round(w * fs)) > 1e-6:
                raise InvalidConfig(f"window {w} s is not a whole number of samples at {fs:g} Hz")
    if cfg.adc_hi <= cfg.adc_lo:
        raise InvalidConfig("adc_hi must be above adc_lo")
    if cfg.skew_mode == "corrected" and cfg.gap_s * max(cfg.fs_list or [1]) >= 1:
        raise InvalidConfig("gap must be shorter than one sampling period for interpolation")


def resolved(req: dict) -> dict:
    cfg = build_config(req)
    d = cfg.describe()
    d.update(skew_mode=cfg.skew_mode, gap_us=cfg.gap_s * 1e6, adc_bits=cfg.adc_bits, adc_range=[cfg.adc_lo, cfg.adc_hi],
             filter_kind=cfg.filter_kind, filter_fc_hz=cfg.filter_fc_hz, level_v=cfg.level_v, level_i=cfg.level_i,
             v_scale=cfg.v_scale, i_scale=cfg.i_scale, f0=cfg.f0, include_dc=cfg.include_dc, w3_k=cfg.w3_k)
    return clean(d)


def options() -> dict:
    cfg = make_config()
    return clean(dict(waves=list(signals.WAVES), param_names=signals.PARAM_NAMES,
                      params={w: signals.params(cfg, w) for w in signals.WAVES},
                      algorithms=["A1", "A2", "A3"], skew_modes=list(SKEW_MODES), filter_kinds=["rc", "none"],
                      fs_choices=[3200, 6400, 10000, 20000], windows_s=[0.2, 0.02], adc_bits=[8, 10, 12, 14, 16]))


# ---------------------------------------------------------------- results
def reference_values(req: dict) -> dict:
    cfg = build_config(req); wave, param = req["wave"], float(req["param"])
    v, i = signals.make(cfg, wave, param)
    r = reference(cfg, v, i)
    return clean(dict(wave=wave, param=param, P=r["P"], Q1=r["Q1"], P1=r["P1"], PH=r["PH"], P0=r["P0"], S=r["S"],
                      harmonics=list(range(len(r["Ph"]))), Ph=r["Ph"], Qh=r["Qh"]))


def waveform(req: dict) -> dict:
    cfg = build_config(req)
    v, i = signals.make(cfg, req["wave"], float(req["param"]))
    n = min(int(req.get("cycles", 2) * cfg.fs_ref / cfg.f0), len(v))
    step = max(1, n // int(req.get("max_points", 1600)))
    t = signals.time_grid(cfg)[:n:step] * 1e3
    return clean(dict(t_ms=t, v=v[:n:step], i=i[:n:step]))


def chain_samples(req: dict) -> dict:
    """First sampling instants: filtered signal, sample times, what the ADC/algorithm sees."""
    cfg = build_config(req); fs = float(req.get("fs", 10000)); n_samples = int(req.get("n_samples", 12))
    v, i = signals.make(cfg, req["wave"], float(req["param"]))
    vs, is_ = sample_chain(cfg, v, i, fs)
    n_samples = min(n_samples, len(vs))
    t_s = np.arange(n_samples) / fs * 1e3
    gap = 0.0 if cfg.skew_mode == "simultaneous" else cfg.gap_s * 1e3
    d = cfg.decim(fs)
    n_ref = int(n_samples / fs * cfg.fs_ref) + d
    vx, _ = to_adc_units(cfg, v, i)
    vf = (filter_and_shift(cfg, vx, 0.0)[:n_ref] - cfg.adc_mid) / cfg.v_scale
    return clean(dict(
        fs=fs, skew_mode=cfg.skew_mode, interpolation_weight=cfg.gap_s * fs if cfg.skew_mode == "corrected" else 0.0,
        t_ref_ms=signals.time_grid(cfg)[:n_ref] * 1e3, v_ref=v[:n_ref], i_ref=i[:n_ref], v_filtered=vf,
        t_sample_ms=t_s, t_current_ms=t_s + gap, v_sampled=vs[:n_samples], i_sampled=is_[:n_samples]))


def case(req: dict) -> dict:
    cfg = build_config(req)
    rows = run_case(cfg, req["wave"], float(req["param"]), float(req.get("fs", 10000)), float(req.get("window_s", 0.2)))
    return clean(dict(wave=req["wave"], param=float(req["param"]), results=rows))


def _summary(df: pd.DataFrame) -> pd.DataFrame:
    s = df.dropna(subset=["reading"]).copy()
    s["abs_err_pct"] = s["err_pct"].abs(); s["abs_err_S_pct"] = s["err_S_pct"].abs()
    g = s.groupby(["quantity", "algorithm", "window_s", "fs"])[["abs_err_pct", "abs_err_S_pct"]].max().reset_index()
    return g.rename(columns={"abs_err_pct": "max_abs_err_pct", "abs_err_S_pct": "max_abs_err_S_pct"})


def sweep(req: dict) -> dict:
    cfg = build_config(req); wave = req.get("wave", "W1")
    fs_list, windows = req.get("fs_list"), req.get("windows_s")
    df = sweep_table(cfg, wave, fs_list, windows, req.get("algorithms"))
    return dict(wave=wave, param_name=signals.PARAM_NAMES[wave], rows=_records(df), summary=_records(_summary(df)))


def ablation(req: dict) -> dict:
    cfg = build_config(req)
    t = w1_stage_ablation(cfg, req.get("algorithm", "A3"), float(req.get("window_s", 0.2)))
    return clean(dict(stages=list(t.index), fs=[float(c) for c in t.columns], values=t.values.tolist()))


def skew_modes(req: dict) -> dict:
    cfg = build_config(req); fs = float(req.get("fs", 10000))
    return dict(fs=fs, rows=_records(skew_modes_table(cfg, fs, req.get("algorithm", "A3"), float(req.get("window_s", 0.2)))))


def compare(req: dict) -> dict:
    """req = {"wave": "W1", "configs": {"name": <config request>, ...}}"""
    wave = req.get("wave", "W1")
    out = {name: _records(_summary(sweep_table(build_config(c), wave))) for name, c in req["configs"].items()}
    return dict(wave=wave, summaries=out)
