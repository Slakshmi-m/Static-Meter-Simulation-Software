"""Runs: waveform x rate x window x algorithm -> long table of readings and errors."""
import pandas as pd
from .config import Config
from . import signals
from .reference import reference
from .chain import sample_chain
from .algorithms import ALGORITHMS
from .metrics import err_pct, err_S_pct


def w1_table(cfg: Config) -> pd.DataFrame:
    rows = []
    for phi in cfg.w1_phase_deg:
        v, i = signals.w1(cfg, phi)
        ref = reference(cfg, v, i)
        for fs in cfg.fs_list:
            vs, is_ = sample_chain(cfg, v, i, fs)
            for win in cfg.windows_s:
                for name, fn in ALGORITHMS.items():
                    r = fn(cfg, vs, is_, fs, win)
                    for q in ("P", "Q1"):
                        rows.append(dict(
                            phase_deg=phi, fs=fs, window_s=win, algorithm=name, quantity=q,
                            true=ref[q], reading=r[q], S=ref["S"],
                            err_pct=err_pct(cfg, r[q], ref[q], ref["S"]),
                            err_S_pct=err_S_pct(r[q], ref[q], ref["S"])))
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Worst case over the phase sweep: max |err| % of reading and % of S."""
    d = df.dropna(subset=["reading"]).copy()
    d["abs_err_pct"] = d["err_pct"].abs()
    d["abs_err_S_pct"] = d["err_S_pct"].abs()
    g = d.groupby(["quantity", "algorithm", "window_s", "fs"])
    return g[["abs_err_pct", "abs_err_S_pct"]].max().rename(
        columns={"abs_err_pct": "max_abs_err_%", "abs_err_S_pct": "max_abs_err_%S"}).reset_index()


def w1_stage_ablation(cfg: Config, algorithm="A3", window_s=0.2) -> pd.DataFrame:
    """Max |P error| as % of S over the phase sweep, switching the stages of cfg on one by
    one (filter -> gap, uncorrected -> gap, corrected -> ADC)."""
    from dataclasses import replace
    stages = [("ideal", dict(filter_kind="none", skew_mode="simultaneous", adc_bits=None)),
              ("+ filter", dict(skew_mode="simultaneous", adc_bits=None)),
              ("+ gap, uncorrected", dict(skew_mode="uncorrected", adc_bits=None)),
              ("+ gap, corrected", dict(skew_mode="corrected", adc_bits=None)),
              ("+ ADC (full chain)", dict(skew_mode="corrected"))]
    rows = []
    for label, sw in stages:
        c = replace(cfg, **sw)
        for fs in cfg.fs_list:
            worst = 0.0
            for phi in cfg.w1_phase_deg:
                v, i = signals.w1(c, phi); ref = reference(c, v, i)
                vs, is_ = sample_chain(c, v, i, fs)
                r = ALGORITHMS[algorithm](c, vs, is_, fs, window_s)
                worst = max(worst, abs(err_S_pct(r["P"], ref["P"], ref["S"])))
            rows.append(dict(stage=label, fs=fs, max_abs_P_err_pctS=worst))
    return pd.DataFrame(rows).pivot(index="stage", columns="fs", values="max_abs_P_err_pctS").loc[[s for s, _ in stages]]


def skew_modes_table(cfg: Config, fs: float = 10000.0, algorithm="A3", window_s=0.2) -> pd.DataFrame:
    """P error (% of reading) vs current lag for the three skew modes."""
    from dataclasses import replace
    rows = []
    for mode in ("simultaneous", "uncorrected", "corrected"):
        c = replace(cfg, skew_mode=mode)
        for phi in cfg.w1_phase_deg:
            v, i = signals.w1(c, phi); ref = reference(c, v, i)
            vs, is_ = sample_chain(c, v, i, fs)
            r = ALGORITHMS[algorithm](c, vs, is_, fs, window_s)
            rows.append(dict(mode=mode, phase_deg=phi, err_pct=err_pct(c, r["P"], ref["P"], ref["S"]),
                             err_S_pct=err_S_pct(r["P"], ref["P"], ref["S"])))
    return pd.DataFrame(rows)


def compare_profiles(cfgs: dict) -> pd.DataFrame:
    """Worst-case W1 summary for several named configs (e.g. baseline vs hardware)."""
    out = []
    for name, c in cfgs.items():
        s = summary(w1_table(c)); s.insert(0, "config", name); out.append(s)
    return pd.concat(out, ignore_index=True)


def run_case(cfg: Config, wave: str, param: float, fs: float, window_s: float, algorithms=None) -> list:
    """One waveform point through the chain: readings and errors for P and Q1, per algorithm."""
    v, i = signals.make(cfg, wave, param)
    ref = reference(cfg, v, i)
    vs, is_ = sample_chain(cfg, v, i, fs)
    out = []
    for name in (algorithms or ALGORITHMS):
        r = ALGORITHMS[name](cfg, vs, is_, fs, window_s)
        for q in ("P", "Q1"):
            out.append(dict(wave=wave, param=param, fs=fs, window_s=window_s, algorithm=name, quantity=q,
                            true=ref[q], reading=r[q], S=ref["S"],
                            err_pct=err_pct(cfg, r[q], ref[q], ref["S"]),
                            err_S_pct=err_S_pct(r[q], ref[q], ref["S"])))
    return out


def sweep_table(cfg: Config, wave: str, fs_list=None, windows_s=None, algorithms=None) -> pd.DataFrame:
    """Any waveform over its parameter sweep (W1 lag, W2 harmonic phase, W3 firing angle)."""
    rows = []
    for p in signals.params(cfg, wave):
        v, i = signals.make(cfg, wave, p)
        ref = reference(cfg, v, i)
        for fs in (fs_list or cfg.fs_list):
            vs, is_ = sample_chain(cfg, v, i, fs)
            for win in (windows_s or cfg.windows_s):
                for name in (algorithms or ALGORITHMS):
                    r = ALGORITHMS[name](cfg, vs, is_, fs, win)
                    for q in ("P", "Q1"):
                        rows.append(dict(wave=wave, param=p, fs=fs, window_s=win, algorithm=name, quantity=q,
                                         true=ref[q], reading=r[q], S=ref["S"],
                                         err_pct=err_pct(cfg, r[q], ref[q], ref["S"]),
                                         err_S_pct=err_S_pct(r[q], ref[q], ref["S"])))
    return pd.DataFrame(rows)
