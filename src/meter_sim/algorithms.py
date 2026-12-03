"""A1 mean(v*i); A2 fundamental only; A3 DFT harmonic sum. Inputs are per-unit sample
arrays at rate fs; the window is the first window_s seconds."""
import numpy as np
from .config import Config
from .spectral import phasors, power_from_phasors

NAN = float("nan")


def _window(cfg, v, i, fs, window_s):
    n = int(round(window_s * fs))
    return v[:n], i[:n]


def a1(cfg: Config, v, i, fs, window_s):
    v, i = _window(cfg, v, i, fs, window_s)
    return dict(P=float(np.mean(v * i)), Q1=NAN, P1=NAN, PH=NAN)


def _dft(cfg, v, i, fs, window_s, hmax):
    v, i = _window(cfg, v, i, fs, window_s)
    return power_from_phasors(phasors(v, fs, cfg.f0, hmax), phasors(i, fs, cfg.f0, hmax), cfg.include_dc)


def a2(cfg: Config, v, i, fs, window_s):
    r = _dft(cfg, v, i, fs, window_s, 1)
    return dict(P=r["P1"], Q1=r["Q1"], P1=r["P1"], PH=0.0)


def a3(cfg: Config, v, i, fs, window_s):
    r = _dft(cfg, v, i, fs, window_s, cfg.hmax_for(fs))
    return dict(P=r["P"], Q1=r["Q1"], P1=r["P1"], PH=r["PH"])


ALGORITHMS = {"A1": a1, "A2": a2, "A3": a3}
