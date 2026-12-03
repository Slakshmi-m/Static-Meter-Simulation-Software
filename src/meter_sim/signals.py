"""Waveforms on the reference grid, per unit (fundamental peak of v and i = 1).

Convention: i lags v by the stated angle. Voltage is the load-terminal voltage.
"""
import numpy as np
from .config import Config


def time_grid(cfg: Config) -> np.ndarray:
    return np.arange(cfg.n_ref) / cfg.fs_ref


def w1(cfg: Config, phase_deg: float):
    """Sine, current lagging by phase_deg."""
    wt = 2 * np.pi * cfg.f0 * time_grid(cfg)
    return np.sin(wt), np.sin(wt - np.deg2rad(phase_deg))


def w2(cfg: Config, phase_deg: float):
    """Fundamental in phase; 5th harmonic 10 % (v) / 40 % (i), current 5th shifted by phase_deg."""
    wt = 2 * np.pi * cfg.f0 * time_grid(cfg)
    v = np.sin(wt) + cfg.w2_v5 * np.sin(5 * wt)
    i = np.sin(wt) + cfg.w2_i5 * np.sin(5 * wt - np.deg2rad(phase_deg))
    return v, i


def w3(cfg: Config, alpha_deg: float, k: float = None):
    """Phase-fired current: i = sin(wt) once wt (mod pi) passes alpha, zero before.
    Voltage = sine minus k*i (resistive line); k defaults to cfg.w3_k. The sample sitting
    exactly on the firing edge gets weight 0.5."""
    wt = 2 * np.pi * cfg.f0 * time_grid(cfg)
    k = cfg.w3_k if k is None else k
    a = np.deg2rad(alpha_deg)
    ph = np.mod(wt, np.pi)
    tol = 1e-9
    gate = np.where(ph > a + tol, 1.0, np.where(np.abs(ph - a) <= tol, 0.5, 0.0))
    if alpha_deg == 0:
        gate = np.ones_like(ph)
    i = np.sin(wt) * gate
    v = np.sin(wt) - k * i
    return v, i


WAVES = ("W1", "W2", "W3")
PARAM_NAMES = {"W1": "current lag, deg", "W2": "5th-harmonic current phase, deg", "W3": "firing angle, deg"}


def make(cfg: Config, wave: str, param: float):
    """Waveform by name; param = lag (W1), 5th-harmonic phase (W2) or firing angle (W3), degrees."""
    if wave == "W1":
        return w1(cfg, param)
    if wave == "W2":
        return w2(cfg, param)
    if wave == "W3":
        return w3(cfg, param)
    raise ValueError(f"unknown waveform {wave}; choose from {WAVES}")


def params(cfg: Config, wave: str):
    return {"W1": cfg.w1_phase_deg, "W2": cfg.w2_phase_deg, "W3": cfg.w3_alpha_deg}[wave]
