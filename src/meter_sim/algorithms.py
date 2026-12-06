"""The three power algorithms.

A1  P = mean(v * i)                                  total active power, no harmonic split
A2  fundamental only: DFT bin of 50 Hz               P1, Q1
A3  sum of per-harmonic powers (plus DC)             P, P1, Q1, P_H, per-harmonic P_h, Q_h
"""
from __future__ import annotations

import numpy as np

from .config import highest_harmonic_below_nyquist
from .spectral import harmonic_power


def a1(v: np.ndarray, i: np.ndarray) -> dict:
    return {"P": float(np.mean(v * i))}


def a2(v: np.ndarray, i: np.ndarray, cycles: int) -> dict:
    _, ph, qh = harmonic_power(v, i, cycles, 1)
    return {"P1": float(ph[0]), "Q1": float(qh[0])}


def a3(v: np.ndarray, i: np.ndarray, cycles: int, rate_hz: float, mains_hz: float = 50.0,
       band_hz: float = 3150.0) -> dict:
    """Harmonics up to the band limit, but only those below Nyquist."""
    max_h = min(int(band_hz // mains_hz), highest_harmonic_below_nyquist(rate_hz, mains_hz))
    p_dc, ph, qh = harmonic_power(v, i, cycles, max_h)
    return {"P": float(p_dc + ph.sum()), "P1": float(ph[0]), "Q1": float(qh[0]),
            "P_H": float(p_dc + ph[1:].sum()), "Ph": ph, "Qh": qh, "max_h": max_h}
