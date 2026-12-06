"""True ("reference") values, computed on the fine reference grid and band-limited.

The true value is the power carried by the harmonics up to ``band_hz`` (3.15 kHz = 63rd
harmonic). Our meters only claim to measure that band, so power above it is not "true".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .signals import Signal
from .spectral import band_rms, harmonic_power


@dataclass(frozen=True)
class Reference:
    P: float          # total active power in the band (DC + harmonics)
    P1: float         # fundamental active power
    Q1: float         # fundamental reactive power
    P_H: float        # harmonic active power (P - P1 - DC part)
    P_dc: float
    S: float          # apparent power Vrms * Irms in the band
    Ph: np.ndarray    # P_h, h = 1 ...
    Qh: np.ndarray
    max_h: int

    def band(self, band_hz: float, mains_hz: float = 50.0):
        h = int(band_hz // mains_hz)
        return float(self.P_dc + self.Ph[:h].sum())


def reference(sig: Signal, band_hz: float = 3150.0) -> Reference:
    max_h = int(band_hz // sig.mains_hz)
    p_dc, ph, qh = harmonic_power(sig.v, sig.i, 1, max_h)
    s = band_rms(sig.v, 1, max_h) * band_rms(sig.i, 1, max_h)
    return Reference(P=float(p_dc + ph.sum()), P1=float(ph[0]), Q1=float(qh[0]),
                     P_H=float(ph[1:].sum() + p_dc), P_dc=float(p_dc), S=float(s),
                     Ph=ph, Qh=qh, max_h=max_h)
