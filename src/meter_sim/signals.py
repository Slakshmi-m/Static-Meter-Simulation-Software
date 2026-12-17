"""Test waveforms, per unit (fundamental peak of voltage and current = 1), one 50 Hz cycle
on the reference grid.

W1  sine voltage, sine current lagging by a phase angle (phase sweep).
W2  5th harmonic: v = sin + 0.1 sin(5wt), i = sin(wt - lag) + 0.4 sin(5wt - theta).
W3  phase-fired current: the current is a sine that only flows once (wt mod pi) passes the
    firing angle. A resistive line impedance makes the voltage distort, so the current
    harmonics carry active power (method of Quijano Cetina et al. 2021, Energies 14(2), 390).
W4  half-wave rectified current (conducts on the positive half-wave only, so it has a DC
    part and even harmonics), same 0.1 ohm line impedance as W3. The sweep is the phase
    shift of the conduction window.
W5  recorded household appliances from the PANDA database (TU Dresden): measured voltage and
    current of one device, one synchronously averaged mains cycle, per unit (see appliances.py).
    The sweep value is the PANDA test-point number.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import appliances
from .config import MAINS_HZ

# Placeholders (assumptions, not measured): 230 V rms and 10 A rms, 0.1 ohm line impedance
LINE_OHM = 0.1
LINE_VOLT_RMS = 230.0
LINE_CURRENT_RMS = 10.0
LINE_RATIO = LINE_OHM * LINE_CURRENT_RMS / LINE_VOLT_RMS   # R * Ipk / Vpk = 0.00435

W1_ANGLES = tuple(range(15, 361, 15))      # 15 ... 360, as in the reference paper
W2_ANGLES = tuple(range(0, 360, 15))
W3_ANGLES = (0, 30, 45, 60, 90, 120)
W4_SHIFTS = (0, 30, 60, 90)
W5_DEVICES = appliances.available()            # test points whose file is present


@dataclass(frozen=True)
class Signal:
    v: np.ndarray
    i: np.ndarray
    grid_hz: int
    mains_hz: float
    name: str
    param: float

    @property
    def n(self) -> int:
        return self.v.size

    @property
    def t(self) -> np.ndarray:
        return np.arange(self.n) / self.grid_hz


def _theta(grid_hz: int, mains_hz: float) -> np.ndarray:
    n = grid_hz / mains_hz
    if abs(n - round(n)) > 1e-9:
        raise ValueError(f"reference grid {grid_hz} Hz does not hold a whole number of "
                         f"{mains_hz} Hz cycles")
    n = int(round(n))
    return 2.0 * np.pi * np.arange(n) / n


def w1(grid_hz: int, lag_deg: float, mains_hz: float = MAINS_HZ) -> Signal:
    th = _theta(grid_hz, mains_hz)
    lag = np.radians(lag_deg)
    return Signal(np.sin(th), np.sin(th - lag), grid_hz, mains_hz, "W1", lag_deg)


def w2(grid_hz: int, h5_deg: float, lag_deg: float = 0.0, h5_v: float = 0.10,
       h5_i: float = 0.40, mains_hz: float = MAINS_HZ) -> Signal:
    th = _theta(grid_hz, mains_hz)
    v = np.sin(th) + h5_v * np.sin(5 * th)
    i = np.sin(th - np.radians(lag_deg)) + h5_i * np.sin(5 * th - np.radians(h5_deg))
    return Signal(v, i, grid_hz, mains_hz, "W2", h5_deg)


def w3(grid_hz: int, firing_deg: float, line_ratio: float = LINE_RATIO,
       mains_hz: float = MAINS_HZ) -> Signal:
    th = _theta(grid_hz, mains_hz)
    conducting = np.mod(th, np.pi) >= np.radians(firing_deg) - 1e-12
    i = np.sin(th) * conducting
    v = np.sin(th) - line_ratio * i
    return Signal(v, i, grid_hz, mains_hz, "W3", firing_deg)


def w4(grid_hz: int, shift_deg: float, line_ratio: float = LINE_RATIO,
       mains_hz: float = MAINS_HZ) -> Signal:
    th = _theta(grid_hz, mains_hz)
    i = np.maximum(0.0, np.sin(th - np.radians(shift_deg)))
    v = np.sin(th) - line_ratio * i
    return Signal(v, i, grid_hz, mains_hz, "W4", shift_deg)


def w5(grid_hz: int, tp_id: float, mains_hz: float = MAINS_HZ) -> Signal:
    v, i, _ = appliances.one_cycle(int(tp_id), int(grid_hz), float(mains_hz))
    return Signal(v.copy(), i.copy(), grid_hz, mains_hz, "W5", int(tp_id))


WAVES = {"W1": (w1, W1_ANGLES, "phase lag (deg)"),
         "W2": (w2, W2_ANGLES, "5th harmonic current phase (deg)"),
         "W3": (w3, W3_ANGLES, "firing angle (deg)"),
         "W4": (w4, W4_SHIFTS, "conduction shift (deg)"),
         }
if W5_DEVICES:                       # W5 needs the PANDA files in data/panda
    WAVES["W5"] = (w5, W5_DEVICES, "recorded appliance (PANDA test point)")


def make_signal(wave: str, param: float, grid_hz: int, **kw) -> Signal:
    if wave not in WAVES:
        raise ValueError(f"unknown waveform '{wave}'; choose one of {list(WAVES)}")
    return WAVES[wave][0](grid_hz, param, **kw)
