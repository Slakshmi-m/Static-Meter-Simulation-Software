"""The measurement chain: input filter -> sampling (with timing gap) -> ADC -> correction.

All signals are periodic with the mains cycle, so the filter is applied in the frequency
domain over one cycle. That gives the exact steady-state response with no start-up transient.
The result is then repeated for the 0.2 s window (10 cycles); noise (if on) is added after
repeating, so it differs from sample to sample.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal as sps

from .config import WINDOW_CYCLES, Config, FilterStage
from .signals import Signal


# ----------------------------------------------------------------------------- filters
def transfer(f_hz, kind: str, order: int, fc_hz: float) -> np.ndarray:
    """Complex frequency response of the analogue input filter."""
    f = np.asarray(f_hz, dtype=float)
    if kind == "rc":
        return 1.0 / (1.0 + 1j * f / fc_hz)
    w = 2.0 * np.pi * fc_hz
    if kind == "butterworth":
        b, a = sps.butter(order, w, btype="low", analog=True)
    elif kind == "bessel":
        # norm="mag": -3 dB at fc, so the families are compared at the same cutoff
        b, a = sps.bessel(order, w, btype="low", analog=True, norm="mag")
    else:
        raise ValueError(f"unknown filter '{kind}'; choose rc, butterworth or bessel")
    _, h = sps.freqs(b, a, worN=2.0 * np.pi * f)
    return h


def filter_signal(x: np.ndarray, grid_hz: float, kind: str, order: int, fc_hz: float):
    n = x.size
    f = np.fft.rfftfreq(n, 1.0 / grid_hz)
    return np.fft.irfft(np.fft.rfft(x) * transfer(f, kind, order, fc_hz), n)


def shift_signal(x: np.ndarray, grid_hz: float, delay_s: float) -> np.ndarray:
    """x(t + delay): exact fractional time shift of a periodic signal (advance)."""
    n = x.size
    f = np.fft.rfftfreq(n, 1.0 / grid_hz)
    return np.fft.irfft(np.fft.rfft(x) * np.exp(2j * np.pi * f * delay_s), n)


# ----------------------------------------------------------------------------- ADC
def quantise(x: np.ndarray, lo: float, hi: float, bits: int | None, noise_lsb: float,
             rng: np.random.Generator):
    """Mid-tread ADC. Returns (reconstructed value, clipped fraction). bits None = ideal."""
    if bits is None:
        return x, 0.0
    lsb = (hi - lo) / 2 ** bits
    y = x + (rng.normal(0.0, noise_lsb * lsb, x.shape) if noise_lsb > 0 else 0.0)
    code = np.round((y - lo) / lsb)
    top = 2 ** bits - 1
    clipped = float(np.mean((code < 0) | (code > top)))
    code = np.clip(code, 0, top)
    return lo + code * lsb, clipped


# ----------------------------------------------------------------------------- result
@dataclass
class Sampled:
    v: np.ndarray            # per unit, as reconstructed from the ADC codes
    i: np.ndarray
    cycles: int
    rate_hz: float
    info: dict = field(default_factory=dict)


def _correct_linear(v: np.ndarray, a: float) -> np.ndarray:
    """v at the current's instant, a = gap * rate samples ahead: linear interpolation.

    For a < 1 this is (1 - a) v[n] + a v[n+1]; a longer gap first skips whole samples.
    """
    m = int(np.floor(a))
    frac = a - m
    return (1.0 - frac) * np.roll(v, -m) + frac * np.roll(v, -m - 1)


def _correct_dft(v: np.ndarray, rate_hz: float, gap_s: float) -> np.ndarray:
    n = v.size
    f = np.fft.rfftfreq(n, 1.0 / rate_hz)
    return np.fft.irfft(np.fft.rfft(v) * np.exp(2j * np.pi * f * gap_s), n)


def run_chain(cfg: Config, sig: Signal, rate_hz: float, window: str,
              rng: np.random.Generator | None = None) -> Sampled:
    if window not in WINDOW_CYCLES:
        raise ValueError(f"unknown window '{window}'; choose one of {list(WINDOW_CYCLES)}")
    cycles = WINDOW_CYCLES[window]
    ratio = sig.grid_hz / rate_hz
    if abs(ratio - round(ratio)) > 1e-9:
        raise ValueError(f"the reference grid ({sig.grid_hz} Hz) is not a whole multiple of "
                         f"the sampling rate ({rate_hz:g} Hz)")
    step = int(round(ratio))
    rng = rng if rng is not None else np.random.default_rng(cfg.adc.seed)
    st, tm, ad, fl = cfg.signal, cfg.timing, cfg.adc, cfg.filter
    volts = st.mode == "volts"
    two = st.current_from_two_channels
    if two and not volts:
        raise ValueError("'current from two channels' needs the hardware signal stage (volts)")
    if volts and ad.bits is not None and ad.kind != "unipolar":
        raise ValueError("the hardware signal (volts around 1.65 V) needs the unipolar ADC; "
                         "take the ADC stage from the hardware profile too")

    # 1. raw channels, in per-unit (normalised) or in volts (hardware)
    if volts:
        ch1 = st.voltage_peak_v * sig.v
        ch2 = st.shunt_peak_v * sig.i + (ch1 if two else 0.0)
    else:
        ch1, ch2 = sig.v, sig.i

    # 2. input filter (same filter on both channels, optional cutoff mismatch on the second)
    fc = fl.cutoff_hz
    f1 = filter_signal(ch1, sig.grid_hz, fl.kind, fl.order, fc)
    f2 = filter_signal(ch2, sig.grid_hz, fl.kind, fl.order, fc * (1.0 + fl.mismatch))

    # 3. levels: offset and gain into ADC input units
    if volts:
        off, g1, lo, hi = st.offset_v, 1.0, 0.0, ad.vref_v
        gain1, gain2 = st.voltage_peak_v, st.shunt_peak_v
        s1 = s2 = 1.0
    else:
        off, lo, hi = 0.0, -1.0, 1.0
        if st.level_ref == "peak":
            s1 = st.level / max(np.max(np.abs(f1)), 1e-12)
            s2 = st.level / max(np.max(np.abs(f2)), 1e-12)
        elif st.level_ref == "fundamental":
            s1 = s2 = st.level
        else:
            raise ValueError("level_ref must be 'peak' or 'fundamental'")
        gain1, gain2 = s1, s2
    f1, f2 = f1 * s1 + off, f2 * s2 + off

    # 4. sampling: the second channel is sampled `gap` after the first
    gap = tm.gap_s if tm.skew_mode != "simultaneous" else 0.0
    if gap:
        f2 = shift_signal(f2, sig.grid_hz, gap)
    r1 = np.tile(f1[::step], cycles)
    r2 = np.tile(f2[::step], cycles)

    # 5. ADC
    q1, c1 = quantise(r1, lo, hi, ad.bits, ad.noise_lsb, rng)
    q2, c2 = quantise(r2, lo, hi, ad.bits, ad.noise_lsb, rng)

    # 6. back to per unit, with the voltage corrected to the current's instant if asked
    x = (q1 - off)
    t = (q2 - off)
    if tm.skew_mode == "linear":
        if gap < 0:
            raise ValueError("the timing gap cannot be negative")
        x = _correct_linear(x, gap * rate_hz)
    elif tm.skew_mode == "dft":
        x = _correct_dft(x, rate_hz, gap)
    elif tm.skew_mode not in ("simultaneous", "uncorrected"):
        raise ValueError(f"unknown skew mode '{tm.skew_mode}'")
    v_pu = x / gain1
    i_pu = ((t - x) if two else t) / gain2

    lsb = None if ad.bits is None else (hi - lo) / 2 ** ad.bits
    info = {
        "clipped_v": c1, "clipped_i": c2,
        "lsb": lsb,
        "codes_v": None if lsb is None else float(np.ptp(f1) / lsb),
        "codes_i": None if lsb is None else float(np.ptp(f2) / lsb),
        "scale_v": s1, "scale_i": s2,
    }
    return Sampled(v_pu, i_pu, cycles, rate_hz, info)
