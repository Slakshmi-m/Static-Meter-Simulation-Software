"""Sampling chain: per-unit signals -> ADC units -> input filter -> sampling (skew mode)
-> ADC model -> (optional) voltage interpolation -> per-unit samples at the current's instants.

skew modes: simultaneous (no gap) | corrected (gap + linear interpolation of v) | uncorrected (gap only)
"""
import numpy as np
from .config import Config, SKEW_MODES


def to_adc_units(cfg: Config, v_pu, i_pu):
    return cfg.adc_mid + cfg.v_scale * v_pu, cfg.adc_mid + cfg.i_scale * i_pu


def filter_response(cfg: Config, f: np.ndarray) -> np.ndarray:
    kind = cfg.filter_kind
    if kind == "none":
        return np.ones_like(f, dtype=complex)
    if kind == "rc":
        return 1.0 / (1.0 + 1j * f / cfg.filter_fc_hz)
    raise NotImplementedError(f"filter '{kind}' is planned for step 5")


def filter_and_shift(cfg: Config, x: np.ndarray, shift_s: float = 0.0) -> np.ndarray:
    """Steady-state filter (periodic record, exact in the frequency domain) and an advance
    by shift_s (value returned at t + shift_s). Gives the 30 us gap exactly although it is
    not a whole number of reference samples (19.2)."""
    n = len(x)
    f = np.fft.rfftfreq(n, 1.0 / cfg.fs_ref)
    H = filter_response(cfg, f)
    if shift_s:
        H = H * np.exp(1j * 2 * np.pi * f * shift_s)
    return np.fft.irfft(np.fft.rfft(x) * H, n)


def adc(cfg: Config, x: np.ndarray) -> np.ndarray:
    """Generic ADC: range adc_lo..adc_hi, adc_bits (None = ideal), clipped. Returns the
    value of the output code in ADC units."""
    if cfg.adc_bits is None:
        return x
    levels = 2 ** cfg.adc_bits
    q = (cfg.adc_hi - cfg.adc_lo) / levels
    u = (x - cfg.adc_lo) / q
    code = np.clip(np.round(u) if cfg.adc_round else np.floor(u), 0, levels - 1)
    return cfg.adc_lo + code * q


def interp_weight(cfg: Config, fs: float) -> float:
    return cfg.gap_s * fs


def sample_chain(cfg: Config, v_pu, i_pu, fs: float):
    """Returns (v, i) per unit, offset removed, one value per sampling instant
    (length record_s * fs). In 'corrected' mode v is the interpolated voltage at the
    current's instant; in 'uncorrected' mode it is the raw voltage 30 us earlier."""
    if cfg.skew_mode not in SKEW_MODES:
        raise ValueError(f"skew_mode must be one of {SKEW_MODES}")
    d = cfg.decim(fs)
    v_x, i_x = to_adc_units(cfg, np.asarray(v_pu), np.asarray(i_pu))
    gap = 0.0 if cfg.skew_mode == "simultaneous" else cfg.gap_s
    v_s = adc(cfg, filter_and_shift(cfg, v_x, 0.0)[::d])
    i_s = adc(cfg, filter_and_shift(cfg, i_x, gap)[::d])
    if cfg.skew_mode == "corrected":
        a = interp_weight(cfg, fs)
        v_s = v_s + a * (np.roll(v_s, -1) - v_s)     # record is periodic, wrap is valid
    if cfg.remove_offset == "mean":
        v_off, i_off = v_s.mean(), i_s.mean()
    else:
        v_off = i_off = cfg.adc_mid
    return (v_s - v_off) / cfg.v_scale, (i_s - i_off) / cfg.i_scale
