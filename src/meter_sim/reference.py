"""'True' values: the raw 640 kS/s signal, band-limited to f_band, no filter/skew/ADC."""
import numpy as np
from .config import Config
from .spectral import phasors, power_from_phasors


def reference(cfg: Config, v: np.ndarray, i: np.ndarray) -> dict:
    """v, i: per-unit arrays on the reference grid (whole mains cycles). Returns
    P, Q1, P1, PH, P0, S and per-harmonic Ph/Qh (index 0 = DC, 1..h_max)."""
    V = phasors(v, cfg.fs_ref, cfg.f0, cfg.h_max)
    I = phasors(i, cfg.fs_ref, cfg.f0, cfg.h_max)
    return power_from_phasors(V, I, cfg.include_dc)
