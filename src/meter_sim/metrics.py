"""Error = (reading - true)/true x 100, plus error as a share of apparent power S."""
import numpy as np
from .config import Config


def err_pct(cfg: Config, reading, true, S):
    if not np.isfinite(reading) or abs(true) < cfg.near_zero_rel_S * S:
        return float("nan")
    return (reading - true) / true * 100.0


def err_S_pct(reading, true, S):
    return (reading - true) / S * 100.0 if np.isfinite(reading) else float("nan")
