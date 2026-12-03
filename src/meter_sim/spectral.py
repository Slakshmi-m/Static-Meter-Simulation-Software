"""Harmonic phasors and power from a window of samples (shared by reference and A3)."""
import numpy as np


def phasors(x: np.ndarray, fs: float, f0: float, hmax: int) -> np.ndarray:
    """Peak (cosine-referenced) phasors for h = 0..hmax; index 0 is the DC value.
    The window must hold an integer number of mains cycles."""
    n = len(x)
    cycles = n * f0 / fs
    if abs(cycles - round(cycles)) > 1e-6:
        raise ValueError("window is not an integer number of cycles")
    c = int(round(cycles))
    X = np.fft.rfft(x) / n
    idx = np.arange(hmax + 1) * c
    out = X[idx].astype(complex)
    out[1:] *= 2.0
    out[0] = out[0].real
    return out


def power_from_phasors(V: np.ndarray, I: np.ndarray, include_dc: bool = True) -> dict:
    """Per-harmonic P_h = 0.5 Re(V conj I), Q_h = 0.5 Im(V conj I) (positive = current lags)."""
    Ph = 0.5 * np.real(V * np.conj(I))
    Qh = 0.5 * np.imag(V * np.conj(I))
    P0 = float(np.real(V[0] * I[0])) if include_dc else 0.0
    P1 = float(Ph[1])
    PH = float(Ph[2:].sum())
    vrms2 = V[0].real ** 2 + 0.5 * np.sum(np.abs(V[1:]) ** 2)
    irms2 = I[0].real ** 2 + 0.5 * np.sum(np.abs(I[1:]) ** 2)
    return dict(P0=P0, P1=P1, PH=PH, P=P0 + P1 + PH, Q1=float(Qh[1]),
                S=float(np.sqrt(vrms2 * irms2)), Ph=Ph, Qh=Qh)
