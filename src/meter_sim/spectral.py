"""Small DFT helpers. Everything works on whole numbers of mains cycles.

For a window holding ``cycles`` mains cycles, harmonic h sits exactly in DFT bin
``cycles * h`` (bin spacing 1 / window length: 5 Hz for 0.2 s, 50 Hz for 20 ms).
"""
from __future__ import annotations

import numpy as np


def phasors(x: np.ndarray, cycles: int, max_h: int):
    """DC value and peak phasors X_1 ... X_max_h (x = Re(X e^{j h w t}))."""
    n = x.size
    spec = np.fft.rfft(x) #returns non-negative frequency terms, with the Nyquist bin (if present) as the last element
    top = min(max_h, (n // 2) // cycles)  # how many harmonics fit in the window
    bins = cycles * np.arange(1, top + 1) # indices of harmonic bins
    return spec[0].real / n, 2.0 * spec[bins] / n #normalize to peak phasors, not RMS , *2 to recover the full amplitude of the positive frequency component


def harmonic_power(v: np.ndarray, i: np.ndarray, cycles: int, max_h: int):
    """DC powers and per-harmonic P_h = 1/2 Re(V conj I), Q_h = 1/2 Im(V conj I)."""
    v0, vh = phasors(v, cycles, max_h)
    i0, ih = phasors(i, cycles, max_h)
    s = 0.5 * vh * np.conj(ih)
    return v0 * i0, s.real, s.imag


def band_rms(x: np.ndarray, cycles: int, max_h: int) -> float:
    x0, xh = phasors(x, cycles, max_h)
    return float(np.sqrt(x0 ** 2 + 0.5 * np.sum(np.abs(xh) ** 2)))
