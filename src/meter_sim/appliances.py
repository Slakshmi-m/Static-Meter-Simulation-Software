"""Recorded household appliances from the PANDA database (TU Dresden), used as waveform W5.

PANDA ("equiPment hArmoNic DAtabase") is a web platform for exchanging harmonic emission
measurements of single-phase household equipment. Each test point is a text file
(format TUDHDB_TXT_v01) holding the measured voltage and current samples, plus harmonic tables.
The five test points used here each hold exactly 2 mains cycles (40 ms) at 50 Hz.

What this module does to a recording, in order:
  1. cut it into whole mains cycles and average them (synchronous average, which also lowers the
     measurement noise that is not locked to the mains),
  2. resample that one cycle onto the reference grid (Fourier resampling, exact for a periodic
     signal),
  3. scale to per unit: the fundamental peak of voltage and of current becomes 1, as for W1 to W4.
     Every device therefore loads the meter at its own rated current.

The recordings carry the measuring instrument's own noise and quantisation. We treat the samples
as the true signal (the true power is computed from the same samples).

Files go in ``data/panda`` (or the folder named in the environment variable MSTS_PANDA_DIR).
Check the database's terms of use before publishing the files.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

# TP-ID -> (Unique_ID in the file, short name). The TP-ID is the PANDA test-point number.
DEVICES = {
    3072: ("CCH-001", "CFL 15 W"),
    3453: ("LGB-003", "LED 7 W (dimmable)"),
    4195: ("NDE-046", "Desktop PC supply"),
    3824: ("NDE-006", "Smartphone charger"),
    5877: ("DD-GB8882", "EV charging 16 A"),
}
_BY_UNIQUE_ID = {uid: tp for tp, (uid, _) in DEVICES.items()}


def data_dir() -> Path:
    env = os.environ.get("MSTS_PANDA_DIR")
    return Path(env) if env else Path(__file__).resolve().parents[2] / "data" / "panda"


def _header_and_arrays(path: Path) -> dict:
    d = {}
    with open(path, errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if "=" in line and not line.startswith("["):
                k, v = line.split("=", 1)
                d[k.strip()] = v.strip().rstrip(";")
    return d


def _table(text: str) -> dict[int, tuple[float, float]]:
    """'1,0.07,29.9/2,0,0/...' -> {h: (rms magnitude, phase in degrees)}"""
    out = {}
    for item in text.split("/"):
        p = item.split(",")
        if len(p) == 3:
            out[int(p[0])] = (float(p[1]), float(p[2]))
    return out


def parse_panda(path) -> dict:
    """Read one PANDA text file. Returns meta, sampling rate, v (V), i (A) and the harmonic tables."""
    d = _header_and_arrays(Path(path))
    return {
        "unique_id": d.get("Unique_ID", ""), "description": d.get("Description", ""),
        "rated_power_w": d.get("Rated_Power", ""), "supply_source": d.get("Supply_Source", ""),
        "fs": float(d["Sampling_Rate"]),
        "v": np.array(d["Voltage_Data"].split(","), dtype=float),
        "i": np.array(d["Current_Data"].split(","), dtype=float),
        "i_harmonics": _table(d.get("Current_Harmonics", "")),
        "v_harmonics": _table(d.get("Voltage_Harmonics", "")),
    }


@lru_cache(maxsize=1)
def _find_files() -> dict[int, Path]:
    found = {}
    folder = data_dir()
    if not folder.is_dir():
        return found
    for f in sorted(folder.glob("*.txt")):
        try:
            uid = _header_and_arrays(f).get("Unique_ID", "")
        except Exception:
            continue
        if uid in _BY_UNIQUE_ID:
            found[_BY_UNIQUE_ID[uid]] = f
    return found


def available() -> tuple[int, ...]:
    """TP-IDs whose file is present, in the order of DEVICES."""
    f = _find_files()
    return tuple(tp for tp in DEVICES if tp in f)


def name(tp_id: int) -> str:
    return f"TP{int(tp_id)} {DEVICES[int(tp_id)][1]}"


def _fourier_resample(x: np.ndarray, n_new: int) -> np.ndarray:
    n = x.size
    spec = np.fft.rfft(x) / n
    out = np.zeros(n_new // 2 + 1, dtype=complex)
    m = min(spec.size, out.size)
    out[:m] = spec[:m]
    if n_new < n:                       # the target Nyquist bin keeps only its real part
        out[-1] = out[-1].real
    return np.fft.irfft(out * n_new, n_new)


@lru_cache(maxsize=32)
def one_cycle(tp_id: int, grid_hz: int, mains_hz: float = 50.0):
    """One synchronously averaged mains cycle of the device on the reference grid, per unit.

    Returns (v, i) with the fundamental peak of each equal to 1, and the original fundamental
    peaks (V, A) as a tuple.
    """
    files = _find_files()
    tp_id = int(tp_id)
    if tp_id not in files:
        raise FileNotFoundError(
            f"No PANDA file for test point {tp_id} in {data_dir()}. "
            f"Put the downloaded .txt file there (see data/panda/README.md).")
    rec = parse_panda(files[tp_id])
    npc = rec["fs"] / mains_hz
    if abs(npc - round(npc)) > 1e-9:
        raise ValueError(f"{rec['fs']} Hz is not a whole number of samples per {mains_hz} Hz cycle")
    npc = int(round(npc))
    cycles = rec["v"].size // npc
    if cycles < 1:
        raise ValueError("recording shorter than one mains cycle")
    cut = cycles * npc
    v = rec["v"][:cut].reshape(cycles, npc).mean(axis=0)
    i = rec["i"][:cut].reshape(cycles, npc).mean(axis=0)
    n_grid = grid_hz / mains_hz
    if abs(n_grid - round(n_grid)) > 1e-9:
        raise ValueError(f"reference grid {grid_hz} Hz does not hold a whole number of cycles")
    n_grid = int(round(n_grid))
    v, i = _fourier_resample(v, n_grid), _fourier_resample(i, n_grid)
    v1 = 2 * abs(np.fft.rfft(v)[1]) / n_grid
    i1 = 2 * abs(np.fft.rfft(i)[1]) / n_grid
    return v / v1, i / i1, (float(v1), float(i1))
