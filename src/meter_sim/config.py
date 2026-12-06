"""All parameters of the simulation, in one place.

Two profiles exist:

* ``baseline``  - our own choices, taken from research papers.
* ``hardware``  - the values given by the hardware team (kept as a comparison option).

The chain has six stages. Every stage can be taken from either profile on its own, e.g.
``make_config("baseline", filter="hardware")`` is the baseline with the board's RC filter.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

STAGES = ("signal", "sampling", "timing", "adc", "filter", "window")
PROFILES = ("baseline", "hardware")

MAINS_HZ = 50.0
BAND_HZ = 3150.0          # 63rd harmonic of 50 Hz
BANDS_HZ = (2000.0, 2500.0, 3150.0)  # nested reporting bands
MIN_GRID_HZ = 640_000     # the reference grid is never coarser than this


# ----------------------------------------------------------------------------- stages
@dataclass(frozen=True)
class SignalStage:
    """How the per-unit waveforms are turned into what the ADC sees.

    mode "normalised": no volts. Each channel is scaled so that its highest peak (level_ref
        "peak") or its fundamental peak (level_ref "fundamental") equals ``level`` of the
        half range. Bipolar, no offset.
    mode "volts": fixed analogue levels (hardware): voltage peak, current through a shunt,
        both around an offset.
    """
    mode: str = "normalised"
    level: float = 0.8
    level_ref: str = "peak"
    # volts mode
    voltage_peak_v: float = 1.4        # 2.8 Vpp
    offset_v: float = 1.65
    shunt_ohm: float = 97.0
    current_rms_a: float = 3.4e-3      # rms of the fundamental
    current_from_two_channels: bool = False  # I = (T - X) / Rs from two filtered channels

    @property
    def shunt_peak_v(self) -> float:
        return self.current_rms_a * math.sqrt(2.0) * self.shunt_ohm


@dataclass(frozen=True)
class SamplingStage:
    rates_hz: tuple = (3200, 6400, 10000, 20000)


@dataclass(frozen=True)
class TimingStage:
    """Voltage is sampled at t_n, current at t_n + gap_s.

    skew_mode: "simultaneous" (no gap), "uncorrected" (gap, no correction),
               "linear" (voltage linearly interpolated to the current instant),
               "dft" (voltage shifted exactly by rotating each harmonic).
    """
    skew_mode: str = "simultaneous"
    gap_s: float = 0.0


@dataclass(frozen=True)
class AdcStage:
    bits: int | None = None       # None = ideal (no amplitude rounding)
    kind: str = "bipolar"         # "bipolar": -1..+1 ; "unipolar": 0..vref_v
    vref_v: float = 3.3
    noise_lsb: float = 0.0        # rms noise added before rounding, in LSB
    seed: int = 1


@dataclass(frozen=True)
class FilterStage:
    kind: str = "rc"              # "rc", "butterworth", "bessel"
    order: int = 1                # rc is always first order
    fc_hz: float = 3150.0
    r_ohm: float | None = None    # if both are given, fc_hz = 1 / (2 pi R C)
    c_f: float | None = None
    mismatch: float = 0.0         # current-channel cutoff = fc * (1 + mismatch)

    @property
    def cutoff_hz(self) -> float:
        if self.r_ohm and self.c_f:
            return 1.0 / (2.0 * math.pi * self.r_ohm * self.c_f)
        return self.fc_hz


@dataclass(frozen=True)
class WindowStage:
    windows: tuple = ("0.2s", "20ms")


WINDOW_CYCLES = {"20ms": 1, "0.2s": 10}


@dataclass(frozen=True)
class Config:
    signal: SignalStage = field(default_factory=SignalStage)
    sampling: SamplingStage = field(default_factory=SamplingStage)
    timing: TimingStage = field(default_factory=TimingStage)
    adc: AdcStage = field(default_factory=AdcStage)
    filter: FilterStage = field(default_factory=FilterStage)
    window: WindowStage = field(default_factory=WindowStage)
    sources: dict = field(default_factory=dict)   # which profile each stage came from
    mains_hz: float = MAINS_HZ
    band_hz: float = BAND_HZ


# ----------------------------------------------------------------------------- profiles
def _baseline(stage: str):
    return {
        "signal": SignalStage(),
        "sampling": SamplingStage(),
        "timing": TimingStage(),
        "adc": AdcStage(),
        "filter": FilterStage(kind="rc", order=1, fc_hz=3150.0),
        "window": WindowStage(),
    }[stage]


def _hardware(stage: str):
    return {
        # 2.8 Vpp around 1.65 V; current through a 97 ohm shunt, 3.4 mA rms
        "signal": SignalStage(mode="volts"),
        # 384 kS/s (240 MHz / 625). Replaces the earlier 10 and 6.4 kS/s.
        "sampling": SamplingStage(rates_hz=(384000,)),
        # two ADCs triggered together; the 17 ns offset is a separate sensitivity case
        "timing": TimingStage(skew_mode="simultaneous", gap_s=0.0),
        "adc": AdcStage(bits=12, kind="unipolar", vref_v=3.3),
        # PCB: 1 kohm and 6.8 nF (cutoff about 23.4 kHz)
        "filter": FilterStage(kind="rc", order=1, r_ohm=1000.0, c_f=6.8e-9),
        "window": WindowStage(windows=("20ms",)),
    }[stage]


HARDWARE_BREADBOARD_FILTER = FilterStage(kind="rc", order=1, r_ohm=1000.0, c_f=100e-9)
HARDWARE_OFFSET_S = 17e-9      # offset between the two ADCs (negligible)
LEGACY_GAP_S = 30e-6           # earlier answer; now only a sensitivity study


def make_config(base: str = "baseline", **stage_profiles: str) -> Config:
    """Build a Config. ``base`` gives every stage; keywords override single stages.

    >>> make_config("baseline", filter="hardware").sources["filter"]
    'hardware'
    """
    if base not in PROFILES:
        raise ValueError(f"unknown profile '{base}'; choose one of {PROFILES}")
    sources = {s: base for s in STAGES}
    for stage, prof in stage_profiles.items():
        if stage not in STAGES:
            raise ValueError(f"unknown stage '{stage}'; choose one of {STAGES}")
        if prof not in PROFILES:
            raise ValueError(f"unknown profile '{prof}' for stage '{stage}'")
        sources[stage] = prof
    parts = {s: (_baseline(s) if sources[s] == "baseline" else _hardware(s)) for s in STAGES}
    return Config(sources=sources, **parts)


def with_stage(cfg: Config, stage: str, **changes) -> Config:
    """Return a copy of cfg where one stage has some fields changed (fine tuning)."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage '{stage}'")
    return replace(cfg, **{stage: replace(getattr(cfg, stage), **changes)})


# ----------------------------------------------------------------------------- grid
def reference_grid_hz(rates_hz) -> int:
    """Smallest grid (Hz) that every rate divides, and that is at least 640 kS/s.

    For 3.2, 6.4, 10, 20 kS/s this is 640 kS/s; with 384 kS/s added it is 1,920 kS/s.
    """
    g = MIN_GRID_HZ
    for r in rates_hz:
        r = int(round(r))
        g = g * r // math.gcd(g, r)
    return g


def samples_per_cycle(rate_hz: float, mains_hz: float = MAINS_HZ) -> float:
    return rate_hz / mains_hz


def highest_harmonic_below_nyquist(rate_hz: float, mains_hz: float = MAINS_HZ) -> int:
    """Largest h with h * mains < rate / 2 (harmonic exactly at Nyquist is excluded)."""
    return int(math.ceil(rate_hz / 2.0 / mains_hz)) - 1
