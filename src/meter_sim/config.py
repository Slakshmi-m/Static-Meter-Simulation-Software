"""Every parameter of the simulation lives here. Nothing else hard-codes a number.

Two profiles, selectable per stage:
  baseline  our own parameters, chosen from the literature
  hardware  the hardware team's values (for comparison, not for replication)
Stages: signal, rates, timing, adc, filter, window.
    make_config()                                  -> all baseline
    make_config("hardware")                        -> all hardware
    make_config("baseline", filter="hardware")     -> baseline, but the board's RC filter
Individual fields can still be overridden with dataclasses.replace(cfg, field=...).

Status tags: [HW] hardware team, [DEC] project decision, [ASSUMED] placeholder.
"""
from dataclasses import dataclass, field, replace
from typing import List, Optional
import math

STAGES = ("signal", "rates", "timing", "adc", "filter", "window")
SKEW_MODES = ("simultaneous", "corrected", "uncorrected")

_HW_R, _HW_C = 1000.0, 6.8e-9        # [HW] RC filter on the board

PROFILES = {
    "baseline": {
        # level = fundamental peak as a fraction of the ADC half-range (swept later); 0.8 is [ASSUMED]
        "signal": dict(level_v=0.8, level_i=0.8),
        "rates": dict(fs_list=[3200.0, 6400.0, 10000.0, 20000.0]),                  # [DEC]
        "timing": dict(skew_mode="simultaneous", gap_s=30e-6),                      # gap = sensitivity study
        "adc": dict(adc_lo=-1.0, adc_hi=1.0, adc_bits=None, adc_round=True),         # normalised, ideal first
        "filter": dict(filter_kind="rc", filter_order=1, filter_fc_hz=3150.0),       # [ASSUMED] cutoff = band edge; also try ~4 kHz
        "window": dict(windows_s=[0.2, 0.02]),                                      # [DEC]
    },
    "hardware": {
        # 2 Vpp = 1 V peak on a 1.65 V half-range; current level is a placeholder (shunt not given)
        "signal": dict(level_v=1.0 / 1.65, level_i=1.0 / 1.65),                     # [HW] / [ASSUMED] for i
        "rates": dict(fs_list=[10000.0, 6400.0]),                                   # [HW]
        "timing": dict(skew_mode="corrected", gap_s=30e-6),                         # [HW]
        "adc": dict(adc_lo=0.0, adc_hi=3.3, adc_bits=12, adc_round=True),           # [HW] unipolar, 1.65 V mid-scale
        "filter": dict(filter_kind="rc", filter_order=1,
                       filter_fc_hz=1.0 / (2 * math.pi * _HW_R * _HW_C)),           # [HW] about 23.4 kHz
        "window": dict(windows_s=[0.2, 0.02]),                                      # [HW]
    },
}


@dataclass
class Config:
    # --- common ------------------------------------------------------------
    f0: float = 50.0                  # [ASSUMED] mains, hardware did not state it
    f_band: float = 3150.0            # [DEC]
    h_max: int = 63                   # [DEC]
    fs_ref: float = 640_000.0         # [DEC] reference grid
    record_s: float = 0.2             # simulated record = longest window
    include_dc: bool = True           # A3 and reference include V0*I0
    near_zero_rel_S: float = 1e-3     # |true| < this * S -> relative error is NaN
    limit_pct: float = 0.5            # yardstick from the reference paper (EN 50470-3 not read)
    # --- waveforms ---------------------------------------------------------
    w1_phase_deg: List[float] = field(default_factory=lambda: list(range(0, 360, 15)))   # [DEC]
    w2_v5: float = 0.10               # [DEC]
    w2_i5: float = 0.40               # [DEC]
    w2_phase_deg: List[float] = field(default_factory=lambda: list(range(0, 360, 15)))
    w3_alpha_deg: List[float] = field(default_factory=lambda: [0, 30, 45, 60, 90, 120])  # [DEC]
    w3_line_R_ohm: float = 0.1        # [DEC] verify against the paper
    w3_v_nom_rms: float = 230.0       # [ASSUMED]
    w3_i_nom_rms: float = 10.0        # [ASSUMED] -> about 0.4 % voltage distortion
    # --- stage: signal -----------------------------------------------------
    level_v: float = 0.8
    level_i: float = 0.8
    # --- stage: rates / window ---------------------------------------------
    fs_list: List[float] = field(default_factory=list)
    windows_s: List[float] = field(default_factory=list)
    # --- stage: timing -----------------------------------------------------
    skew_mode: str = "simultaneous"   # simultaneous | corrected | uncorrected
    gap_s: float = 30e-6              # current is sampled this long AFTER the voltage
    # --- stage: ADC (generic: range, bits; bits=None -> ideal) ---------------
    adc_lo: float = -1.0
    adc_hi: float = 1.0
    adc_bits: Optional[int] = None
    adc_round: bool = True            # round to nearest (floor adds a -0.5 LSB bias)
    adc_noise_lsb_rms: float = 0.0    # [DEC] noise off in v1 (not used yet)
    # --- stage: filter (same filter on both channels) ------------------------
    filter_kind: str = "rc"           # rc | none  (butterworth, bessel: step 5)
    filter_order: int = 1
    filter_fc_hz: float = 3150.0
    # --- bookkeeping ---------------------------------------------------------
    profiles: dict = field(default_factory=dict)   # stage -> profile name actually used
    remove_offset: str = "nominal"    # "nominal" (mid-range) or "mean"

    # --- derived -----------------------------------------------------------
    @property
    def adc_mid(self) -> float:
        return 0.5 * (self.adc_lo + self.adc_hi)

    @property
    def adc_half(self) -> float:
        return 0.5 * (self.adc_hi - self.adc_lo)

    @property
    def v_scale(self) -> float:       # volts (ADC units) per per-unit voltage
        return self.level_v * self.adc_half

    @property
    def i_scale(self) -> float:
        return self.level_i * self.adc_half

    @property
    def w3_k(self) -> float:
        """Voltage drop per unit current, in per unit of the voltage peak."""
        return self.w3_line_R_ohm * self.w3_i_nom_rms / self.w3_v_nom_rms

    def decim(self, fs: float) -> int:
        d = self.fs_ref / fs
        if abs(d - round(d)) > 1e-9:
            raise ValueError(f"fs_ref/fs not an integer for fs={fs}")
        return int(round(d))

    def hmax_for(self, fs: float) -> int:
        """Highest harmonic strictly below Nyquist, capped at h_max."""
        return min(self.h_max, math.ceil(fs / 2 / self.f0) - 1)

    @property
    def n_ref(self) -> int:
        return int(round(self.record_s * self.fs_ref))

    def describe(self) -> dict:
        return dict(profiles=self.profiles, fs=self.fs_list, windows=self.windows_s,
                    skew=f"{self.skew_mode}, gap {self.gap_s*1e6:.0f} us",
                    adc=f"{self.adc_bits or 'ideal'} bit, {self.adc_lo}..{self.adc_hi}",
                    filter=f"{self.filter_kind} order {self.filter_order}, fc {self.filter_fc_hz/1e3:.2f} kHz",
                    level=f"v {self.level_v:.3f}, i {self.level_i:.3f} of half-range")


def make_config(profile: str = "baseline", **stage_profiles) -> Config:
    """profile = default for every stage; keyword args pick another profile per stage."""
    for s in stage_profiles:
        if s not in STAGES:
            raise ValueError(f"unknown stage {s}; stages are {STAGES}")
    used, fields = {}, {}
    for s in STAGES:
        name = stage_profiles.get(s, profile)
        used[s] = name
        fields.update({k: (list(v) if isinstance(v, list) else v) for k, v in PROFILES[name][s].items()})
    return Config(profiles=used, **fields)
