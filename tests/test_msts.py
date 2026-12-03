import math
import numpy as np
import pytest
from dataclasses import replace
from meter_sim import Config, make_config, signals
from meter_sim.reference import reference
from meter_sim.chain import sample_chain, interp_weight, adc, filter_response
from meter_sim.algorithms import a1, a2, a3
from meter_sim.spectral import phasors


def ideal(**kw):
    return replace(make_config("baseline"), filter_kind="none", skew_mode="simultaneous", adc_bits=None, **kw)


def hw(**kw):
    return replace(make_config("hardware"), **kw)


# ---- step 1: known per-unit values ------------------------------------------
@pytest.mark.parametrize("phi,P,Q", [(0, .5, 0), (30, .433, .25), (60, .25, .433)])
def test_w1_reference(phi, P, Q):
    r = reference(make_config(), *signals.w1(make_config(), phi))
    assert r["P"] == pytest.approx(P, abs=5e-4) and r["Q1"] == pytest.approx(Q, abs=5e-4)


def test_w2_reference():
    cfg = make_config()
    assert reference(cfg, *signals.w2(cfg, 0))["P"] == pytest.approx(0.520, abs=1e-9)
    assert reference(cfg, *signals.w2(cfg, 90))["P"] == pytest.approx(0.500, abs=1e-9)


def test_w3_reference_ideal_voltage():
    cfg = make_config()
    r = reference(cfg, *signals.w3(cfg, 90, k=0.0))
    assert r["P"] == pytest.approx(0.250, abs=5e-4) and r["Q1"] == pytest.approx(0.159, abs=5e-4)
    r0 = reference(cfg, *signals.w3(cfg, 0, k=0.0))
    assert r0["P"] == pytest.approx(0.5, abs=1e-9)


def test_w3_line_drop_is_about_0p4_percent():
    assert make_config().w3_k == pytest.approx(0.1 * 10 / 230)  # 0.43 % of 230 V rms


@pytest.mark.parametrize("wave", ["w1", "w2", "w3"])
def test_P1_plus_PH_equals_P(wave):
    cfg = make_config()
    v, i = {"w1": lambda: signals.w1(cfg, 40), "w2": lambda: signals.w2(cfg, 45),
            "w3": lambda: signals.w3(cfg, 60)}[wave]()
    r = reference(cfg, v, i)
    assert r["P1"] + r["PH"] + r["P0"] == pytest.approx(r["P"])
    assert r["P"] == pytest.approx(r["Ph"][1:].sum() + r["P0"])


def test_P_equals_time_mean_when_band_limited():
    cfg = make_config()
    v, i = signals.w2(cfg, 30)       # all content below 3.15 kHz
    assert reference(cfg, v, i)["P"] == pytest.approx(np.mean(v * i), rel=1e-9)


def test_dc_current_half_wave_like():
    # Parseval check with a DC term: v = sin, i = 0.3 + sin -> P = 0.5 (no DC voltage)
    cfg = make_config(); t = signals.time_grid(cfg); s = np.sin(2 * np.pi * cfg.f0 * t)
    assert reference(cfg, s, 0.3 + s)["P"] == pytest.approx(0.5)


# ---- step 2: chain ------------------------------------------------------------
def test_hardware_rc_values():
    cfg = hw(); f = np.array([3150.0])
    H = filter_response(cfg, f)[0]
    assert cfg.filter_fc_hz == pytest.approx(23400, rel=2e-3)
    assert abs(H) - 1 == pytest.approx(-0.009, abs=1e-4)
    assert -math.degrees(np.angle(H)) == pytest.approx(7.7, abs=0.1)


def test_baseline_filter_is_same_cutoff_rc():
    assert filter_response(make_config(), np.array([3150.0]))[0] == pytest.approx((1 - 1j) / 2)


def test_profiles_and_per_stage_mixing():
    b, h = make_config("baseline"), make_config("hardware")
    assert b.skew_mode == "simultaneous" and h.skew_mode == "corrected"
    assert b.adc_bits is None and h.adc_bits == 12 and (h.adc_lo, h.adc_hi) == (0.0, 3.3)
    assert h.fs_list == [10000.0, 6400.0] and b.fs_list == [3200.0, 6400.0, 10000.0, 20000.0]
    m = make_config("baseline", filter="hardware", timing="hardware")
    assert m.filter_fc_hz == h.filter_fc_hz and m.skew_mode == "corrected" and m.adc_bits is None
    assert m.profiles["filter"] == "hardware" and m.profiles["adc"] == "baseline"
    assert h.adc_mid == pytest.approx(1.65) and h.v_scale == pytest.approx(1.0)
    with pytest.raises(ValueError):
        make_config("baseline", nonsense="hardware")


def test_signal_level_works_with_any_adc():
    # baseline signal on the hardware ADC must stay inside 0..3.3 V and give the same P
    cfg = make_config("baseline", adc="hardware", filter="baseline")
    cfg = replace(cfg, filter_kind="none")
    v, i = signals.w1(cfg, 30)
    vs, is_ = sample_chain(cfg, v, i, 10000)
    assert np.max(np.abs(vs)) < 1.01
    assert a1(cfg, vs, is_, 10000, 0.2)["P"] == pytest.approx(0.433, abs=2e-3)


def test_interp_weights():
    cfg = make_config()
    assert interp_weight(cfg, 10000) == pytest.approx(0.3)
    assert interp_weight(cfg, 6400) == pytest.approx(0.192)


def test_ideal_chain_is_identity_at_sample_instants():
    cfg = ideal(); v, i = signals.w1(cfg, 30)
    vs, is_ = sample_chain(cfg, v, i, 10000)
    d = cfg.decim(10000)
    assert np.allclose(vs, v[::d]) and np.allclose(is_, i[::d])


def test_adc_unipolar_12bit_step_and_clipping():
    cfg = hw(); q = 3.3 / 4096
    out = adc(cfg, np.array([0.0, 1.65, 1.65 + 0.4 * q, 3.4, -0.1]))
    assert out[1] == pytest.approx(1.65) and out[2] == pytest.approx(1.65)
    assert out[3] == pytest.approx(4095 * q) and out[4] == 0.0


def test_adc_bipolar_generic_bits_and_ideal():
    cfg = replace(make_config(), adc_bits=10); q = 2 / 1024
    out = adc(cfg, np.array([0.0, 0.3 * q, 0.6 * q, 5.0]))
    assert out[0] == 0.0 and out[1] == 0.0 and out[2] == pytest.approx(q) and out[3] == pytest.approx(1 - q)
    x = np.array([0.123456]); assert adc(make_config(), x)[0] == 0.123456


def _tone_gain(h, fs=10000.0):
    """Amplitude ratio and phase (deg) of the interpolated voltage vs the ideal one,
    for a pure tone at harmonic h (RC and ADC off)."""
    cfg = replace(ideal(), skew_mode="corrected")
    t = signals.time_grid(cfg); w = 2 * np.pi * cfg.f0 * h * t
    v = np.sin(w); i = np.zeros_like(v)
    vs, _ = sample_chain(cfg, v, i, fs)
    Vm = phasors(vs, fs, cfg.f0, h)[h]
    Vi = phasors(np.sin(2 * np.pi * cfg.f0 * h * (cfg.gap_s + np.arange(len(vs)) / fs)), fs, cfg.f0, h)[h]
    r = Vm / Vi
    return (abs(r) - 1) * 100, math.degrees(np.angle(r))


@pytest.mark.parametrize("h,amp,ph", [(1, -0.01, None), (5, -0.26, None), (25, -6.4, None), (63, -36, -8.7)])
def test_interpolation_residual_matches_hardware_note(h, amp, ph):
    a, p = _tone_gain(h)
    assert a == pytest.approx(amp, abs=0.5 if h == 63 else (0.15 if h > 1 else 0.01))
    if ph is not None:
        assert p == pytest.approx(ph, abs=0.2)


def test_uncorrected_gap_is_a_phase_error_in_Q1():
    cfg = replace(ideal(), skew_mode="uncorrected")
    v, i = signals.w1(cfg, 0); vs, is_ = sample_chain(cfg, v, i, 10000)
    r = a3(cfg, vs, is_, 10000, 0.02)
    d = 360 * cfg.f0 * cfg.gap_s                                   # 0.54 deg
    assert r["Q1"] == pytest.approx(-0.5 * math.sin(math.radians(d)), abs=1e-6)  # current looks leading


@pytest.mark.parametrize("phi,pct", [(30, 0.55), (60, 1.64), (75, 3.5)])
def test_uncorrected_gap_P_error_matches_handoff_magnitude(phi, pct):
    cfg = replace(ideal(), skew_mode="uncorrected")
    v, i = signals.w1(cfg, phi); ref = reference(cfg, v, i)
    vs, is_ = sample_chain(cfg, v, i, 10000)
    e = (a3(cfg, vs, is_, 10000, 0.2)["P"] - ref["P"]) / ref["P"] * 100
    # handoff quotes -0.55/-1.64/-3.5 %; for a LAGGING load with the current sampled late
    # the sign here is positive (current looks less lagging). Magnitude agrees.
    assert abs(e) == pytest.approx(pct, abs=0.05) and e > 0


def test_corrected_removes_most_of_the_gap_error():
    for phi in (30, 60, 75):
        v, i = signals.w1(ideal(), phi); ref = reference(ideal(), v, i)
        errs = {}
        for mode in ("uncorrected", "corrected"):
            c = replace(ideal(), skew_mode=mode)
            vs, is_ = sample_chain(c, v, i, 10000)
            errs[mode] = abs(a3(c, vs, is_, 10000, 0.2)["P"] - ref["P"])
        assert errs["corrected"] < 0.05 * errs["uncorrected"]


# ---- step 3: algorithms --------------------------------------------------------
@pytest.mark.parametrize("fs", [3200, 6400, 10000, 20000])
@pytest.mark.parametrize("win", [0.2, 0.02])
def test_ideal_chain_reproduces_reference_w1(fs, win):
    cfg = ideal(); v, i = signals.w1(cfg, 37)
    ref = reference(cfg, v, i); vs, is_ = sample_chain(cfg, v, i, fs)
    for fn in (a1, a3):
        assert fn(cfg, vs, is_, fs, win)["P"] == pytest.approx(ref["P"], abs=1e-12)
    assert a3(cfg, vs, is_, fs, win)["Q1"] == pytest.approx(ref["Q1"], abs=1e-12)
    assert a2(cfg, vs, is_, fs, win)["Q1"] == pytest.approx(ref["Q1"], abs=1e-12)


def test_a2_misses_harmonic_power_a3_gets_it():
    cfg = ideal(); v, i = signals.w2(cfg, 0); vs, is_ = sample_chain(cfg, v, i, 10000)
    assert a2(cfg, vs, is_, 10000, 0.2)["P"] == pytest.approx(0.5)
    assert a3(cfg, vs, is_, 10000, 0.2)["P"] == pytest.approx(0.52)
    assert a1(cfg, vs, is_, 10000, 0.2)["P"] == pytest.approx(0.52)


def test_hmax_below_nyquist():
    cfg = make_config()
    assert [cfg.hmax_for(f) for f in (3200, 6400, 10000, 20000)] == [31, 63, 63, 63]
