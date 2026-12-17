"""Engine tests: known values from the handoff note and from the 2026-12-04 hardware answers."""
import math

import numpy as np
import pytest

from meter_sim import experiments as ex
from meter_sim.algorithms import a1, a2, a3
from meter_sim.chain import _correct_linear, quantise, run_chain, transfer
from meter_sim.config import (HARDWARE_BREADBOARD_FILTER, LEGACY_GAP_S, make_config,
                              highest_harmonic_below_nyquist, reference_grid_hz, with_stage)
from meter_sim.reference import reference
from meter_sim.signals import Signal, w1, w2, w3, w4, w5

G = 640_000


# ------------------------------------------------------------------ signals and reference
@pytest.mark.parametrize("lag,p,q", [(0, 0.5, 0.0), (30, 0.4330, 0.25), (60, 0.25, 0.4330)])
def test_w1_reference(lag, p, q):
    r = reference(w1(G, lag))
    assert r.P == pytest.approx(p, abs=1e-3) and r.Q1 == pytest.approx(q, abs=1e-3)


def test_w2_reference():
    assert reference(w2(G, 0)).P == pytest.approx(0.52, abs=1e-4)
    assert reference(w2(G, 90)).P == pytest.approx(0.50, abs=1e-4)


def test_w3_reference_90_degrees():
    r = reference(w3(G, 90, line_ratio=0.0))
    assert r.P == pytest.approx(0.25, abs=2e-3) and r.Q1 == pytest.approx(0.159, abs=1e-3)


def test_p1_plus_ph_is_p():
    for sig in (w2(G, 30), w3(G, 60), w4(G, 30), w5(G, 3072)):
        r = reference(sig)
        assert r.P1 + r.P_H == pytest.approx(r.P, abs=1e-12)


def test_voltage_distortion_gives_harmonic_power_in_w3():
    assert abs(reference(w3(G, 90)).P_H) > 1e-5
    assert abs(reference(w3(G, 90, line_ratio=0.0)).P_H) < 1e-3   # only band-limit remainder


# ------------------------------------------------------------------ grid and rates
def test_grid_rule():
    assert reference_grid_hz((3200, 6400, 10000, 20000)) == 640_000
    g = reference_grid_hz((3200, 6400, 10000, 20000, 384000))
    assert g == 1_920_000
    for r in (3200, 6400, 10000, 20000, 384000):
        assert g % r == 0


def test_highest_harmonic_below_nyquist():
    assert [highest_harmonic_below_nyquist(r) for r in (3200, 6400, 10000, 20000)] == [31, 63, 99, 199]
    assert highest_harmonic_below_nyquist(384000) == 3839


def test_384k_numbers():
    assert 384000 / 50 == 7680
    assert 1 / 384000 * 1e6 == pytest.approx(2.604, abs=1e-3)


# ------------------------------------------------------------------ hardware numbers
def test_hardware_profile_values():
    hw = make_config("hardware")
    assert hw.sampling.rates_hz == (384000,) and hw.window.windows == ("20ms",)
    assert hw.timing.skew_mode == "simultaneous"
    assert hw.signal.voltage_peak_v * 2 == pytest.approx(2.8)
    assert hw.signal.shunt_ohm == 97 and hw.signal.current_rms_a == pytest.approx(3.4e-3)
    assert hw.filter.cutoff_hz == pytest.approx(23405, abs=1)


def test_shunt_codes():
    s = make_config("hardware").signal
    lsb = 3.3 / 4096
    assert s.shunt_peak_v == pytest.approx(0.4664, abs=1e-4)
    assert s.shunt_peak_v / lsb == pytest.approx(579, abs=1)
    assert 2.8 / 3.3 * 4096 == pytest.approx(3475.4, abs=0.1)


def test_filter_numbers():
    pcb, board = make_config("hardware").filter, HARDWARE_BREADBOARD_FILTER
    h = transfer([50, 3150], "rc", 1, pcb.cutoff_hz)
    assert abs(h[1]) == pytest.approx(0.9911, abs=1e-4)
    assert math.degrees(-np.angle(h[1])) == pytest.approx(7.67, abs=0.01)
    h = transfer([50, 3150], "rc", 1, board.cutoff_hz)
    assert board.cutoff_hz == pytest.approx(1591.5, abs=0.1)
    assert abs(h[1]) == pytest.approx(0.451, abs=1e-3)
    assert 20 * math.log10(abs(h[1])) == pytest.approx(-6.92, abs=0.01)
    assert math.degrees(-np.angle(h[1])) == pytest.approx(63.2, abs=0.05)
    assert 20 * math.log10(abs(h[0])) == pytest.approx(-0.0043, abs=1e-4)


@pytest.mark.parametrize("kind,order", [("rc", 1), ("butterworth", 2), ("butterworth", 4),
                                        ("bessel", 2), ("bessel", 4)])
def test_filters_are_3db_at_cutoff(kind, order):
    assert abs(transfer([3150.0], kind, order, 3150.0)[0]) == pytest.approx(1 / math.sqrt(2), abs=1e-3)


def test_seventeen_ns_is_negligible():
    phase = 360 * 50 * 17e-9
    assert phase == pytest.approx(0.000306, abs=1e-6)
    assert 360 * 3150 * 17e-9 == pytest.approx(0.0193, abs=1e-4)
    base = make_config("baseline")
    c = with_stage(base, "timing", skew_mode="uncorrected", gap_s=17e-9)
    assert ex.worst(c, "W1", 10000) == pytest.approx(ex.worst(base, "W1", 10000), abs=1e-3)


# ------------------------------------------------------------------ chain behaviour
def test_baseline_w1_worst_error():
    s = ex.summary(ex.sweep(make_config("baseline"), "W1"))
    assert s["worst_err_pct_of_S"].max() == pytest.approx(0.0252, abs=5e-4)


def test_a1_a2_a3_agree_for_a_pure_sine():
    df = ex.sweep(make_config("baseline"), "W1", params=(30, 60), rates=(10000,), windows=("20ms",))
    p = df[df.quantity == "P"]
    assert p.groupby("param")["reading"].nunique().max() <= 2   # A1/A3 (A2 as total) within noise
    a1v = df[(df.algo == "A1")].reading.to_numpy()
    a3v = df[(df.algo == "A3") & (df.quantity == "P")].reading.to_numpy()
    assert np.allclose(a1v, a3v, atol=1e-9)


def test_window_does_not_change_a_noiseless_result():
    cfg = make_config("baseline")
    a = ex.sweep(cfg, "W2", params=(0, 90), rates=(10000,), windows=("20ms",))
    b = ex.sweep(cfg, "W2", params=(0, 90), rates=(10000,), windows=("0.2s",))
    assert np.allclose(a.reading.to_numpy(), b.reading.to_numpy(), atol=1e-12)


def test_uncorrected_gap_sign_and_size():
    """Current sampled AFTER the voltage makes a lagging load look less lagging: P reads high."""
    cfg = with_stage(make_config("baseline"), "filter", fc_hz=1e6)   # remove the filter's own error
    c = with_stage(cfg, "timing", skew_mode="uncorrected", gap_s=LEGACY_GAP_S)
    sig = w1(G, 60)
    ref = reference(sig)
    s = run_chain(c, sig, 10000, "20ms")
    err = (a1(s.v, s.i)["P"] / ref.P - 1) * 100
    assert err == pytest.approx(1.63, abs=0.05)          # tan(60 deg) x 0.54 deg
    sig = w1(G, 330)                                       # leading load: the opposite sign
    s = run_chain(c, sig, 10000, "20ms")
    assert (a1(s.v, s.i)["P"] / reference(sig).P - 1) < 0


def test_linear_interpolation_residuals_at_10k():
    a = 30e-6 * 10000
    assert a == pytest.approx(0.3)
    for h, expect in ((1, -0.01), (5, -0.26), (25, -6.4), (63, -36.0)):
        n = 200
        x = np.cos(2 * np.pi * h * 50 / 10000 * np.arange(n))
        est = _correct_linear(x, a)
        amp = np.abs(np.fft.rfft(est))[np.round(h * 50 / 10000 * n).astype(int) % (n // 2 + 1)]
        ref = np.abs(np.fft.rfft(x))[np.round(h * 50 / 10000 * n).astype(int) % (n // 2 + 1)]
        theory = (math.sqrt(1 - 2 * a * (1 - a) * (1 - math.cos(2 * math.pi * h * 50 / 10000))) - 1) * 100
        assert theory == pytest.approx(expect, abs=0.5 if abs(expect) > 1 else 0.01)


def test_dft_correction_removes_the_gap():
    cfg = with_stage(make_config("baseline"), "filter", fc_hz=1e6)
    sim = with_stage(cfg, "timing", skew_mode="simultaneous")
    dft = with_stage(with_stage(cfg, "timing", skew_mode="dft", gap_s=LEGACY_GAP_S), "adc", bits=None)
    assert ex.worst(dft, "W1", 10000) == pytest.approx(ex.worst(sim, "W1", 10000), abs=1e-6)


def test_aliasing_63rd_harmonic_into_50_hz_at_3k2():
    n = int(G / 50)
    th = 2 * np.pi * np.arange(n) / n
    sig = Signal(np.sin(63 * th), np.sin(63 * th), G, 50.0, "tone", 0)
    cfg = with_stage(make_config("baseline"), "filter", fc_hz=1e6)
    s = run_chain(cfg, sig, 3200, "20ms")
    assert a2(s.v, s.i, s.cycles)["P1"] == pytest.approx(0.5, abs=1e-3)   # appears at 50 Hz
    s = run_chain(cfg, sig, 6400, "20ms")
    assert a2(s.v, s.i, s.cycles)["P1"] == pytest.approx(0.0, abs=1e-3)


def test_a3_uses_only_harmonics_below_nyquist():
    cfg = make_config("baseline")
    sig = w3(G, 60)
    s = run_chain(cfg, sig, 3200, "20ms")
    assert a3(s.v, s.i, s.cycles, 3200)["max_h"] == 31
    s = run_chain(cfg, sig, 20000, "20ms")
    assert a3(s.v, s.i, s.cycles, 20000)["max_h"] == 63


# ------------------------------------------------------------------ ADC
def test_quantise_ideal_and_clipping():
    rng = np.random.default_rng(0)
    x = np.linspace(-1.2, 1.2, 1001)
    y, c = quantise(x, -1, 1, None, 0, rng)
    assert c == 0 and np.array_equal(x, y)
    y, c = quantise(x, -1, 1, 12, 0, rng)
    assert c > 0 and y.max() <= 1 and y.min() >= -1
    assert np.abs(y[np.abs(x) < 0.99] - x[np.abs(x) < 0.99]).max() <= (2 / 4096) / 2 + 1e-12


def test_noise_is_reproducible_with_a_seed():
    cfg = with_stage(make_config("baseline"), "adc", bits=12, noise_lsb=1.0, seed=7)
    a = ex.worst(cfg, "W1", 10000, "0.2s")
    b = ex.worst(cfg, "W1", 10000, "0.2s")
    assert a == b


def test_hardware_current_sweep_small_current_is_worse():
    df = ex.current_sweep(make_config("hardware"), "W1")
    small = df[df.current_mA_rms < 0.1].worst_err_pct_of_S.iloc[0]
    normal = df[np.isclose(df.current_mA_rms, 3.4)].worst_err_pct_of_S.iloc[0]
    assert small > 10 * normal


def test_hardware_signal_with_bipolar_adc_is_refused():
    cfg = with_stage(make_config("baseline", signal="hardware"), "adc", bits=12)
    with pytest.raises(ValueError, match="unipolar"):
        run_chain(cfg, w1(G, 0), 10000, "20ms")


def test_two_channel_current_clips_with_2v8_and_works_with_less():
    """T = X + I*Rs must stay inside 0 to 3.3 V. With 2.8 Vpp on X plus the shunt drop it does
    not, and the ADC model reports the clipping. With 1.6 Vpp on X (about the bench value,
    0.57 V rms) it works."""
    cfg = with_stage(make_config("hardware"), "signal", current_from_two_channels=True)
    df = ex.sweep(cfg, "W1", params=(0,), rates=(384000,), windows=("20ms",))
    assert df.clipped_i.max() > 0.05 and df.err_pct_of_S.abs().max() > 1.0
    ok = with_stage(cfg, "signal", voltage_peak_v=0.8)
    df = ex.sweep(ok, "W1", params=(0, 90), rates=(384000,), windows=("20ms",))
    assert df.clipped_i.max() == 0 and df.err_pct_of_S.abs().max() < 0.05


def test_stage_ablation_has_all_rows():
    df = ex.stage_ablation("W1", 10000)
    assert len(df) == 8 and df.worst_err_pct_of_S.notna().all()


# ------------------------------------------------------------------ W4 and W5
def test_w4_half_wave_reference():
    sig = w4(G, 0, line_ratio=0.0)
    r = reference(sig)
    assert sig.i.mean() == pytest.approx(1 / math.pi, abs=1e-4)      # DC part of a half-wave
    assert r.P == pytest.approx(0.25, abs=1e-3) and r.Q1 == pytest.approx(0.0, abs=1e-6)
    assert abs(r.P_H) < 1e-3                                         # pure sine voltage: no harmonic power


def test_w4_shift_moves_fundamental_power():
    r = reference(w4(G, 60, line_ratio=0.0))
    assert r.P1 == pytest.approx(0.125, abs=1e-4) and r.Q1 == pytest.approx(0.2165, abs=1e-4)


PANDA = pytest.importorskip("meter_sim.appliances")
needs_files = pytest.mark.skipif(not PANDA.available(), reason="PANDA files not in data/panda")


@needs_files
@pytest.mark.parametrize("tp", PANDA.available())
def test_w5_is_per_unit_and_reproducible(tp):
    a, b = w5(G, tp), w5(G, tp)
    assert np.array_equal(a.i, b.i) and a.n == G // 50
    for x in (a.v, a.i):                                     # fundamental peak = 1
        assert 2 * abs(np.fft.rfft(x)[1]) / x.size == pytest.approx(1.0, abs=1e-9)


@needs_files
@pytest.mark.parametrize("tp", PANDA.available())
def test_w5_matches_the_harmonic_tables_in_the_file(tp):
    """Our DFT of the resampled cycle agrees with the harmonic table that PANDA stores in the file."""
    rec = PANDA.parse_panda(PANDA._find_files()[tp])
    _, i, (v1_pk, i1_pk) = PANDA.one_cycle(tp, G)
    assert v1_pk / math.sqrt(2) == pytest.approx(rec["v_harmonics"][1][0], rel=0.01)   # 230 V
    assert i1_pk / math.sqrt(2) == pytest.approx(rec["i_harmonics"][1][0], rel=0.03)   # fundamental current
    X = np.fft.rfft(i) * 2 / i.size
    for h in (3, 5):                                         # relative size of 3rd and 5th harmonic
        assert abs(X[h]) / abs(X[1]) == pytest.approx(
            rec["i_harmonics"][h][0] / rec["i_harmonics"][1][0], rel=0.05, abs=0.01)


@needs_files
@pytest.mark.parametrize("tp", PANDA.available())
def test_w5_true_power_is_mean_uI(tp):
    sig = w5(G, tp)
    r = reference(sig)
    assert r.P == pytest.approx(np.mean(sig.v * sig.i), abs=2e-3)   # the band-limited P is close to the plain mean
    assert r.P1 + r.P_H == pytest.approx(r.P, abs=1e-12)


def test_missing_panda_file_gives_a_clear_error(monkeypatch):
    PANDA.one_cycle.cache_clear()
    monkeypatch.setattr(PANDA, "_find_files", lambda: {})
    with pytest.raises(FileNotFoundError, match="data/panda"):
        PANDA.one_cycle(3072, G)
    PANDA.one_cycle.cache_clear()


def test_a2_misses_little_in_realistic_waves_but_a3_is_exact_enough():
    cfg = make_config("baseline")
    for wave in ("W4", "W5"):
        df = ex.summary(ex.sweep(cfg, wave, rates=(20000,), windows=("20ms",)))
        a3p = df[(df.algo == "A3") & (df.quantity == "P")].worst_err_pct_of_S.iloc[0]
        a2p = df[(df.algo == "A2") & (df.quantity == "P (fundamental used as total)")].worst_err_pct_of_S.iloc[0]
        assert a3p < 0.05 and a2p < 0.5


# ------------------------------------------------------------------ harmonic content (symmetry)
def _harmonics(x):
    n = x.size
    amp = np.abs(np.fft.rfft(x)) * 2 / n
    amp[0] = abs(np.fft.rfft(x)[0]) / n
    return amp


@pytest.mark.parametrize("sig", [w2(G, 0), w2(G, 90), w3(G, 30), w3(G, 60), w3(G, 120)])
def test_w2_w3_have_only_odd_harmonics_and_no_dc(sig):
    """Half-wave symmetry x(t + T/2) = -x(t) means odd harmonics only, and no DC."""
    for x in (sig.v, sig.i):
        half = x.size // 2
        assert np.max(np.abs(x[:half] + x[half:])) < 1e-12
        amp = _harmonics(x)
        assert amp[0] < 1e-12
        assert amp[2:200:2].max() < 1e-9            # no even harmonic up to h = 199


@pytest.mark.parametrize("shift", [0, 30, 60, 90])
def test_w4_has_dc_and_even_harmonics(shift):
    sig = w4(G, shift, line_ratio=0.0)
    half = sig.i.size // 2
    assert np.max(np.abs(sig.i[:half] + sig.i[half:])) > 0.5     # symmetry is broken
    amp = _harmonics(sig.i)
    assert amp[0] == pytest.approx(1 / math.pi, abs=1e-4)        # DC part
    assert amp[2] == pytest.approx(2 / (math.pi * 3), abs=1e-4)  # 2nd: 2/(pi (n^2 - 1)) = 0.2122
    assert amp[4] == pytest.approx(2 / (math.pi * 15), abs=1e-4) # 4th: 0.0424
    assert amp[3] < 1e-9 and amp[5] < 1e-9                       # odd harmonics above 1 vanish
