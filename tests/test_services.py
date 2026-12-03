"""The calls the UI makes (meter_sim.services): configuration building, validation, result shapes."""
import pytest
from meter_sim import services as sv
from meter_sim.services import InvalidConfig

HW = {"profile": "hardware"}


def test_options():
    o = sv.options()
    assert o["waves"] == ["W1", "W2", "W3"] and 10000 in o["fs_choices"] and o["params"]["W3"][-1] == 120


def test_resolve_profiles_and_mixing():
    assert sv.resolved(HW)["skew_mode"] == "corrected"
    d = sv.resolved({"profile": "baseline", "stages": {"filter": "hardware", "timing": "hardware"}})
    assert d["filter_fc_hz"] == pytest.approx(23405, rel=1e-3) and d["skew_mode"] == "corrected"
    assert d["profiles"]["adc"] == "baseline" and d["adc_bits"] is None
    assert sv.resolved({"profile": "hardware", "overrides": {"ideal_adc": True}})["adc_bits"] is None
    assert sv.resolved({"profile": "baseline", "overrides": {"adc_bits": 14}})["adc_bits"] == 14
    assert sv.resolved({"overrides": {"gap_s": None, "skew_mode": None}})["skew_mode"] == "simultaneous"   # None = not set


@pytest.mark.parametrize("req,text", [
    ({"overrides": {"fs_list": [7000]}}, "divide"),             # does not divide 640 kS/s
    ({"overrides": {"windows_s": [0.15]}}, "whole number of mains cycles"),
    ({"overrides": {"fs_list": [100]}}, "below 2"),
    ({"overrides": {"level_v": 5}}, "outside the allowed range"),
    ({"overrides": {"gap_s": 0.005}}, "outside the allowed range"),
    ({"overrides": {"adc_bits": "abc"}}, "not a number"),
    ({"overrides": {"skew_mode": "sideways"}}, "choose from"),
    ({"overrides": {"nonsense": 1}}, "unknown override"),
    ({"profile": "nonsense"}, "unknown profile"),
    ({"stages": {"nostage": "hardware"}}, "unknown stage")])
def test_bad_config_raises_readable_error(req, text):
    with pytest.raises(InvalidConfig, match=text):
        sv.build_config(req)


def test_reference_known_values():
    r = sv.reference_values({"wave": "W1", "param": 30})
    assert r["P"] == pytest.approx(0.433, abs=5e-4) and r["Q1"] == pytest.approx(0.25, abs=5e-4)
    assert r["P1"] + r["PH"] + r["P0"] == pytest.approx(r["P"])
    assert sv.reference_values({"wave": "W2", "param": 0})["P"] == pytest.approx(0.52)
    r = sv.reference_values({"wave": "W3", "param": 90, "overrides": {"w3_line_R_ohm": 0}})
    assert r["P"] == pytest.approx(0.25, abs=5e-4) and r["Q1"] == pytest.approx(0.159, abs=5e-4)


def test_waveform_shape():
    w = sv.waveform({"wave": "W2", "param": 0, "cycles": 2, "max_points": 400})
    assert len(w["t_ms"]) == len(w["v"]) == len(w["i"]) <= 800 and w["t_ms"][-1] < 40.1


def test_chain_samples_modes():
    s = sv.chain_samples({**HW, "wave": "W1", "param": 30, "fs": 10000, "n_samples": 12})
    assert s["interpolation_weight"] == pytest.approx(0.3) and len(s["v_sampled"]) == 12
    assert s["t_current_ms"][0] == pytest.approx(0.03)
    s = sv.chain_samples({"wave": "W1", "param": 30, "fs": 10000, "n_samples": 12})
    assert s["t_current_ms"][1] == pytest.approx(0.1) and s["interpolation_weight"] == 0


def test_case_nan_becomes_none():
    r = sv.case({**HW, "wave": "W1", "param": 90, "fs": 10000, "window_s": 0.2})
    rows = {(x["algorithm"], x["quantity"]): x for x in r["results"]}
    assert rows[("A3", "P")]["err_pct"] is None and abs(rows[("A3", "P")]["err_S_pct"]) < 0.05
    assert rows[("A1", "Q1")]["reading"] is None


def test_sweep_hardware_matches_notebook():
    r = sv.sweep({**HW, "wave": "W1", "fs_list": [10000], "windows_s": [0.2], "algorithms": ["A3"]})
    s = {(x["quantity"], x["fs"]): x for x in r["summary"]}
    assert s[("P", 10000.0)]["max_abs_err_S_pct"] == pytest.approx(0.0081, abs=5e-4) and len(r["rows"]) == 48


def test_sweep_w3_runs():
    r = sv.sweep({"wave": "W3", "fs_list": [10000], "windows_s": [0.02], "algorithms": ["A1", "A3"]})
    assert len(r["rows"]) == 6 * 2 * 2 and r["param_name"] == "firing angle, deg"


def test_ablation_and_skew_modes():
    a = sv.ablation(HW)
    assert a["stages"][0] == "ideal" and a["values"][0][0] == pytest.approx(0, abs=1e-9)
    assert max(a["values"][2]) > 0.9 and max(a["values"][3]) < 0.05
    e = {(x["mode"], x["phase_deg"]): x["err_pct"] for x in sv.skew_modes({"profile": "baseline", "fs": 10000})["rows"]}
    assert e[("uncorrected", 60)] > 1.5 and abs(e[("corrected", 60)]) < 0.1


def test_compare():
    r = sv.compare({"wave": "W1", "configs": {"baseline": {"profile": "baseline"}, "hardware": HW}})
    assert set(r["summaries"]) == {"baseline", "hardware"}
