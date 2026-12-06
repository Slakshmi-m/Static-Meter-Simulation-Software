"""Service-layer tests: request in, JSON-safe result out, readable errors."""
import json

import pytest

from meter_sim import services as sv


def _json(x):
    return json.dumps(x)


def test_describe_config_hardware_shows_new_values():
    d = sv.describe_config({"stages": {"all": "hardware"}})
    text = " ".join(str(r) for r in d["rows"])
    assert "384 kS/s" in text and "1920 kS/s" in text and "2.8 Vpp" in text and "97 \u03a9" in text
    assert d["grid_kSps"] == 1920


def test_describe_config_baseline_grid_is_640():
    assert sv.describe_config({"stages": {"all": "baseline"}})["grid_kSps"] == 640


def test_mixed_profiles_per_stage():
    cfg = sv.build_config({"stages": {"all": "baseline", "filter": "hardware"}})
    assert cfg.sources["filter"] == "hardware" and cfg.sources["adc"] == "baseline"
    assert cfg.filter.cutoff_hz == pytest.approx(23405, abs=1)


def test_tuning_changes_the_config():
    cfg = sv.build_config({"tune": {"skew_mode": "linear", "gap_us": 30, "bits": 14,
                                    "filter_kind": "bessel", "filter_order": 4,
                                    "cutoff_hz": 4000, "rates_kSps": [10, 384]}})
    assert cfg.timing.skew_mode == "linear" and cfg.timing.gap_s == pytest.approx(30e-6)
    assert cfg.adc.bits == 14 and cfg.filter.kind == "bessel" and cfg.filter.cutoff_hz == 4000
    assert cfg.sampling.rates_hz == (10000, 384000)


@pytest.mark.parametrize("req,msg", [
    ({"stages": {"filter": "nonsense"}}, "baseline or hardware"),
    ({"stages": {"warp": "baseline"}}, "unknown stage"),
    ({"tune": {"bits": 99}}, "between"),
    ({"tune": {"gap_us": -1}}, "between"),
    ({"tune": {"skew_mode": "sideways"}}, "skew_mode"),
    ({"tune": {"colour": 1}}, "unknown setting"),
    ({"tune": {"windows": ["3s"]}}, "windows"),
    ({"wave": "W9"}, "unknown waveform"),
])
def test_bad_requests_give_readable_errors(req, msg):
    with pytest.raises(sv.RequestError, match=msg):
        sv.error_table(req) if "wave" in req else sv.describe_config(req)


def test_engine_errors_become_request_errors():
    with pytest.raises(sv.RequestError, match="unipolar"):
        sv.error_table({"wave": "W1", "stages": {"signal": "hardware"}, "tune": {"bits": 12}})
    with pytest.raises(sv.RequestError, match="reference grid"):
        sv.waveform_view({"wave": "W1", "rate_kSps": 7.123})


def test_every_view_is_json_safe():
    base = {"wave": "W3", "stages": {"all": "baseline"}, "rate_kSps": 10, "param": 60}
    for fn in (sv.waveform_view, sv.error_table, sv.ablation, sv.profile_comparison,
               sv.skew_view, sv.filter_view, sv.cutoff_view, sv.adc_view, sv.current_view,
               sv.harmonic_view, sv.filter_response):
        out = fn(base)
        _json(out)
        assert out


def test_error_table_baseline_w1_has_the_known_number():
    out = sv.error_table({"wave": "W1", "stages": {"all": "baseline"}})
    cols = out["summary"]["columns"]
    i = cols.index("worst_err_pct_of_S")
    assert max(r[i] for r in out["summary"]["rows"]) == pytest.approx(0.0252, abs=5e-4)


def test_waveform_view_reports_samples_per_cycle():
    out = sv.waveform_view({"wave": "W1", "param": 30, "rate_kSps": 6.4,
                            "stages": {"all": "baseline"}})
    assert out["samples_per_cycle"] == 128 and len(out["v"]) == 128


def test_stage_labels_show_values():
    lab = sv.stage_labels()
    assert "3.2, 6.4, 10, 20 kS/s" == lab["sampling"]["baseline"] and "384 kS/s" == lab["sampling"]["hardware"]
    assert "6.8 nF" in lab["filter"]["hardware"] and "3.15 kHz" in lab["filter"]["baseline"]
    assert "12-bit" in lab["adc"]["hardware"] and "ideal" in lab["adc"]["baseline"]
    assert "97" in lab["signal"]["hardware"] and "2.8 Vpp" in lab["signal"]["hardware"]
    assert set(lab) == {"signal", "sampling", "timing", "adc", "filter", "window"}
