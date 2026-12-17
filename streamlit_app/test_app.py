"""Smoke test of the Streamlit app: it starts, and the presets and a bad entry do not crash it."""
import os

from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(__file__), "app.py")


def _run():
    return AppTest.from_file(APP, default_timeout=240).run()


def test_app_starts_without_exception():
    at = _run()
    assert not at.exception and not at.error


def test_all_hardware_preset():
    at = _run()
    next(b for b in at.sidebar.button if b.label == "All hardware").click().run()
    assert not at.exception
    radios = [r for r in at.sidebar.radio if r.key and r.key.startswith("stage_")]
    assert len(radios) == 4 and all(r.value == "hardware" for r in radios)


def test_sidebar_shows_values_not_just_names_and_has_no_duplicates():
    at = _run()
    labels = " ".join(str(o) for r in at.sidebar.radio for o in r.options)
    assert "0.8 of the ADC half range" in labels and "RC" in labels and "12-bit" in labels
    sidebar_keys = {w.key for w in list(at.sidebar.radio) + list(at.sidebar.selectbox)
                    + list(at.sidebar.multiselect)}
    assert not {"stage_sampling", "stage_window", "t_rates", "t_wins", "t_fk", "t_ord"} & sidebar_keys
    sidebar_labels = [w.label for w in list(at.sidebar.selectbox) + list(at.sidebar.radio)
                      + list(at.sidebar.multiselect)]
    assert not [l for l in sidebar_labels if l.startswith(("Sampling", "Window"))]
    assert "Window" in [s.label for s in at.selectbox]      # the main-screen selector


def test_bad_number_shows_an_error_not_a_crash():
    at = _run()
    at.sidebar.text_input(key="t_gap").set_value("abc").run()
    assert not at.exception and at.error


def test_error_table_filters_and_whole_table_toggle():
    at = _run()
    labels = [s.label for s in at.selectbox]
    assert {"Waveform", "Algorithm"} <= set(labels) and labels.count("Sampling rate (kS/s)") == 2
    shown = at.dataframe[0].value
    assert len(shown) == 6 and set(shown["Algorithm"]) == {"A1", "A2", "A3"} or len(shown) == 16
    at.toggle[0].set_value(True).run()
    assert not at.exception and len(at.dataframe[0].value) == 400
    at.toggle[0].set_value(False)
    next(s for s in at.selectbox if s.label == "Algorithm").set_value("A2").run()
    assert not at.exception and set(at.dataframe[0].value["Algorithm"]) == {"A2"}


def test_no_baseline_vs_hardware_tab():
    at = _run()
    assert [t.label for t in at.tabs] == ["Waveforms", "Error table", "Error sources",
                                           "Harmonic power", "Filter, ADC, timing"]


def test_w5_recorded_appliances_view_runs():
    at = _run()
    next(sb for sb in at.sidebar.selectbox if sb.label == "Waveform").set_value("W5").run()
    assert not at.exception and not at.error
