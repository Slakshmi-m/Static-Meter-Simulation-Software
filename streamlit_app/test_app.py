"""Smoke test of the Streamlit UI (runs the app headless; no server needed)."""
import os
from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(__file__), "app.py")
VIEWS = ["Signal & reference", "Sampling chain", "Error sweep", "Error sources", "Skew modes", "Baseline vs hardware"]


def test_every_view_renders_without_error():
    at = AppTest.from_file(APP, default_timeout=90).run()
    assert not at.exception
    for v in VIEWS:
        at.radio[0].set_value(v).run()
        assert not at.exception and not at.error, v


def test_hardware_preset_and_bad_override_message():
    at = AppTest.from_file(APP, default_timeout=90).run()
    at.button[1].click().run()
    assert all(s.value == "hardware" for s in at.selectbox if s.key and s.key.startswith("st_"))
    at.text_input(key="ov_gap").set_value("5000").run()
    assert any("gap_s" in e.value for e in at.error)
    at.text_input(key="ov_gap").set_value("abc").run()
    assert any("not a number" in e.value for e in at.sidebar.error)
