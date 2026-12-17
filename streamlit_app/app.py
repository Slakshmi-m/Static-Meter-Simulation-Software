"""Streamlit interface. All simulation work is done by meter_sim.services; this file only
collects settings, calls the services and draws the results.

Run:  streamlit run streamlit_app/app.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from meter_sim import services as sv
from meter_sim import appliances
from meter_sim.signals import WAVES

st.set_page_config(page_title="Static meter simulation", layout="wide")


# sampling rate and window are chosen on the main screen, not in the sidebar
STAGE_LABELS = {"signal": "Signal level", "timing": "Voltage/current timing",
                "adc": "ADC", "filter": "Input filter"}
AUTO = "(from profile)"


@st.cache_data(show_spinner="Simulating ...")
def call(name: str, req_json: str):
    return getattr(sv, name)(json.loads(req_json))


def get(name: str, req: dict):
    try:
        return call(name, json.dumps(req, sort_keys=True))
    except sv.RequestError as e:
        st.error(str(e))
        st.stop()


def frame(rec: dict) -> pd.DataFrame:
    return pd.DataFrame(rec["rows"], columns=rec["columns"])


def explain(text: str):
    st.caption(text)


# ----------------------------------------------------------------------------- sidebar
LABELS = call("stage_labels", "{}")
RATES = [3.2, 6.4, 10, 20, 384]
WINDOWS = ["20ms", "0.2s"]

for st_name in STAGE_LABELS:
    st.session_state.setdefault(f"stage_{st_name}", "baseline")

st.sidebar.header("Setup")
wave = st.sidebar.selectbox("Waveform", list(WAVES), format_func=lambda w: {
    "W1": "W1 sine, phase sweep", "W2": "W2 5th harmonic", "W3": "W3 phase-fired",
    "W4": "W4 half-wave rectified", "W5": "W5 recorded appliances (PANDA)"}[w])

#st.sidebar.markdown(
#    "**Baseline** = our own settings, chosen from research papers.  \n"
#    "**Hardware** = the values given by the hardware team for their board.  \n"
#    "Pick either one for each stage of the measurement chain.")
c1, c2 = st.sidebar.columns(2)
if c1.button("All baseline"):
    for k in STAGE_LABELS:
        st.session_state[f"stage_{k}"] = "baseline"
if c2.button("All hardware"):
    for k in STAGE_LABELS:
        st.session_state[f"stage_{k}"] = "hardware"
stages = {k: st.sidebar.radio(lbl, ["baseline", "hardware"], key=f"stage_{k}",
                              format_func=lambda p, k=k: f"{p.capitalize()}: {LABELS[k][p]}")
          for k, lbl in STAGE_LABELS.items()}

tune: dict = {}
with st.sidebar.expander("Fine tuning (blank or '(from profile)' keeps the stage value)"):
    def pick(label, options, key):
        v = st.selectbox(label, [AUTO] + options, key=key)
        return None if v == AUTO else v

    def number(label, key):
        v = st.text_input(label, "", key=key)
        if not v.strip():
            return None
        try:
            return float(v)
        except ValueError:
            st.error(f"{label}: '{v}' is not a number")
            st.stop()

    for key, val in (("skew_mode", pick("Timing: skew mode", sv.CHOICES["skew_mode"], "t_skew")),
                     ("bits", pick("ADC bits", sv.CHOICES["bits"], "t_bits")),
                     ("level_ref", pick("Signal level reference", sv.CHOICES["level_ref"], "t_lr")),
                     ("gap_us", number("Gap between channels (us)", "t_gap")),
                     ("noise_lsb", number("ADC noise (LSB rms)", "t_noise")),
                     ("cutoff_hz", number("Filter cutoff (Hz)", "t_fc")),
                     ("mismatch_pct", number("Current-channel cutoff mismatch (%)", "t_mm")),
                     ("level", number("Signal level (fraction of half range)", "t_lvl")),
                     ("voltage_vpp", number("Voltage swing (Vpp, hardware signal)", "t_vpp")),
                     ("shunt_ohm", number("Shunt (ohm, hardware signal)", "t_rs")),
                     ("current_mA", number("Current (mA rms, hardware signal)", "t_i"))):
        if val is not None:
            tune[key] = val
    if tune.get("bits") == "ideal":
        tune["bits"] = None
    if st.checkbox("Current from two channels, I = (T - X) / Rs", key="t_two"):
        tune["current_two_channels"] = True
if tune:
    st.sidebar.caption("Fine tuning active: " + ", ".join(f"{k} = {v}" for k, v in tune.items()))

req = {"wave": wave, "stages": stages, "tune": tune}

st.title("Static Meter Simulation")
#st.caption("How far does a meter's energy reading drift from the true energy when the signal is distorted?")
#st.write("Chain: signal on a fine reference grid -> input filter -> sampling -> ADC -> algorithm -> "
#         "error against the true value. Errors are given in % of the true value and in % of the "
#         "apparent power S (needed where the true value is near zero). Yardstick: +/-0.5 %.")

c1, c2, c3 = st.columns([1, 1, 2])
rate = c1.selectbox("Sampling rate (kS/s)", RATES, index=2)
window = c2.selectbox("Window", WINDOWS)
#c3.caption("The hardware uses 384 kS/s and a 20 ms window. 3.2, 6.4, 10 and 20 kS/s and the 0.2 s "
#           "window are our own comparison cases. Views with one rate use the choice here; the "
#           "error table covers all rates and windows.")
req1 = {**req, "rate_kSps": rate, "window": window}

tabs = st.tabs(["Waveforms", "Error table", "Error sources", "Harmonic power", "Filter, ADC, timing"])


def param_label(wave_name, value):
    """Sweep values are angles, except W5 where they are PANDA test-point numbers."""
    return appliances.name(value) if wave_name == "W5" else value


def fmt_param(wave_name, value):
    return str(param_label(wave_name, value))


def err_fig(df, ycol, title, wave_name):
    fig = go.Figure()
    for r, g in df.groupby("rate_kSps"):
        fig.add_scatter(x=[param_label(wave_name, p_) for p_ in g["param"]], y=g[ycol],
                        mode="lines+markers", name=f"{r:g} kS/s")
    fig.add_hline(y=0.5, line_dash="dot")
    fig.add_hline(y=-0.5, line_dash="dot")
    fig.update_layout(title=title, xaxis_title=WAVES[wave_name][2], yaxis_title=ycol.replace("_", " "),
                      height=380, margin=dict(t=50, b=40))
    return fig


# ----------------------------------------------------------------------------- 1 waveforms
with tabs[0]:
    param = st.select_slider(WAVES[wave][2], options=list(WAVES[wave][1]),
                             value=WAVES[wave][1][2 if wave == "W3" else 1],
                             format_func=lambda v: fmt_param(wave, v))
    w = get("waveform_view", {**req1, "param": param})
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Voltage (per unit)", "Current (per unit)"))
    for row, (g, s, nm) in enumerate(((w["grid_v"], w["v"], "voltage"), (w["grid_i"], w["i"], "current")), 1):
        fig.add_scatter(x=w["grid_t_ms"], y=g, mode="lines", name=f"true {nm}", row=row, col=1)
        fig.add_scatter(x=w["t_ms"], y=s, mode="markers", name=f"sampled {nm}", row=row, col=1)
    fig.update_xaxes(title_text="time within one 50 Hz cycle (ms)", row=2, col=1)
    fig.update_layout(height=520, margin=dict(t=50, b=40))
    st.plotly_chart(fig, width="stretch")
   # explain(f"Line = the true waveform on the reference grid. Dots = what the meter sees after the filter, "
   #         f"sampling and ADC ({w['samples_per_cycle']} samples per 50 Hz cycle). The voltage and "
   #         "current are shown after converting the ADC codes back to per-unit.")
    ref = w["reference"]
    m = st.columns(5)
    for col, (k, lbl) in zip(m, (("P", "P true"), ("P1", "P1 (fundamental)"), ("Q1", "Q1"),
                                 ("P_H", "P_H (harmonic)"), ("S", "S"))):
        col.metric(lbl, f"{ref[k]:.5f}")
    info = w["info"]
    st.write(f"ADC step: {'ideal' if info['lsb'] is None else format(info['lsb'], '.5f')};  "
             f"codes used: voltage {info['codes_v'] and round(info['codes_v'])}, "
             f"current {info['codes_i'] and round(info['codes_i'])};  clipped samples: "
             f"voltage {info['clipped_v']:.1%}, current {info['clipped_i']:.1%}.")
    if info["clipped_v"] or info["clipped_i"]:
        st.warning("The ADC clips this signal, so the readings are wrong by design. Lower the level "
                  "or the voltage swing.")
    #explain("Powers are per unit (fundamental peak of voltage and current = 1, so an in-phase sine "
    #        "gives P = 0.5). P_H can be negative: a harmonic then flows back to the source.")

# ----------------------------------------------------------------------------- 2 error table 
COLS = {"wave": "Waveform", "rate_kSps": "Rate (kS/s)", "window": "Window", "algo": "Algorithm",
        "quantity": "Quantity", "worst_err_pct_of_S": "Worst error (% of S)",
        "worst_err_pct": "Worst error (% of true value)"}
with tabs[1]:
    ets = [get("error_table", {"wave": w_, "stages": stages,
                               "tune": {**tune, "rates_kSps": RATES, "windows": WINDOWS}})
           for w_ in WAVES]
    long = pd.concat([frame(e["long"]) for e in ets], ignore_index=True)
    summ = pd.concat([frame(e["summary"]) for e in ets], ignore_index=True)

    st.subheader("Worst error over the sweep")
    c1, c2, c3 = st.columns(3)
    sel_wave = c1.selectbox("Waveform", ["All"] + list(WAVES), index=1 + list(WAVES).index(wave))
    sel_rate = c2.selectbox("Sampling rate (kS/s)", ["All"] + RATES, index=1 + RATES.index(rate))
    sel_algo = c3.selectbox("Algorithm", ["All", "A1", "A2", "A3"])
    show_all = st.toggle("Show the whole table (all waveforms, rates and algorithms)")
    view = summ
    if not show_all:
        if sel_wave != "All":
            view = view[view.wave == sel_wave]
        if sel_rate != "All":
            view = view[view.rate_kSps == float(sel_rate)]
        if sel_algo != "All":
            view = view[view.algo == sel_algo]
    st.caption(f"Showing {len(view)} of {len(summ)} rows.")
    st.dataframe(view[list(COLS)].rename(columns=COLS), width="stretch", hide_index=True)
    # explain("Each row is the largest error over the whole sweep (all phase angles or firing angles). "
    #        "'% of S' is the error as a share of the apparent power, which stays meaningful where the "
    #        "true value is near zero; '% of true value' leaves those points out (empty = every point "
    #        "was near zero). A1 = mean(v i); A2 = fundamental only (DFT at 50 Hz); "
    #        "A3 = sum of harmonic powers.")

    st.subheader("Error along the sweep")
    pw = sel_wave if sel_wave != "All" else wave
    palgo = sel_algo if sel_algo != "All" else "A3"
    quants = sorted(long[(long.wave == pw) & (long.algo == palgo)]["quantity"].unique())
    q = st.selectbox("Quantity", quants, index=quants.index("P") if "P" in quants else 0)
    sub = long[(long.wave == pw) & (long.algo == palgo) & (long.quantity == q)]
    sub = sub[sub.window == sub.window.iloc[0]]
    if sel_rate != "All":
        sub = sub[sub.rate_kSps == float(sel_rate)]
    st.plotly_chart(err_fig(sub, "err_pct_of_S", f"{pw}, {palgo} {q}: error as % of S", pw),
                    width="stretch")
    #explain("Dotted lines: +/-0.5 % yardstick (from the reference paper; EN 50470-3 not read). "
    #        "Algorithm A2 compared with the total P shows the harmonic power that a fundamental-only "
    #        "method misses.")
    st.download_button("Download full table (CSV)", long.to_csv(index=False), "errors_long.csv")

# ----------------------------------------------------------------------------- 3 error sources
with tabs[2]:
    st.write("Start with everything on baseline, then switch one stage at a time to the hardware values.")
    ab = frame(get("ablation", req1))
    fig = go.Figure(go.Bar(x=ab["variant"], y=ab["worst_err_pct_of_S"]))
    fig.update_layout(height=380, yaxis_title="worst error, % of S (A3, P)", margin=dict(t=30, b=40))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(ab, hide_index=True, width="stretch")
    #explain("A stage that raises the bar is where the error comes from. The 'sampling' row uses the "
    #        "hardware's 384 kS/s; the others use the sampling rate chosen above the tabs. A noiseless "
    #        "result does not depend on the window.")

# ----------------------------------------------------------------------------- 4 harmonics
with tabs[3]:
    hp = st.select_slider("Sweep value", options=list(WAVES[wave][1]), value=WAVES[wave][1][2], key="hp",
                          format_func=lambda v: fmt_param(wave, v))
    ht = frame(get("harmonic_view", {**req1, "param": hp}))
    fig = go.Figure()
    fig.add_bar(x=ht["h"], y=ht["P_h true"], name="true P_h")
    fig.add_bar(x=ht["h"], y=ht["P_h A3"], name="A3 reading")
    fig.update_layout(barmode="group", xaxis_title="harmonic order h", yaxis_title="P_h (per unit)",
                      height=380, margin=dict(t=30, b=40))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(ht, hide_index=True, width="stretch")
    #explain("P = P1 + P_H, with P_h = 1/2 Re(V_h conj(I_h)). A harmonic carries active power only if "
    #        "both the voltage and the current contain it. W3 distorts the voltage through a 0.1 ohm "
    #        "line impedance (placeholders 230 V, 10 A), which is why W3 has harmonic power.")

# ----------------------------------------------------------------------------- 5 filter etc.
with tabs[4]:
    fr = get("filter_response", req)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=("Gain (dB)", "Phase (deg)"))
    fig.add_scatter(x=fr["f_Hz"], y=fr["gain_dB"], mode="lines", showlegend=False, row=1, col=1)
    fig.add_scatter(x=fr["f_Hz"], y=fr["phase_deg"], mode="lines", showlegend=False, row=2, col=1)
    fig.add_vline(x=3150, line_dash="dot", annotation_text="3.15 kHz", row="all", col=1)
    fig.update_xaxes(type="log", showticklabels=True, row=1, col=1)
    fig.update_xaxes(type="log", title_text="frequency (Hz)", showticklabels=True, row=2, col=1)
    fig.update_yaxes(title_text="dB", row=1, col=1)
    fig.update_yaxes(title_text="degrees", row=2, col=1)
    fig.update_layout(height=520, margin=dict(t=50, b=40))
    st.subheader(f"Filter response (cutoff {fr['cutoff_Hz']:.0f} Hz)")
    st.plotly_chart(fig, width="stretch")
    #explain("Gain at 3.15 kHz decides how much of the 63rd harmonic survives; phase at 50 Hz is the "
    #        "delay the filter adds (identical filters on voltage and current cancel it).")

    st.subheader("Cutoff sweep")
    st.dataframe(frame(get("cutoff_view", req1)), hide_index=True, width="stretch")
    #explain("A higher cutoff keeps more of the top harmonics but lets more out-of-band content alias ")
    #        "back into the band at low sampling rates.")

    st.subheader("ADC resolution sweep")
    st.dataframe(frame(get("adc_view", req1)), hide_index=True, width="stretch")
    #explain("'ideal' means no amplitude rounding. With a noiseless ADC and a full-scale-sized signal "
    #        "the rounding averages out; add noise or lower the level in the sidebar to see it matter.")

    st.subheader("Timing gap between voltage and current (sensitivity study)")
    st.dataframe(frame(get("skew_view", req1)), hide_index=True, width="stretch")
    #explain("The hardware samples both channels at the same time (about 17 ns apart, negligible). "
    #        "The earlier 30 us gap is kept as a sensitivity case: uncorrected, with linear "
    #        "interpolation of the voltage, and with an exact DFT-based shift.")

    st.subheader("Current level through the 97 ohm shunt (hardware signal)")
    st.dataframe(frame(get("current_view", {**req1, "rate_kSps": 384})), hide_index=True, width="stretch")
    #explain("Small currents give small shunt voltages, so few ADC codes: 75 uA rms is only about 13 "
    #        "codes at the peak, 3.4 mA rms about 580.")