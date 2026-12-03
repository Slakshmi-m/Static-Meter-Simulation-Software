"""Streamlit UI for the MSTS simulation. It calls the engine directly (meter_sim.services);
all simulation logic lives in the meter_sim package, none here.

Run from the project root:   streamlit run streamlit_app/app.py
"""
import json
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from meter_sim import services  # noqa: E402

STAGES = [("signal", "Signal level"), ("rates", "Sampling rates"), ("timing", "Voltage/current timing"),
          ("adc", "ADC"), ("filter", "Input filter"), ("window", "Window")]
VIEWS = ["Signal & reference", "Sampling chain", "Error sweep", "Error sources", "Skew modes", "Baseline vs hardware"]

st.set_page_config(page_title="MSTS simulation", layout="wide")


# ---------- cached engine calls (cache key = function name + request) ----------
@st.cache_data(show_spinner=False, max_entries=256)
def cached(fn_name: str, body_json: str):
    return getattr(services, fn_name)(json.loads(body_json))


def get(fn_name: str, body: dict):
    return cached(fn_name, json.dumps(body, sort_keys=True))


# ---------- sidebar ----------
def set_all(profile: str):
    for s, _ in STAGES:
        st.session_state[f"st_{s}"] = profile
    for k, v in FINE_DEFAULTS.items():
        st.session_state[k] = v


FINE_DEFAULTS = {"ov_skew": "from profile", "ov_gap": "", "ov_adc": "from profile", "ov_filter": "from profile",
                 "ov_fc": "", "ov_level": ""}
for k, v in FINE_DEFAULTS.items():
    st.session_state.setdefault(k, v)
for s, _ in STAGES:
    st.session_state.setdefault(f"st_{s}", "baseline")

with st.sidebar:
    opts = services.options()

    st.subheader("Profile per stage")
    st.caption("Baseline = our parameters from the literature. Hardware = the hardware team's values.")
    c1, c2 = st.columns(2)
    c1.button("All baseline", on_click=set_all, args=("baseline",), width="stretch")
    c2.button("All hardware", on_click=set_all, args=("hardware",), width="stretch")
    for s, label in STAGES:
        st.selectbox(label, ["baseline", "hardware"], key=f"st_{s}")

    st.subheader("Waveform")
    wave = st.selectbox("Waveform", opts["waves"])
    param = st.selectbox(opts["param_names"][wave], opts["params"][wave], index=min(2, len(opts["params"][wave]) - 1))
    fs = st.selectbox("Sampling rate", opts["fs_choices"], index=opts["fs_choices"].index(10000),
                      format_func=lambda f: f"{f / 1000:g} kS/s")
    window = st.selectbox("Window", opts["windows_s"], format_func=lambda w: f"{w} s")

    st.subheader("Fine tuning (overrides the profiles)")
    st.selectbox("Skew mode", ["from profile", "simultaneous", "corrected", "uncorrected"], key="ov_skew")
    st.text_input("Gap, µs", key="ov_gap", placeholder="from profile")
    st.selectbox("ADC", ["from profile", "ideal", "8", "10", "12", "14", "16"], key="ov_adc")
    st.selectbox("Filter", ["from profile", "rc", "none"], key="ov_filter")
    st.text_input("Filter cutoff, kHz", key="ov_fc", placeholder="from profile")
    st.text_input("Signal level (fraction of ADC half-range)", key="ov_level", placeholder="from profile")
    st.button("Clear fine tuning", on_click=lambda: [st.session_state.__setitem__(k, v) for k, v in FINE_DEFAULTS.items()])


def num(key_: str):
    v = st.session_state[key_].strip()
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        st.sidebar.error(f"'{v}' is not a number"); st.stop()


def cfg_body() -> dict:
    o = {}
    if st.session_state.ov_skew != "from profile":
        o["skew_mode"] = st.session_state.ov_skew
    if (g := num("ov_gap")) is not None:
        o["gap_s"] = g * 1e-6
    adc = st.session_state.ov_adc
    if adc == "ideal":
        o["ideal_adc"] = True
    elif adc != "from profile":
        o["adc_bits"] = int(adc)
    if st.session_state.ov_filter != "from profile":
        o["filter_kind"] = st.session_state.ov_filter
    if (fc := num("ov_fc")) is not None:
        o["filter_fc_hz"] = fc * 1000
    if (lv := num("ov_level")) is not None:
        o["level_v"] = o["level_i"] = lv
    return {"profile": "baseline", "stages": {s: st.session_state[f"st_{s}"] for s, _ in STAGES}, "overrides": o}


def point() -> dict:
    return {"wave": wave, "param": float(param)}


def kfs(f): return f"{f / 1000:g} kS/s"


def fig(xt, yt, **kw):
    f = go.Figure()
    f.update_layout(margin=dict(l=50, r=10, t=10, b=40), xaxis_title=xt, yaxis_title=yt, height=340,
                    legend=dict(orientation="h", y=-0.25), **kw)
    return f


# ---------- views ----------
def view_signals(body):
    w = get("waveform", {**body, **point(), "cycles": 2})
    r = get("reference_values", {**body, **point()})
    f = fig("time, ms", "per unit")
    f.add_scatter(x=w["t_ms"], y=w["v"], name="voltage"); f.add_scatter(x=w["t_ms"], y=w["i"], name="current")
    st.subheader("Voltage and current"); st.plotly_chart(f, width="stretch")
    st.caption("Two mains cycles of the chosen waveform in per unit (fundamental peak of v and i = 1), on the 640 kS/s "
               "reference grid, before any filter or sampling. W1 is a sine with the current lagging by the chosen angle, "
               "W2 adds a 5th harmonic (10 % voltage, 40 % current), W3 is a phase-fired current (chopped sine) with a "
               "small line drop that distorts the voltage.")
    st.subheader("True power values")
    st.dataframe(pd.DataFrame([{k: round(r[k], 4) for k in ("P", "Q1", "P1", "PH", "P0", "S")}]).rename(
        columns={"PH": "P_H", "P0": "P0 (DC)"}), hide_index=True)
    st.caption("The values the algorithms are judged against: computed on the 640 kS/s grid and limited to 3.15 kHz. "
               "P is active power, Q1 the fundamental reactive power, P1 the fundamental part of P, P_H the harmonic "
               "part, S the apparent power (rms voltage × rms current).")
    st.subheader("Power per harmonic")
    h = go.Figure(go.Bar(x=r["harmonics"], y=r["Ph"])); h.update_layout(height=260, margin=dict(l=50, r=10, t=10, b=40),
        xaxis_title="harmonic order (0 = DC)", yaxis_title="P_h, per unit")
    st.plotly_chart(h, width="stretch")
    st.caption("Active power P_h = ½·Re(V_h·conj(I_h)) of each harmonic. Harmonic power only exists where voltage and "
               "current both contain that harmonic; algorithm A2 sees only harmonic 1, A3 sees all.")


def view_chain(body):
    d = get("chain_samples", {**body, **point(), "fs": fs, "n_samples": 12})
    f = fig("time, ms", "per unit")
    f.add_scatter(x=d["t_ref_ms"], y=d["v_ref"], name="v input", line=dict(color="#bbb"))
    f.add_scatter(x=d["t_ref_ms"], y=d["v_filtered"], name="v after filter", line=dict(color="#2f6fb5"))
    f.add_scatter(x=d["t_sample_ms"], y=d["v_sampled"], name="v used by algorithm", mode="markers",
                  marker=dict(symbol="square-open", size=10, color="#2f6fb5"))
    f.add_scatter(x=d["t_current_ms"], y=d["i_sampled"], name="i samples", mode="markers",
                  marker=dict(symbol="x", size=10, color="#d9731a"))
    st.subheader("First samples through the chain"); st.plotly_chart(f, width="stretch")
    st.caption("Grey: the input voltage. Blue line: voltage after the input filter. Open squares: the voltage the algorithm "
               "uses (interpolated to the current's instant in skew mode “corrected”). Orange crosses: current samples, "
               "taken after the gap when the skew mode is not “simultaneous”.")
    gap = d["t_current_ms"][0] * 1000
    st.info(f"Skew mode: {d['skew_mode']}. Interpolation weight a = {d['interpolation_weight']:.3f} (gap × sampling rate). "
            f"Sampling rate {kfs(d['fs'])}; current " + (f"sampled {gap:.0f} µs after the voltage." if gap > 0 else "sampled together with the voltage."))


def view_sweep(body):
    c1, c2 = st.columns(2)
    q = c1.selectbox("Quantity", ["P", "Q1"]); u = c2.selectbox("Error as", ["% of S", "% of reading"])
    col = "err_S_pct" if u == "% of S" else "err_pct"
    r = get("sweep", {**body, "wave": wave, "fs_list": [fs], "windows_s": [window]})
    f = fig(r["param_name"], f"{q} error, {u}")
    for a in ("A1", "A2", "A3"):
        rows = [x for x in r["rows"] if x["quantity"] == q and x["algorithm"] == a and x["reading"] is not None]
        if rows:
            f.add_scatter(x=[x["param"] for x in rows], y=[x[col] for x in rows], name=a, mode="lines+markers", connectgaps=False)
    for y in (-0.5, 0.5):
        f.add_hline(y=y, line_dash="dot", line_color="#999")
    st.subheader("Error against the waveform parameter"); st.plotly_chart(f, width="stretch")
    st.caption("Error of each algorithm (A1 mean(v·i), A2 fundamental only, A3 DFT harmonic sum) against the swept parameter, "
               "at the selected sampling rate and window. “% of reading” is (reading − true)/true; it is left blank where the "
               "true value is almost zero, so “% of S” is the safer view there. Dotted lines: ±0.5 %, a yardstick from the "
               "reference paper. A1 has no reactive power, so Q1 shows only A2 and A3.")
    st.subheader("Worst case over the sweep")
    df = pd.DataFrame(r["summary"]).rename(columns={"max_abs_err_pct": "max |error| % of reading", "max_abs_err_S_pct": "max |error| % of S"})
    st.dataframe(df.round(4), hide_index=True)
    st.caption("Largest absolute error over the whole sweep for each algorithm, for the selected rate and window.")


def view_ablation(body):
    r = get("ablation", {**body, "algorithm": "A3", "window_s": window})
    f = go.Figure([go.Bar(x=r["stages"], y=[v[j] for v in r["values"]], name=kfs(fr)) for j, fr in enumerate(r["fs"])])
    f.update_layout(barmode="group", height=300, margin=dict(l=50, r=10, t=10, b=40), xaxis_title="stage added",
                    yaxis_title="max |P error|, % of S", legend=dict(orientation="h", y=-0.3))
    st.subheader("Where does the error come from?"); st.plotly_chart(f, width="stretch")
    st.dataframe(pd.DataFrame(r["values"], index=r["stages"], columns=[kfs(x) for x in r["fs"]]).round(4))
    st.caption("Worst-case active-power error of a W1 sweep (% of S) when the stages of the current configuration are "
               "switched on one by one: ideal, then input filter, then the voltage–current gap without and with correction, "
               "then the ADC. A large step marks the stage that costs the most accuracy. Uses algorithm A3 and the selected window.")


def view_skew(body):
    r = get("skew_modes", {**body, "fs": fs, "algorithm": "A3", "window_s": window})
    f = fig("current lag, deg", "P error, % of reading", yaxis_range=[-6, 6])
    for m in ("simultaneous", "uncorrected", "corrected"):
        rows = [x for x in r["rows"] if x["mode"] == m]
        f.add_scatter(x=[x["phase_deg"] for x in rows], y=[x["err_pct"] for x in rows], name=m, mode="lines+markers", connectgaps=False)
    st.subheader("Effect of the voltage–current gap"); st.plotly_chart(f, width="stretch")
    st.caption("Active-power error against current lag for W1 with the three skew modes: simultaneous (no gap, the reference), "
               "uncorrected (current read 30 µs after the voltage, nothing done about it) and corrected (voltage linearly "
               "interpolated to the current's instant). The uncorrected error grows with the lag (about tan φ × 0.54° in "
               "radians); the interpolation removes most of it at 50 Hz.")


def view_compare(body):
    mk = lambda p: {"profile": p, "stages": {s: p for s, _ in STAGES}}
    r = get("compare", {"wave": wave, "configs": {"baseline": mk("baseline"), "hardware": mk("hardware"), "current mix": body}})
    rows, f = [], go.Figure()
    for name, lst in r["summaries"].items():
        sel = [s for s in lst if s["quantity"] == "P" and s["algorithm"] == "A3" and s["window_s"] == 0.2]
        rows += [{"configuration": name, "rate": kfs(s["fs"]), "max |P error| % of reading": s["max_abs_err_pct"],
                  "max |P error| % of S": s["max_abs_err_S_pct"]} for s in sel]
        f.add_bar(x=[kfs(s["fs"]) for s in sel], y=[s["max_abs_err_S_pct"] for s in sel], name=name)
    f.update_layout(barmode="group", height=300, margin=dict(l=50, r=10, t=10, b=40), xaxis_title="sampling rate",
                    yaxis_title="max |P error|, % of S", legend=dict(orientation="h", y=-0.3))
    st.subheader("Baseline against hardware profile (worst case over the sweep)")
    st.dataframe(pd.DataFrame(rows).round(4), hide_index=True); st.plotly_chart(f, width="stretch")
    st.caption("The same sweep of the chosen waveform run with all-baseline and all-hardware settings, plus your current mix "
               "of stages. Each bar is the largest absolute error (% of S) for A3 and the 0.2 s window at each sampling rate "
               "the profile defines: how the hardware's results differ from our own method.")


VIEW_FN = {VIEWS[0]: view_signals, VIEWS[1]: view_chain, VIEWS[2]: view_sweep, VIEWS[3]: view_ablation,
           VIEWS[4]: view_skew, VIEWS[5]: view_compare}

st.title("MSTS measurement-chain simulation")
view = st.radio("View", VIEWS, horizontal=True, label_visibility="collapsed")
body = cfg_body()
try:
    with st.sidebar.expander("Effective configuration", expanded=False):
        st.json(get("resolved", body))
    with st.spinner("Calculating…"):
        VIEW_FN[view](body)
except services.InvalidConfig as e:
    st.error(str(e))
