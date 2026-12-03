"""Streamlit app: Building Energy Insights.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from energy_insights.analysis import (  # noqa: E402
    build_insight_payload,
    building_summary,
    detect_anomalies,
    train_forecast,
)
from energy_insights.data import generate_synthetic_data, load_csv, validate  # noqa: E402
from energy_insights.llm import (  # noqa: E402
    answer_question,
    check_numbers_grounded,
    generate_summary,
    has_api_key,
)

st.set_page_config(page_title="Building Energy Insights", page_icon="⚡", layout="wide")
st.title("⚡ Building Energy Insights")
st.caption(
    "Explore a building portfolio's energy use, spot anomalies, forecast demand, "
    "and get a plain-English briefing written by a language model."
)


# ---------- Data ----------
@st.cache_data
def get_synthetic(n_buildings: int, days: int, seed: int) -> pd.DataFrame:
    return generate_synthetic_data(n_buildings=n_buildings, days=days, seed=seed)


with st.sidebar:
    st.header("Data")
    source = st.radio("Source", ["Synthetic demo data", "Upload CSV"])
    if source == "Synthetic demo data":
        n_buildings = st.slider("Buildings", 2, 10, 6)
        days = st.slider("Days of history", 30, 365, 120, step=10)
        seed = st.number_input("Random seed", value=42, step=1)
        df = get_synthetic(n_buildings, days, int(seed))
        st.info("Synthetic data: invented for demonstration, not real buildings.")
    else:
        st.write("Columns needed: timestamp, building_id, building_type, floor_area_m2, energy_kwh, outdoor_temp_c")
        upload = st.file_uploader("Hourly readings (CSV)", type="csv")
        if upload is None:
            st.stop()
        try:
            df = load_csv(upload)
        except ValueError as exc:
            st.error(f"Could not load file: {exc}")
            st.stop()

    st.header("Analysis settings")
    threshold = st.slider("Anomaly sensitivity (robust z-score)", 2.5, 6.0, 3.5, 0.5,
                          help="Lower = more readings flagged.")
    st.header("AI")
    st.write("Model connected ✅" if has_api_key() else "No API key: offline summary mode")

issues = validate(df)
if issues:
    st.warning("Data quality checks: " + " ".join(issues))

summary = building_summary(df)
anomalies = detect_anomalies(df, threshold=threshold)

tab_overview, tab_anomalies, tab_forecast, tab_ai = st.tabs(
    ["Overview", "Anomalies", "Forecast", "AI insights"]
)

# ---------- Overview ----------
with tab_overview:
    c1, c2, c3 = st.columns(3)
    c1.metric("Buildings", summary.shape[0])
    c2.metric("Total energy (MWh)", f"{summary['total_kwh'].sum() / 1000:,.0f}")
    c3.metric("Anomalous hours", int(anomalies["is_anomaly"].sum()))

    st.subheader("Energy intensity by building")
    st.bar_chart(summary["kwh_per_m2_annualised"], y_label="kWh per m² per year (annualised)")

    st.subheader("Daily consumption")
    daily = (
        df.assign(date=pd.to_datetime(df["timestamp"]).dt.date)
        .groupby(["date", "building_id"])["energy_kwh"].sum()
        .unstack()
    )
    st.line_chart(daily, y_label="kWh per day")

    st.subheader("Building summary")
    st.dataframe(
        summary.rename(columns={
            "kwh_per_m2_annualised": "kWh/m²/yr",
            "out_of_hours_share": "Out-of-hours share",
            "temp_correlation": "Temp. correlation",
        }),
        width="stretch",
    )

# ---------- Anomalies ----------
with tab_anomalies:
    flagged = anomalies[anomalies["is_anomaly"]]
    st.write(
        f"**{len(flagged)}** readings flagged, adding roughly **{flagged['excess_kwh'].sum():,.0f} kWh** "
        "above what's normal for that building, hour and day type."
    )
    building = st.selectbox("Building", sorted(df["building_id"].unique()), key="anom_building")
    view = anomalies[anomalies["building_id"] == building].set_index("timestamp")
    st.line_chart(view[["energy_kwh", "expected_kwh"]], y_label="kWh per hour")
    st.dataframe(
        flagged[flagged["building_id"] == building][
            ["timestamp", "energy_kwh", "expected_kwh", "robust_z", "excess_kwh"]
        ].round({"energy_kwh": 2, "expected_kwh": 2, "robust_z": 2, "excess_kwh": 2}),
        width="stretch",
    )
    if "is_injected_anomaly" in anomalies.columns:
        inj = anomalies["is_injected_anomaly"]
        hit = (anomalies["is_anomaly"] & inj).sum()
        st.caption(
            f"Synthetic data check: caught {hit} of {inj.sum()} planted anomalies "
            f"(recall {hit / max(inj.sum(), 1):.0%}, precision {hit / max(len(flagged), 1):.0%})."
        )

# ---------- Forecast ----------
with tab_forecast:
    building_f = st.selectbox("Building", sorted(df["building_id"].unique()), key="fc_building")
    test_days = st.slider("Days held out for testing", 7, 28, 14)
    try:
        forecast = train_forecast(df, building_f, test_days=test_days)
        st.metric(
            "Mean absolute error",
            f"{forecast['mae_kwh']:.1f} kWh/hour",
            help="Average gap between forecast and actual hourly use on unseen days.",
        )
        st.caption(f"That's {forecast['mae_pct_of_mean']:.1%} of average hourly use.")
        st.line_chart(forecast["results"].set_index("timestamp"), y_label="kWh per hour")
    except ValueError as exc:
        forecast = None
        st.warning(str(exc))

# ---------- AI insights ----------
with tab_ai:
    payload = build_insight_payload(summary, anomalies, forecast)
    st.write(
        "The language model sees **only aggregated statistics**, never raw meter readings. "
        "Numbers in its answer that don't appear in the data are flagged for review."
    )
    with st.expander("Data sent to the model"):
        st.json(payload)

    if st.button("Generate briefing", type="primary"):
        with st.spinner("Writing briefing..."):
            try:
                st.session_state["briefing"] = generate_summary(payload)
            except Exception as exc:  # network or API errors
                st.session_state["briefing"] = f"AI call failed ({exc}). Try again or use offline mode."

    if "briefing" in st.session_state:
        st.markdown(st.session_state["briefing"])
        unverified = check_numbers_grounded(st.session_state["briefing"], payload)
        if unverified:
            st.warning(f"Check these figures, which don't appear in the data: {unverified}")

    st.subheader("Ask a question")
    question = st.text_input("e.g. Which building should we audit first, and why?")
    if question:
        with st.spinner("Thinking..."):
            try:
                answer = answer_question(question, payload)
            except Exception as exc:
                answer = f"AI call failed ({exc})."
        st.markdown(answer)
        unverified = check_numbers_grounded(answer, payload)
        if unverified:
            st.warning(f"Check these figures, which don't appear in the data: {unverified}")
