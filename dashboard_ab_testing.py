"""
Streamlit dashboard for the A/B Testing Analytics Framework.

Run:
    streamlit run dashboard_ab_testing.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st


st.set_page_config(page_title="A/B Testing Dashboard", layout="wide")
st.title("A/B Testing Analytics Dashboard")

default_events = Path("ab_events.csv")
default_summary = Path("ab_summary.csv")

st.sidebar.header("Data Source")
events_file = st.sidebar.file_uploader("Upload ab_events.csv", type=["csv"])
summary_file = st.sidebar.file_uploader("Upload ab_summary.csv", type=["csv"])

if events_file is not None:
    events_df = pd.read_csv(events_file)
elif default_events.exists():
    events_df = pd.read_csv(default_events)
else:
    events_df = None

if summary_file is not None:
    summary_df = pd.read_csv(summary_file)
elif default_summary.exists():
    summary_df = pd.read_csv(default_summary)
else:
    summary_df = None

if summary_df is None:
    st.info("Run the simulation first with ab_testing_framework.py, or upload ab_summary.csv.")
    st.stop()

summary = summary_df.iloc[0].to_dict()

def pct(x: float) -> str:
    return f"{100 * float(x):.2f}%"

st.subheader("Experiment Outcome")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Winner", str(summary["winner"]))
col2.metric("P-value", f'{float(summary["p_value"]):.6f}')
col3.metric("Relative Uplift", f'{float(summary["relative_uplift_pct"]):.2f}%')
col4.metric(
    "95% CI (Absolute Diff)",
    f'[{100*float(summary["ci_low"]):.2f}%, {100*float(summary["ci_high"]):.2f}%]'
)

st.subheader("Traffic and Conversion Metrics")

metric_df = pd.DataFrame(
    {
        "Metric": [
            "Users",
            "Impressions",
            "Clicks",
            "Conversions",
            "CTR",
            "CVR",
            "Conversion Rate",
            "Revenue",
        ],
        "Control (A)": [
            int(summary["control_users"]),
            int(summary["control_impressions"]),
            int(summary["control_clicks"]),
            int(summary["control_conversions"]),
            pct(summary["control_ctr"]),
            pct(summary["control_cvr"]),
            pct(summary["control_conversion_rate"]),
            f'{float(summary["control_revenue"]):.2f}',
        ],
        "Treatment (B)": [
            int(summary["treatment_users"]),
            int(summary["treatment_impressions"]),
            int(summary["treatment_clicks"]),
            int(summary["treatment_conversions"]),
            pct(summary["treatment_ctr"]),
            pct(summary["treatment_cvr"]),
            pct(summary["treatment_conversion_rate"]),
            f'{float(summary["treatment_revenue"]):.2f}',
        ],
    }
)

st.dataframe(metric_df, use_container_width=True, hide_index=True)

chart_df = pd.DataFrame(
    {
        "Variant": ["Control", "Treatment"],
        "CTR": [float(summary["control_ctr"]), float(summary["treatment_ctr"])],
        "CVR": [float(summary["control_cvr"]), float(summary["treatment_cvr"])],
        "Conversion Rate": [
            float(summary["control_conversion_rate"]),
            float(summary["treatment_conversion_rate"]),
        ],
    }
).set_index("Variant")

st.subheader("Rate Comparison")
st.bar_chart(chart_df)

if events_df is not None:
    st.subheader("Sample Event-Level Data")
    st.dataframe(events_df.head(20), use_container_width=True, hide_index=True)

    if "variant" in events_df.columns and "conversions" in events_df.columns:
        st.subheader("Variant-Level Event Aggregates")
        agg = events_df.groupby("variant", as_index=False).agg(
            users=("user_id", "nunique"),
            impressions=("impressions", "sum"),
            clicks=("clicks", "sum"),
            conversions=("conversions", "sum"),
            revenue=("revenue", "sum") if "revenue" in events_df.columns else ("conversions", "sum"),
        )
        st.dataframe(agg, use_container_width=True, hide_index=True)

st.caption("Dashboard for A/B testing, uplift analysis, confidence intervals, and winner selection.")
