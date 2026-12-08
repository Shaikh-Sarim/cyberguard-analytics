import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.anomaly_detection import detect_zscore
from modules.data_processor import numeric_columns


def metric_card(label, value, tone=""):
    st.markdown(f'<div class="metric-card"><small>{label}</small><strong class="{tone}">{value}</strong></div>', unsafe_allow_html=True)


def render(dataset):
    st.title("Security Operations Dashboard")
    st.caption("Live statistical view of the loaded UNSW-NB15 observations")
    data = dataset["combined"]
    if data is None:
        st.error("Dataset not loaded")
        st.info("Place the two authentic UNSW_NB15 CSV files in the data folder or upload them from the sidebar.")
        st.markdown("Required files:\n- UNSW_NB15_training-set.csv\n- UNSW_NB15_testing-set.csv")
        return

    labels = pd.to_numeric(data["label"], errors="coerce").fillna(0).astype(int)
    numeric = numeric_columns(data)
    suspicious = 0
    if numeric:
        z_feature = numeric[0]
        detected = detect_zscore(data, z_feature, 2.0, 3.0)
        suspicious = int(detected["category"].ne("Normal").sum())

    c1,c2,c3,c4,c5 = st.columns(5)
    with c1: metric_card("Network sessions", f"{len(data):,}")
    with c2: metric_card("Normal sessions", f"{int((labels == 0).sum()) :,}")
    with c3: metric_card("Attack-labelled", f"{int((labels == 1).sum()) :,}")
    with c4: metric_card("Suspicious detected", f"{suspicious:,}", "status-warn")
    with c5: metric_card("Suspicious percentage", f"{100*suspicious/len(data):.2f}%")

    st.markdown("### Network activity")
    left, right = st.columns([2,1])
    with left:
        time_col = next((c for c in ("stime","ltime","dur") if c in data.columns), None)
        if time_col:
            times = pd.to_numeric(data[time_col], errors="coerce")
            if time_col in ("stime","ltime"):
                index = pd.to_datetime(times, unit="s", errors="coerce")
            else:
                index = times
            chart = pd.DataFrame({"index": index, "observations": 1}).dropna()
            chart = chart.groupby("index").count().reset_index()
            fig = px.line(chart, x="index", y="observations", title="Network Traffic Over Time")
        else:
            chart = data.groupby(data.index//max(1,len(data)//100)).size().reset_index(name="observations")
            fig = px.line(chart, x="index", y="observations", title="Network Traffic Observation Density")
        fig.update_layout(template="plotly_dark", paper_bgcolor="#0a1627", plot_bgcolor="#0a1627", height=330)
        st.plotly_chart(fig, width="stretch")

    with right:
        counts = labels.map({0:"Normal",1:"Attack-labelled"}).value_counts()
        fig = px.pie(values=counts.values, names=counts.index, hole=.68, title="Normal vs Attack-labelled")
        fig.update_layout(template="plotly_dark", paper_bgcolor="#0a1627", plot_bgcolor="#0a1627", height=330)
        st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        if "attack_cat" in data:
            counts = data["attack_cat"].fillna("Unknown").value_counts().head(10)
            fig = px.bar(x=counts.values, y=counts.index, orientation="h", title="Attack Category Distribution", labels={"x":"Sessions","y":"Category"})
            fig.update_layout(template="plotly_dark", paper_bgcolor="#0a1627", plot_bgcolor="#0a1627", height=340, yaxis={"categoryorder":"total ascending"})
            st.plotly_chart(fig, width="stretch")
    with right:
        if numeric:
            feature = st.selectbox("Activity distribution feature", numeric, key="dashboard_feature")
            fig = px.histogram(data, x=feature, nbins=50, title=f"Distribution of {feature}", color_discrete_sequence=["#31c8df"])
            fig.update_layout(template="plotly_dark", paper_bgcolor="#0a1627", plot_bgcolor="#0a1627", height=340)
            st.plotly_chart(fig, width="stretch")

    st.markdown("### Recent suspicious sessions")
    if numeric:
        recent = detected.sort_values("z_score", key=lambda s: s.abs(), ascending=False).head(15)
        st.dataframe(recent, width="stretch", hide_index=True)
