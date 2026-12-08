import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from modules.statistics_engine import descriptive_stats
from modules.data_processor import numeric_columns


def render(dataset):
    st.title("Network Statistical Analysis")
    data = dataset["combined"]
    if data is None:
        st.error("Dataset not loaded")
        return

    features = numeric_columns(data)
    if not features:
        st.warning("No numeric network features were detected.")
        return
    feature = st.selectbox("Select numerical network feature", features)
    values = pd.to_numeric(data[feature], errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
    stats = descriptive_stats(values)

    c1,c2,c3,c4,c5,c6,c7 = st.columns(7)
    cards = [("Count",f"{stats['count']:,}"),("Mean",f"{stats['mean']:.4f}"),("Median",f"{stats['median']:.4f}"),
             ("Mode",f"{stats['mode']:.4f}"),("Variance",f"{stats['variance']:.4f}"),
             ("Std. deviation",f"{stats['std']:.4f}"),("Range",f"{stats['minimum']:.2f}–{stats['maximum']:.2f}")]
    for column,(label,value) in zip((c1,c2,c3,c4,c5,c6,c7),cards):
        with column:
            card_class = "metric-card range-card" if label == "Range" else "metric-card"
            st.markdown(f'<div class="{card_class}"><small>{label}</small><strong>{value}</strong></div>',unsafe_allow_html=True)

    st.markdown('<div class="section-spacer"></div>', unsafe_allow_html=True)
    left, right = st.columns([3,2])
    with left:
        fig = px.histogram(
            values,
            nbins=100,
            range_x=(stats["minimum"], stats["maximum"]),
            title=f"Histogram: {feature}",
            labels={"value": feature, "count": "Frequency (log scale)"},
        )
        fig.update_traces(
            marker_color="#31c8df",
            marker_line_width=0,
            opacity=0.82,
            hovertemplate=f"{feature}: %{{x:.4f}}<br>Frequency: %{{y:,}}<extra></extra>",
        )
        fig.add_vline(x=stats["mean"], line_width=1.5, line_dash="dash", line_color="#31c8df", annotation_text="Mean")
        fig.add_vline(x=stats["median"], line_width=1.5, line_dash="dot", line_color="#a99cff", annotation_text="Median")
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0a1627",
            plot_bgcolor="#0a1627",
            height=420,
            showlegend=False,
            bargap=0.04,
            xaxis_title=feature,
            yaxis_title="Frequency (log scale)",
            yaxis={"type": "log", "rangemode": "tozero"},
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.box(y=values, title=f"Box Plot: {feature}", labels={"y":feature})
        fig.update_layout(template="plotly_dark", paper_bgcolor="#0a1627", plot_bgcolor="#0a1627", height=390)
        st.plotly_chart(fig, width="stretch")

    st.markdown("### Academic interpretation")
    st.write(f"**Mean**: the arithmetic average of {feature} across {stats['count']:,} valid observations.")
    st.write(f"**Median**: 50% of observations fall below {stats['median']:.4f}; it is less affected by extreme traffic values.")
    st.write(f"**Variance/Standard deviation**: variance is {stats['variance']:.4f} and standard deviation is {stats['std']:.4f}. A larger spread indicates greater variability in {feature}.")
    st.caption("Formulae: mean = Σx/n; median = middle ordered value; variance = Σ(x−mean)²/(n−1); standard deviation = √variance.")
