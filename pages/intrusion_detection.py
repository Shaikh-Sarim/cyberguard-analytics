import plotly.express as px
import streamlit as st

from modules.anomaly_detection import detect_zscore
from modules.data_processor import numeric_columns


def render(dataset):
    st.title("Statistical Intrusion Detection")
    data = dataset["combined"]
    if data is None:
        st.error("Dataset not loaded")
        return

    features = numeric_columns(data)
    if not features:
        st.warning("No numeric features available for z-score detection.")
        return

    c1,c2,c3 = st.columns([3,1,1])
    with c1:
        feature = st.selectbox("Numerical network feature",features)
    with c2:
        warning = st.number_input("Warning |z|",min_value=0.1,max_value=10.0,value=2.0,step=.1)
    with c3:
        anomaly = st.number_input("High anomaly |z|",min_value=0.1,max_value=10.0,value=3.0,step=.1)
    if anomaly < warning:
        st.warning("High-anomaly threshold should be greater than or equal to the warning threshold.")

    result = detect_zscore(data,feature,warning,anomaly)
    categories = result["category"].value_counts()
    c1,c2,c3 = st.columns(3)
    c1.metric("Normal",f"{int(categories.get('Normal',0)):,}")
    c2.metric("Warning",f"{int(categories.get('Warning',0)):,}")
    c3.metric("High Anomaly",f"{int(categories.get('High Anomaly',0)):,}")

    left,right = st.columns([2,1])
    with left:
        fig = px.histogram(result,x="z_score",nbins=80,color="category",title=f"Z-Score Distribution: {feature}",barmode="overlay",opacity=.75)
        fig.update_layout(template="plotly_dark",paper_bgcolor="#0a1627",plot_bgcolor="#0a1627",height=400)
        st.plotly_chart(fig,width="stretch")
    with right:
        fig = px.scatter(result,x="z_score",y="actual_value",color="category",title="Z-Score vs Feature Value",hover_data=["session_id","reason"])
        fig.update_layout(template="plotly_dark",paper_bgcolor="#0a1627",plot_bgcolor="#0a1627",height=400)
        st.plotly_chart(fig,width="stretch")

    st.markdown("### Statistical detection results")
    st.caption("A high z-score is a statistical anomaly, not a confirmed cyberattack. It may indicate unusual traffic requiring review.")
    suspicious = result[result["category"] != "Normal"].sort_values("z_score",key=lambda s:s.abs(),ascending=False)
    st.dataframe(suspicious.head(100),width="stretch",hide_index=True)
