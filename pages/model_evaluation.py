import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.anomaly_detection import detect_zscore
from modules.data_processor import numeric_columns
from modules.evaluation import evaluate


def render(dataset):
    st.title("Statistical Model Evaluation")
    testing = dataset["testing"]
    if testing is None:
        st.error("UNSW_NB15_testing-set.csv is required for evaluation.")
        return

    features = numeric_columns(testing)
    if not features:
        st.warning("No numeric features available.")
        return
    feature = st.selectbox("Detection feature",features)
    threshold = st.slider("Prediction threshold (absolute z-score)",1.0,5.0,2.0,.1)
    result = detect_zscore(testing,feature,threshold,threshold)
    predicted = (result["z_score"].abs() >= threshold).astype(int).tolist()
    actual = pd.to_numeric(testing["label"],errors="coerce").fillna(0).astype(int).tolist()
    metrics = evaluate(actual,predicted)

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Accuracy",f"{metrics['accuracy']:.4f}")
    c2.metric("Precision",f"{metrics['precision']:.4f}")
    c3.metric("Recall",f"{metrics['recall']:.4f}")
    c4.metric("FPR",f"{metrics['false_positive_rate']:.4f}")
    c5.metric("FP / FN",f"{metrics['fp']:,} / {metrics['fn']:,}")

    matrix = np.array(metrics["matrix"])
    fig = go.Figure(go.Heatmap(z=matrix,x=["Predicted Normal","Predicted Attack"],y=["Actual Normal","Actual Attack"],text=matrix,texttemplate="%{text}",colorscale=[[0,"#0d2238"],[1,"#31c8df"]],showscale=False))
    fig.update_layout(template="plotly_dark",paper_bgcolor="#0a1627",plot_bgcolor="#0a1627",title="Confusion Matrix",height=410)
    st.plotly_chart(fig,width="stretch")

    st.markdown("### Evaluation interpretation")
    st.write(f"True negatives: {metrics['tn']:,}; False positives: {metrics['fp']:,}; False negatives: {metrics['fn']:,}; True positives: {metrics['tp']:,}.")
    st.caption("Accuracy = (TP+TN)/Total | Precision = TP/(TP+FP) | Recall = TP/(TP+FN) | FPR = FP/(FP+TN)")
    st.info("These metrics evaluate a transparent z-score rule against original dataset labels. No predictive model was trained and no machine-learning algorithm is used.")
