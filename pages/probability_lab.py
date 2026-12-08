import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.probability_engine import basic_probability, poisson_probability, poisson_values, normal_probability, normal_curve, conditional_probability


def render(dataset):
    st.title("Probability Laboratory")
    data = dataset["combined"]
    if data is None:
        st.error("Dataset not loaded")
        return

    tab1,tab2,tab3,tab4 = st.tabs(["Basic Probability","Poisson","Normal","Conditional Probability"])

    with tab1:
        st.subheader("Basic probability calculator")
        total = len(data)
        suspicious = int(pd.to_numeric(data["label"],errors="coerce").fillna(0).eq(1).sum())
        probability = basic_probability(suspicious,total)
        c1,c2,c3 = st.columns(3)
        c1.metric("Total observations",f"{total:,}")
        c2.metric("Attack-labelled observations",f"{suspicious:,}")
        c3.metric("P(Attack-labelled)",f"{probability:.6f}")
        st.write(f"P(A) = {suspicious} / {total} = {probability:.6f} ({probability*100:.2f}%)")
        st.caption("This is an empirical proportion, not a model-calibrated probability.")

    with tab2:
        st.subheader("Poisson distribution")
        lam = st.number_input("Lambda (mean event count)",min_value=0.0,value=3.0,step=0.1)
        events = st.number_input("Number of events",min_value=0,value=2,step=1)
        probability = poisson_probability(lam,int(events))
        st.metric("P(X = k)",f"{probability:.8f}")
        st.write("Assumptions: independent events, constant average rate, and counts of rare events in a fixed interval.")
        st.caption("Poisson is appropriate for count data. UNSW-NB15 session records are not necessarily independent event occurrences.")
        x,y = poisson_values(lam,30)
        fig = go.Figure(go.Bar(x=x,y=y,name="P(X=k)"))
        fig.update_layout(template="plotly_dark",paper_bgcolor="#0a1627",plot_bgcolor="#0a1627",title="Poisson Probability Mass Function",xaxis_title="Events (k)",yaxis_title="Probability")
        st.plotly_chart(fig,width="stretch")

    with tab3:
        st.subheader("Normal distribution")
        feature = st.selectbox("Dataset feature for empirical mean", [c for c in data.select_dtypes(include="number").columns if c.lower()!="label"])
        values = pd.to_numeric(data[feature],errors="coerce").dropna()
        mean = float(values.mean())
        std = float(values.std(ddof=1))
        c1,c2 = st.columns(2)
        c1.number_input("Mean",value=mean,disabled=True)
        c2.number_input("Standard deviation",value=std,disabled=True)
        observation = st.number_input("Observation value",value=mean)
        result = normal_probability(mean,std,float(observation))
        c1,c2,c3 = st.columns(3)
        c1.metric("P(X <= x)",f"{result['left']:.6f}")
        c2.metric("P(X > x)",f"{result['right']:.6f}")
        c3.metric("Tail approximation",f"{result['outside']:.6f}")
        x,y = normal_curve(mean,std)
        fig = go.Figure(go.Scatter(x=x,y=y,mode="lines",fill="tozeroy",name="Normal density"))
        fig.add_vline(x=float(observation),line_color="#31c8df",annotation_text="Observation")
        fig.update_layout(template="plotly_dark",paper_bgcolor="#0a1627",plot_bgcolor="#0a1627",title=f"Normal Distribution for {feature}",xaxis_title=feature,yaxis_title="Density")
        st.plotly_chart(fig,width="stretch")
        st.caption("Normal approximation is most defensible for approximately symmetric, continuous measurements. Heavy-tailed or multimodal features may violate this assumption.")

    with tab4:
        st.subheader("Conditional probability")
        numeric = [c for c in data.select_dtypes(include="number").columns if c.lower() not in {"label","id"}]
        indicator = st.selectbox("Network indicator",numeric)
        values = pd.to_numeric(data[indicator],errors="coerce")
        q25 = float(values.quantile(.25)); q75 = float(values.quantile(.75))
        rule = st.radio("Indicator condition", ["Above Q3 threshold", "Below Q1 threshold"],horizontal=True)
        threshold = q75 if rule == "Above Q3 threshold" else q25
        condition = values >= threshold if rule == "Above Q3 threshold" else values <= threshold
        actual = pd.to_numeric(data["label"],errors="coerce").fillna(0)
        condition_count = int(condition.sum())
        joint_count = int((condition & actual.eq(1)).sum())
        probability = conditional_probability(len(data),condition_count,joint_count)
        c1,c2,c3 = st.columns(3)
        c1.metric("P(Attack | Indicator)",f"{probability:.6f}")
        c2.metric("Indicator count",f"{condition_count:,}")
        c3.metric("Attack and indicator",f"{joint_count:,}")
        st.write(f"P(Attack | {indicator} threshold) = {joint_count} / {condition_count} = {probability:.6f}")
        st.write(f"Selected threshold: {threshold:.4f}; Q1={q25:.4f}, Q3={q75:.4f}")
