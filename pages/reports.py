import io
import pandas as pd
import plotly.express as px
import streamlit as st

from modules.data_processor import missing_report


def render(dataset):
    st.title("Dataset Explorer & Reports")
    data = dataset["combined"]

    st.markdown("### Data source status")
    c1,c2,c3 = st.columns(3)
    c1.metric("Training file", "Loaded" if dataset["training"] is not None else "Not loaded")
    c2.metric("Testing file", "Loaded" if dataset["testing"] is not None else "Not loaded")
    c3.metric("Combined records", f"{len(data):,}" if data is not None else "0")

    if data is None:
        st.error("Genuine UNSW-NB15 files are not loaded. No data is displayed or generated.")
        st.info("Place UNSW_NB15_training-set.csv and UNSW_NB15_testing-set.csv in the data folder.")
        return

    tab1,tab2,tab3 = st.tabs(["Preview","Schema & Missing Values","Distribution & Export"])
    with tab1:
        st.dataframe(data.head(100),width="stretch")
    with tab2:
        schema = pd.DataFrame({"Column":data.columns,"Type":[str(dtype) for dtype in data.dtypes],"Non-Null":data.notna().sum().values})
        st.dataframe(schema,width="stretch",hide_index=True)
        st.markdown("#### Missing values")
        st.dataframe(missing_report(data).head(100),width="stretch",hide_index=True)
    with tab3:
        left,right = st.columns(2)
        with left:
            counts = pd.to_numeric(data["label"],errors="coerce").fillna(0).map({0:"Normal",1:"Attack"}).value_counts()
            fig = px.bar(x=counts.index,y=counts.values,title="Normal vs Attack",labels={"x":"Class","y":"Records"})
            fig.update_layout(template="plotly_dark",paper_bgcolor="#0a1627",plot_bgcolor="#0a1627")
            st.plotly_chart(fig,width="stretch")
        with right:
            counts = data["attack_cat"].fillna("Unknown").value_counts().head(12)
            fig = px.bar(x=counts.index,y=counts.values,title="Attack Category Distribution",labels={"x":"Category","y":"Records"})
            fig.update_layout(template="plotly_dark",paper_bgcolor="#0a1627",plot_bgcolor="#0a1627",xaxis={"tickangle":-35})
            st.plotly_chart(fig,width="stretch")

        csv_buffer = io.StringIO()
        data.head(10000).to_csv(csv_buffer,index=False)
        st.download_button("Download analysis preview (CSV)",csv_buffer.getvalue(),file_name="cyberguard_analysis_preview.csv",mime="text/csv",width="stretch")

        report = f"""CYBERGUARD ANALYTICS - DATASET REPORT

Dataset: UNSW-NB15
Training file loaded: {dataset['training'] is not None}
Testing file loaded: {dataset['testing'] is not None}
Combined observations: {len(data):,}
Attack-labelled observations: {int(pd.to_numeric(data['label'],errors='coerce').fillna(0).eq(1).sum()) :,}
Normal observations: {int(pd.to_numeric(data['label'],errors='coerce').fillna(0).eq(0).sum()) :,}

Method: Probability and traditional statistical analysis
No AI or machine-learning model is used.
"""
        st.download_button("Download text report",report,file_name="cyberguard_report.txt",mime="text/plain",width="stretch")
