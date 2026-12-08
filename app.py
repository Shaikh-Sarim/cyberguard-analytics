from pathlib import Path
import streamlit as st

from modules.data_processor import load_local_dataset

st.set_page_config(page_title="CyberGuard Analytics", page_icon="", layout="wide", initial_sidebar_state="expanded")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

css_file = BASE_DIR / "assets" / "styles.css"
if css_file.exists():
    st.markdown(f"<style>{css_file.read_text()}</style>", unsafe_allow_html=True)

if "dataset" not in st.session_state:
    st.session_state.dataset = load_local_dataset(DATA_DIR)

st.sidebar.markdown("### CYBERGUARD ANALYTICS")
st.sidebar.caption("Probability & Statistical Network Analysis")
page = st.sidebar.radio("Workspace", [
    "Main Dashboard", "Network Statistical Analysis", "Probability Laboratory",
    "Intrusion Detection", "Statistical Model Evaluation", "Dataset Explorer & Reports"
])

if st.sidebar.button("Reload local files", width="stretch"):
    st.session_state.dataset = load_local_dataset(DATA_DIR)
    st.rerun()

loaded = st.session_state.dataset["combined"] is not None
st.sidebar.markdown("---")
st.sidebar.markdown("**DATA STATUS**")
if loaded:
    st.sidebar.success("UNSW-NB15 loaded")
else:
    st.sidebar.warning("Dataset not loaded")

if page == "Main Dashboard":
    from pages.dashboard import render
elif page == "Network Statistical Analysis":
    from pages.traffic_analysis import render
elif page == "Probability Laboratory":
    from pages.probability_lab import render
elif page == "Intrusion Detection":
    from pages.intrusion_detection import render
elif page == "Statistical Model Evaluation":
    from pages.model_evaluation import render
else:
    from pages.reports import render

render(st.session_state.dataset)

st.markdown("---")
st.caption("CYBERGUARD ANALYTICS  •  Developed by Shaikh Sarim")
