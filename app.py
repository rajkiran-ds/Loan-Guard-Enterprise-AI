"""
app.py
------
LoanGuard Enterprise AI - Main Entry Point.
Features a redesigned, enterprise-grade UI with categorized navigation.
"""
import streamlit as st
import json
from pathlib import Path
import pandas as pd

# 1. PAGE CONFIG MUST BE THE FIRST STREAMLIT COMMAND
st.set_page_config(
    page_title="LoanGuard Enterprise AI",
    page_icon="ðŸ¦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. CUSTOM CSS (Forces Light Theme & Professional Look)
st.markdown("""
<style>
    /* Force white background and dark text */
    .stApp { background-color: #F8F9FA !important; }
    [data-testid="stSidebar"] { background-color: #FFFFFF !important; border-right: 1px solid #E5E7EB; }
    h1, h2, h3, h4, h5, h6, p, span, div { color: #1F2937 !important; }
    
    /* Style the KPI Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    div[data-testid="stMetric"] label { color: #6B7280 !important; }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] { color: #111827 !important; font-weight: bold; }
    
    /* Style Navigation links */
    [data-testid="stSidebarNav"] { padding-top: 1rem; }
    [data-testid="stSidebarNav"] span { font-weight: 500; }
</style>
""", unsafe_allow_html=True)

# 3. DEFINE THE PAGE NAVIGATION
# This groups your existing pages logically for the interviewer
pages = {
    "ðŸ¦ Customer Portal": [
        st.Page("app_pages/2_Apply_for_Loan.py", title="Apply for Loan", icon="ðŸ“"),
        st.Page("app_pages/1_Upload_Documents.py", title="Upload Documents", icon="ðŸ“„"),
        st.Page("app_pages/3_AI_Assistant.py", title="AI Policy Assistant", icon="ðŸ’¬"),
    ],
    "ðŸ›¡ï¸ Underwriter Portal": [
        st.Page("app_pages/4_Risk_Dashboard.py", title="Risk Dashboard", icon="ðŸ“Š"),
        st.Page("app_pages/5_Approval_Report.py", title="Approval Reports", icon="ðŸ“‘"),
    ],
    "âš™ï¸ System Admin": [
        st.Page("app_pages/6_System_Health.py", title="Observability & Health", icon="âš¡"),
    ]
}

# Create the navigation instance
pg = st.navigation(pages)

# Add a custom sidebar header
with st.sidebar:
    st.image("https://img.icons8.com/color/96/bank-building.png", width=50)
    st.title("LoanGuard AI")
    st.caption("Enterprise Credit Underwriting")
    st.divider()

# Run the selected page
pg.run()

# 4. EXECUTIVE DASHBOARD (Only shows on the Home page)
if pg.title == "Home":
    st.title("Welcome to LoanGuard Enterprise AI ðŸ¦")
    st.markdown("### Intelligent Personal Loan Origination System")
    st.info("ðŸ‘ˆ Use the sidebar to navigate to the Customer Portal, Underwriter Dashboard, or System Health.")
    
    st.divider()
    st.subheader("ðŸ›¡ï¸ Real-Time AI Observability")
    
    log_file = Path("data/telemetry_logs.jsonl")
    if log_file.exists():
        try:
            logs = []
            with open(log_file, "r") as f:
                for line in f:
                    logs.append(json.loads(line))
            
            if logs:
                df = pd.DataFrame(logs)
                total_queries = len(df)
                cache_hits = df["cache_hit"].sum()
                guardrails_blocked = df["guardrail_triggered"].sum()
                
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Total AI Interactions", total_queries)
                col2.metric("Semantic Cache Hits", cache_hits, delta="Saved LLM Cost", delta_color="normal")
                col3.metric("Guardrails Triggered", guardrails_blocked, delta="Blocked Attacks", delta_color="inverse")
                col4.metric("System Status", "ðŸŸ¢ Healthy")
            else:
                st.info("No telemetry data yet. Visit the AI Assistant to generate data.")
        except Exception as e:
            st.error(f"Could not load telemetry data: {e}")
    else:
         st.info("No telemetry data yet. Visit the AI Assistant to generate data.")

    st.divider()
    st.subheader("Architecture Overview")
    st.markdown("""
    - **Customer Portal:** Multi-lingual RAG assistant and OCR document parsing.
    - **Underwriter Portal:** PyTorch MLP risk scoring + deterministic rule engine.
    - **Safety & Observability:** Input/Output guardrails, Semantic Cache, LangSmith tracing, and local telemetry.
    """)
