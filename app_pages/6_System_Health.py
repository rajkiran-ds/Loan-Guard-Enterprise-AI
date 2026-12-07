import streamlit as st
import pandas as pd
import json
from pathlib import Path
import time

auto_refresh = st.sidebar.toggle("⏱️ Auto-Refresh (Every 3s)", value=False)
if auto_refresh:
    time.sleep(3)
    st.rerun()

st.title("📊 System Observability & Health")
st.write("This dashboard tracks real-time metrics for the RAG pipeline, including Semantic Cache performance and Guardrail interventions.")

# Define the log file path
log_file = Path("data/telemetry_logs.jsonl")

# Add a refresh button to manually pull the latest data
col1, col2 = st.columns([3, 1])
with col1:
    st.caption(f"Looking for logs at: `{log_file.absolute()}`")
with col2:
    if st.button("🔄 Refresh Data", use_container_width=True):
        st.rerun()

st.divider()

# --- DASHBOARD RENDERING ---
if not log_file.exists():
    st.info("👋 No telemetry data recorded yet. Go to the **AI Assistant** tab, ask a question, then come back here.")
else:
    logs = []
    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            try:
                logs.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # Skip corrupted lines
            
    if not logs:
        st.info("Log file is empty. Ask some questions in the AI Assistant first!")
    else:
        df = pd.DataFrame(logs)
        
        # Ensure all columns exist (in case older logs don't have them)
        for col in ["cache_hit", "guardrail_triggered", "latency_ms"]:
            if col not in df.columns:
                df[col] = False if "hit" in col or "triggered" in col else 0.0

        total_queries = len(df)
        cache_hits = df["cache_hit"].sum()
        guardrails_blocked = df["guardrail_triggered"].sum()
        avg_latency = df["latency_ms"].mean()

        # KPI Cards
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Queries", total_queries)
        col2.metric("Semantic Cache Hits", cache_hits, help="Queries answered instantly without calling the LLM")
        col3.metric("Guardrails Blocked", guardrails_blocked, help="Malicious or off-topic queries blocked")
        col4.metric("Avg Latency", f"{avg_latency:.0f} ms")

        st.divider()
        st.subheader("Recent Query Activity")
        
        # Format the dataframe for better display
        display_df = df.copy()
        display_df["cache_hit"] = display_df["cache_hit"].apply(lambda x: "✅ Hit" if x else "❌ Miss")
        display_df["guardrail_triggered"] = display_df["guardrail_triggered"].apply(lambda x: "🚫 Blocked" if x else "Passed")
        
        # Reorder columns for better readability
        cols = ["timestamp", "query", "cache_hit", "guardrail_triggered", "latency_ms"]
        existing_cols = [c for c in cols if c in display_df.columns]
        
        st.dataframe(display_df[existing_cols].tail(15), use_container_width=True)