"""Interactive Streamlit Dashboard for L3-12 Model Evaluation."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from evaluator import generate_benchmark_dataset, save_results

st.set_page_config(page_title="OS3 LLM Evaluation Dashboard", layout="wide")
st.title("LLM Model Evaluation Dashboard (L3-12)")
st.caption("Comparing Latency, Cost, and Quality across Public & Local LLMs")

data_path = Path(__file__).parent / "benchmark_results.csv"
if not data_path.exists():
    save_results(generate_benchmark_dataset(), Path(__file__).parent)

df = pd.read_csv(data_path)

# Sidebar filters
selected_tasks = st.sidebar.multiselect("Filter by Task", options=sorted(df["task"].unique()), default=sorted(df["task"].unique()))
selected_models = st.sidebar.multiselect("Filter by Model", options=sorted(df["model"].unique()), default=sorted(df["model"].unique()))

filtered = df[df["task"].isin(selected_tasks) & df["model"].isin(selected_models)]

# KPI Row
col1, col2, col3, col4 = st.columns(4)
col1.metric("Models Evaluated", filtered["model"].nunique())
col2.metric("Avg Latency (ms)", f"{filtered['latency_ms'].mean():.0f}")
col3.metric("Total Eval Cost ($)", f"${filtered['cost_usd'].sum():.5f}")
col4.metric("Avg Quality Score", f"{filtered['quality_score'].mean():.2f} / 10")

st.divider()

left, right = st.columns(2)
with left:
    fig_scatter = px.scatter(
        filtered,
        x="latency_ms",
        y="quality_score",
        color="model",
        symbol="task",
        size="completion_tokens",
        title="Latency vs. Quality Score",
        labels={"latency_ms": "Latency (ms)", "quality_score": "Quality Score (0-10)"},
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with right:
    cost_by_model = filtered.groupby("model", as_index=False)["cost_usd"].sum()
    fig_cost = px.bar(
        cost_by_model,
        x="model",
        y="cost_usd",
        color="model",
        title="Total Evaluation Cost by Model (USD)",
        labels={"cost_usd": "Cost (USD)", "model": "Model"},
    )
    st.plotly_chart(fig_cost, use_container_width=True)

st.subheader("Per-Task Quality Comparison")
pivot = filtered.pivot_table(index="model", columns="task", values="quality_score", aggfunc="mean")
st.dataframe(pivot.style.highlight_max(axis=0), use_container_width=True)

st.subheader("Raw Evaluation Records")
st.dataframe(filtered, use_container_width=True)
