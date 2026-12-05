"""LLM Benchmark & Cost Tracker (L3-12)."""

from dataclasses import asdict
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from evaluator import (
    LIVE_MODELS,
    PROVIDER_ENDPOINTS,
    generate_benchmark_dataset,
    run_live_eval,
    save_results,
)

# Load Streamlit Cloud secrets into env if available
try:
    for key in ("OPENROUTER_API_KEY", "GROQ_API_KEY"):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

st.set_page_config(page_title="LLM Benchmark & Cost Tracker", layout="wide")


@st.cache_data
def get_baseline_data() -> pd.DataFrame:
    folder = Path(__file__).parent
    csv_file = folder / "benchmark_results.csv"
    if not csv_file.exists():
        save_results(generate_benchmark_dataset(), folder)
    return pd.read_csv(csv_file)


if "live_records" not in st.session_state:
    st.session_state.live_records = []
if "last_arena_outputs" not in st.session_state:
    st.session_state.last_arena_outputs = []

base_df = get_baseline_data()

with st.sidebar:
    st.header("Filters")
    view_mode = st.radio(
        "Data Source",
        ["Baseline + Live", "Live Only", "Baseline Only"],
        index=0,
    )

    if view_mode == "Live Only" and st.session_state.live_records:
        df = pd.DataFrame(st.session_state.live_records)
    elif view_mode == "Baseline + Live" and st.session_state.live_records:
        df = pd.concat([base_df, pd.DataFrame(st.session_state.live_records)], ignore_index=True)
    else:
        if view_mode == "Live Only" and not st.session_state.live_records:
            st.caption("No live runs yet. Showing baseline data.")
        df = base_df

    if st.session_state.live_records:
        if st.button(f"Reset Live Runs ({len(st.session_state.live_records)})", use_container_width=True):
            st.session_state.live_records = []
            st.session_state.last_arena_outputs = []
            st.rerun()

    tasks = sorted(df["task"].unique())
    models = sorted(df["model"].unique())
    picked_tasks = st.multiselect("Tasks", options=tasks, default=tasks)
    picked_models = st.multiselect("Models", options=models, default=models)

    st.divider()
    st.subheader("API Keys (Optional)")
    groq_key = st.text_input("Groq API Key", type="password", value=os.getenv("GROQ_API_KEY", ""))
    or_key = st.text_input("OpenRouter API Key", type="password", value=os.getenv("OPENROUTER_API_KEY", ""))
    if groq_key:
        os.environ["GROQ_API_KEY"] = groq_key
    if or_key:
        os.environ["OPENROUTER_API_KEY"] = or_key

st.title("LLM Benchmark & Cost Tracker")
st.caption("Side-by-side latency, throughput, token cost, and quality across Groq and OpenRouter models.")

filtered = df[df["task"].isin(picked_tasks) & df["model"].isin(picked_models)]
if filtered.empty:
    st.warning("Pick at least one task and one model from the sidebar.")
    st.stop()

summary = filtered.groupby("model", as_index=False).agg(
    avg_latency=("latency_ms", "mean"),
    avg_tps=("tokens_per_sec", "mean"),
    total_cost=("cost_usd", "sum"),
    avg_quality=("quality_score", "mean"),
)

top_q = summary.loc[summary["avg_quality"].idxmax()]
fastest = summary.loc[summary["avg_latency"].idxmin()]
cheapest = summary.loc[summary["total_cost"].idxmin()]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Highest Quality", top_q["model"], f"{top_q['avg_quality']:.2f} / 10")
m2.metric("Fastest Response", fastest["model"], f"{fastest['avg_latency']:.0f} ms")
m3.metric("Lowest Cost", cheapest["model"], f"${cheapest['total_cost']:.5f}")
m4.metric("Avg Throughput", f"{filtered['tokens_per_sec'].mean():.1f} tok/s", f"{filtered['model'].nunique()} models")

st.divider()

tab_overview, tab_arena, tab_cost = st.tabs(["Overview", "Live Arena", "Cost Estimator & Data"])

with tab_overview:
    left, right = st.columns(2)

    with left:
        fig_pareto = px.scatter(
            summary,
            x="total_cost",
            y="avg_quality",
            size="avg_tps",
            color="model",
            text="model",
            title="Cost vs. Quality",
            labels={"total_cost": "Eval Cost (USD)", "avg_quality": "Quality (0-10)"},
        )
        fig_pareto.update_traces(textposition="top center")
        fig_pareto.update_layout(showlegend=False, height=380, margin=dict(t=40, b=25))
        st.plotly_chart(fig_pareto, use_container_width=True)

    with right:
        fig_speed = px.bar(
            summary.sort_values("avg_latency"),
            x="avg_latency",
            y="model",
            orientation="h",
            color="avg_tps",
            color_continuous_scale="Blues",
            title="Latency (ms) & Throughput (tok/s)",
            labels={"avg_latency": "Avg Latency (ms)", "model": "", "avg_tps": "tok/s"},
        )
        fig_speed.update_layout(height=380, margin=dict(t=40, b=25))
        st.plotly_chart(fig_speed, use_container_width=True)

    r_left, r_right = st.columns([1.1, 1])

    with r_left:
        fig_radar = go.Figure()
        for m in sorted(filtered["model"].unique()):
            sub = filtered[filtered["model"] == m].groupby("task")["quality_score"].mean()
            order = [t for t in tasks if t in sub.index]
            vals = [sub[t] for t in order]
            if order:
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=vals + [vals[0]],
                        theta=order + [order[0]],
                        fill="toself",
                        name=m,
                        opacity=0.6,
                    )
                )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[7, 10])),
            title="Quality by Task",
            height=360,
            margin=dict(t=45, b=25),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with r_right:
        st.subheader("Task Breakdown")
        pivot = filtered.pivot_table(index="model", columns="task", values="quality_score", aggfunc="mean")
        st.dataframe(pivot.style.format("{:.2f}").highlight_max(axis=0), use_container_width=True)

with tab_arena:
    st.write("Test the same prompt across Groq and OpenRouter models side by side.")

    choices = []
    choice_map = {}
    for prov, (_, env_var) in PROVIDER_ENDPOINTS.items():
        has_key = bool(os.getenv(env_var, "").strip())
        for m in LIVE_MODELS[prov]:
            label = f"{prov} | {m}"
            choices.append(label)
            choice_map[label] = (prov, m, has_key)

    defaults = [lbl for lbl in choices if choice_map[lbl][2]][:3] or choices[:2]
    picked_live = st.multiselect("Models to Compare", options=choices, default=defaults)

    missing = {PROVIDER_ENDPOINTS[choice_map[lbl][0]][1] for lbl in picked_live if not choice_map[lbl][2]}
    if missing:
        st.info(f"Add {', '.join(sorted(missing))} in the sidebar to run those models.")

    arena_task = st.selectbox("Task Type", ["Reasoning", "Coding", "Summarization", "Extraction"])
    arena_prompt = st.text_area(
        "Prompt",
        value="Explain the trade-off between latency and accuracy in RAG systems in 3 concise bullet points.",
        height=90,
    )

    if st.button("Run Comparison", disabled=not (picked_live and arena_prompt.strip() and not missing)):
        results = []
        for lbl in picked_live:
            prov, model_id, _ = choice_map[lbl]
            with st.spinner(f"Running {lbl}..."):
                try:
                    rec, out_text = run_live_eval(prov, model_id, arena_prompt, task=arena_task)
                    st.session_state.live_records.append(asdict(rec))
                    results.append({"model": lbl, "rec": asdict(rec), "text": out_text, "error": ""})
                except Exception as exc:
                    results.append({"model": lbl, "rec": None, "text": "", "error": str(exc)})
        st.session_state.last_arena_outputs = results
        st.rerun()

    if st.session_state.last_arena_outputs:
        st.success(f"Recorded {len(st.session_state.live_records)} live run(s). Switch 'Data Source' in the sidebar to 'Live Only' to isolate them on the main charts.")
        cols = st.columns(len(st.session_state.last_arena_outputs))
        for col, item in zip(cols, st.session_state.last_arena_outputs):
            with col:
                if item["error"]:
                    st.error(f"{item['model']}: {item['error']}")
                else:
                    r = item["rec"]
                    st.markdown(f"**{item['model']}**")
                    st.caption(
                        f"{r['latency_ms']} ms | {r['tokens_per_sec']} tok/s | "
                        f"${r['cost_usd']:.6f} | {r['quality_score']}/10"
                    )
                    st.write(item["text"])

with tab_cost:
    daily_reqs = st.slider("Daily Requests", min_value=100, max_value=50000, value=2000, step=100)
    monthly = filtered.groupby("model", as_index=False)["cost_usd"].mean()
    monthly["monthly_usd"] = (monthly["cost_usd"] * daily_reqs * 30).round(2)

    fig_monthly = px.bar(
        monthly.sort_values("monthly_usd"),
        x="model",
        y="monthly_usd",
        color="model",
        text="monthly_usd",
        title=f"Estimated Monthly Cost at {daily_reqs:,} Requests/Day (USD)",
        labels={"monthly_usd": "Monthly Cost (USD)", "model": "Model"},
    )
    fig_monthly.update_traces(texttemplate="$%{text:.2f}", textposition="outside")
    fig_monthly.update_layout(showlegend=False, height=360)
    st.plotly_chart(fig_monthly, use_container_width=True)

    st.subheader("Raw Records")
    st.dataframe(filtered, use_container_width=True)
    st.download_button(
        "Download CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="llm_benchmark.csv",
        mime="text/csv",
    )
