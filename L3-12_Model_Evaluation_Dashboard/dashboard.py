"""Executive Multi-LLM Evaluation Dashboard for L3-12 (Lightweight & Emoji-Free)."""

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

# Sync Streamlit Cloud Secrets into env vars if deployed
try:
    for key in ("OPENROUTER_API_KEY", "GROQ_API_KEY"):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

st.set_page_config(
    page_title="LLM Model Evaluation Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .eval-hero {
        padding: 1.2rem 1.5rem;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(56,189,248,0.14), rgba(99,102,241,0.14));
        border: 1px solid rgba(148,163,184,0.22);
        margin-bottom: 1.1rem;
    }
    .eval-hero h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .eval-hero p {
        margin: 0.35rem 0 0.7rem 0;
        opacity: 0.85;
        font-size: 0.94rem;
    }
    .pill-row { display: flex; flex-wrap: wrap; gap: 0.45rem; }
    .pill {
        display: inline-block;
        padding: 0.18rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 500;
        background: rgba(56,189,248,0.16);
        border: 1px solid rgba(56,189,248,0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_benchmark_df() -> pd.DataFrame:
    """Load or generate the reproducible multi-LLM benchmark CSV."""
    base_dir = Path(__file__).parent
    csv_path = base_dir / "benchmark_results.csv"
    if not csv_path.exists():
        save_results(generate_benchmark_dataset(), base_dir)
    return pd.read_csv(csv_path)


if "live_records" not in st.session_state:
    st.session_state.live_records = []
if "last_arena_outputs" not in st.session_state:
    st.session_state.last_arena_outputs = []

base_df = load_benchmark_df()

# --- Sidebar Filters ---
with st.sidebar:
    st.markdown("### Benchmark Filters")
    data_mode = st.radio(
        "Dataset View",
        ["Baseline + Live Runs", "Live Runs Only", "Baseline Only"],
        index=0,
    )
    if data_mode == "Live Runs Only" and st.session_state.live_records:
        df = pd.DataFrame(st.session_state.live_records)
    elif data_mode == "Baseline + Live Runs" and st.session_state.live_records:
        df = pd.concat(
            [base_df, pd.DataFrame(st.session_state.live_records)],
            ignore_index=True,
        )
    else:
        if data_mode == "Live Runs Only" and not st.session_state.live_records:
            st.caption("No live runs yet — showing baseline until you run one.")
        df = base_df

    if st.session_state.live_records:
        if st.button(f"Clear Live Runs ({len(st.session_state.live_records)})", use_container_width=True):
            st.session_state.live_records = []
            st.session_state.last_arena_outputs = []
            st.rerun()

    all_tasks = sorted(df["task"].unique())
    all_models = sorted(df["model"].unique())
    selected_tasks = st.multiselect("Tasks", options=all_tasks, default=all_tasks)
    selected_models = st.multiselect("Models", options=all_models, default=all_models)

    st.divider()
    st.markdown("### Live Arena Credentials")
    st.caption("Optional: add API keys to run Groq and OpenRouter models together.")
    groq_input = st.text_input("Groq API Key", type="password", value=os.getenv("GROQ_API_KEY", ""))
    or_input = st.text_input("OpenRouter API Key", type="password", value=os.getenv("OPENROUTER_API_KEY", ""))
    if groq_input:
        os.environ["GROQ_API_KEY"] = groq_input
    if or_input:
        os.environ["OPENROUTER_API_KEY"] = or_input

filtered = df[df["task"].isin(selected_tasks) & df["model"].isin(selected_models)]

# --- Hero Header ---
st.markdown(
    f"""
    <div class="eval-hero">
        <h1>LLM Model Evaluation Dashboard</h1>
        <p>Benchmarking Groq and OpenRouter LLMs across latency, throughput, token cost, and task quality.</p>
        <div class="pill-row">
            <span class="pill">{df['model'].nunique()} Models</span>
            <span class="pill">{df['task'].nunique()} Enterprise Tasks</span>
            <span class="pill">{len(st.session_state.live_records)} Live Arena Runs</span>
            <span class="pill">Pareto Cost-Quality Analysis</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered.empty:
    st.warning("Select at least one task and one model in the sidebar.")
    st.stop()

# --- KPI Summary Row ---
model_summary = filtered.groupby("model", as_index=False).agg(
    avg_latency=("latency_ms", "mean"),
    avg_tps=("tokens_per_sec", "mean"),
    total_cost=("cost_usd", "sum"),
    avg_quality=("quality_score", "mean"),
)
best_quality = model_summary.loc[model_summary["avg_quality"].idxmax()]
fastest_model = model_summary.loc[model_summary["avg_latency"].idxmin()]
cheapest_model = model_summary.loc[model_summary["total_cost"].idxmin()]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Top Quality", best_quality["model"], f"{best_quality['avg_quality']:.2f} / 10")
k2.metric("Lowest Latency", fastest_model["model"], f"{fastest_model['avg_latency']:.0f} ms")
k3.metric("Lowest Cost", cheapest_model["model"], f"${cheapest_model['total_cost']:.5f}")
k4.metric("Avg Throughput", f"{filtered['tokens_per_sec'].mean():.1f} tok/s", f"{filtered['model'].nunique()} models")

tab_analytics, tab_arena, tab_cost = st.tabs(
    ["Benchmark Analytics", "Live Prompt Arena", "Monthly Cost Estimator & Data"]
)

# --- Tab 1: Executive Visualizations ---
with tab_analytics:
    c_left, c_right = st.columns(2)

    with c_left:
        fig_pareto = px.scatter(
            model_summary,
            x="total_cost",
            y="avg_quality",
            size="avg_tps",
            color="model",
            text="model",
            title="Pareto Frontier: Cost vs. Quality (Top-Left = Best Value)",
            labels={"total_cost": "Total Eval Cost (USD)", "avg_quality": "Avg Quality (0-10)"},
            template="plotly_dark",
        )
        fig_pareto.update_traces(textposition="top center")
        fig_pareto.update_layout(showlegend=False, height=390, margin=dict(t=45, b=30))
        st.plotly_chart(fig_pareto, use_container_width=True)

    with c_right:
        fig_lat = px.bar(
            model_summary.sort_values("avg_latency"),
            x="avg_latency",
            y="model",
            orientation="h",
            color="avg_tps",
            color_continuous_scale="Tealgrn",
            title="Average Latency (ms) & Throughput (tok/s)",
            labels={"avg_latency": "Avg Latency (ms)", "model": "", "avg_tps": "tok/s"},
            template="plotly_dark",
        )
        fig_lat.update_layout(height=390, margin=dict(t=45, b=30))
        st.plotly_chart(fig_lat, use_container_width=True)

    r_left, r_right = st.columns([1.15, 1])

    with r_left:
        fig_radar = go.Figure()
        for m in sorted(filtered["model"].unique()):
            sub = filtered[filtered["model"] == m].groupby("task")["quality_score"].mean()
            tasks_order = [t for t in all_tasks if t in sub.index]
            vals = [sub[t] for t in tasks_order]
            if tasks_order:
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=vals + [vals[0]],
                        theta=tasks_order + [tasks_order[0]],
                        fill="toself",
                        name=m,
                        opacity=0.65,
                    )
                )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[7, 10])),
            title="Task Capability Radar (Quality 0-10)",
            template="plotly_dark",
            height=380,
            margin=dict(t=50, b=30),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with r_right:
        st.markdown("**Per-Task Quality Matrix**")
        pivot = filtered.pivot_table(index="model", columns="task", values="quality_score", aggfunc="mean")
        st.dataframe(pivot.style.format("{:.2f}").highlight_max(axis=0), use_container_width=True)

# --- Tab 2: Live Prompt Arena ---
with tab_arena:
    st.markdown("Run the same prompt live across **Groq** and **OpenRouter** models at the same time.")

    # Build combined list of available models based on entered keys
    available_choices = []
    choice_map = {}
    for prov, (_, env_var) in PROVIDER_ENDPOINTS.items():
        has_key = bool(os.getenv(env_var, "").strip())
        for m in LIVE_MODELS[prov]:
            label = f"{prov} | {m}"
            available_choices.append(label)
            choice_map[label] = (prov, m, has_key)

    default_choices = [
        lbl for lbl in available_choices if choice_map[lbl][2]
    ][:3] or available_choices[:2]

    selected_labels = st.multiselect(
        "Select Models to Compare (Groq + OpenRouter)",
        options=available_choices,
        default=default_choices,
    )
    missing_keys = {
        PROVIDER_ENDPOINTS[choice_map[lbl][0]][1]
        for lbl in selected_labels
        if not choice_map[lbl][2]
    }
    if missing_keys:
        st.info(f"Add {', '.join(sorted(missing_keys))} in the sidebar to run those selected models.")

    arena_task = st.selectbox("Task Category (for scoring rubric)", ["Reasoning", "Coding", "Summarization", "Extraction"])
    arena_prompt = st.text_area(
        "Prompt",
        value="Explain the trade-off between latency and accuracy in RAG systems in 3 concise bullet points.",
        height=90,
    )

    can_run = bool(selected_labels and arena_prompt.strip() and not missing_keys)
    if st.button("Run Live Comparison", disabled=not can_run):
        outputs = []
        for lbl in selected_labels:
            prov, model_id, _ = choice_map[lbl]
            with st.spinner(f"Running {lbl}..."):
                try:
                    rec, out_text = run_live_eval(prov, model_id, arena_prompt, task=arena_task)
                    st.session_state.live_records.append(asdict(rec))
                    outputs.append({"model": lbl, "rec": asdict(rec), "text": out_text, "error": ""})
                except Exception as exc:
                    outputs.append({"model": lbl, "rec": None, "text": "", "error": str(exc)})
        st.session_state.last_arena_outputs = outputs
        st.rerun()

    if st.session_state.last_arena_outputs:
        cols = st.columns(len(st.session_state.last_arena_outputs))
        for col, item in zip(cols, st.session_state.last_arena_outputs):
            with col:
                if item["error"]:
                    st.error(f"{item['model']}: {item['error']}")
                else:
                    r = item["rec"]
                    st.markdown(f"**{item['model']}**")
                    st.caption(
                        f"Latency: {r['latency_ms']} ms | {r['tokens_per_sec']} tok/s | "
                        f"Cost: ${r['cost_usd']:.6f} | Quality: {r['quality_score']}/10"
                    )
                    st.write(item["text"])

# --- Tab 3: Monthly Cost Estimator & Raw Data ---
with tab_cost:
    st.markdown("**Production Monthly Cost Projection**")
    daily_reqs = st.slider("Estimated Requests per Day", min_value=100, max_value=50000, value=2000, step=100)
    monthly_runs = daily_reqs * 30

    avg_run_cost = filtered.groupby("model", as_index=False)["cost_usd"].mean()
    avg_run_cost["monthly_usd"] = (avg_run_cost["cost_usd"] * monthly_runs).round(2)

    fig_monthly = px.bar(
        avg_run_cost.sort_values("monthly_usd"),
        x="model",
        y="monthly_usd",
        color="model",
        text="monthly_usd",
        title=f"Projected Monthly Spend at {daily_reqs:,} Requests/Day (USD)",
        labels={"monthly_usd": "Monthly Cost (USD)", "model": "Model"},
        template="plotly_dark",
    )
    fig_monthly.update_traces(texttemplate="$%{text:.2f}", textposition="outside")
    fig_monthly.update_layout(showlegend=False, height=380)
    st.plotly_chart(fig_monthly, use_container_width=True)

    st.markdown("**Raw Evaluation Records**")
    st.dataframe(filtered, use_container_width=True)
    st.download_button(
        "Download Filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_llm_benchmark.csv",
        mime="text/csv",
    )
