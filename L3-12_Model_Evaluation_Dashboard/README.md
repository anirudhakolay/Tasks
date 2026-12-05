# L3-12: LLM Model Evaluation Dashboard

A lightweight, fast-loading Streamlit + Plotly dashboard comparing **Groq** and **OpenRouter** LLMs side-by-side across **latency**, **throughput (`tok/s`)**, **token cost**, and **task quality**.

## Features
- **Instant Baseline Load:** Pre-loaded 24-run benchmark (`benchmark_results.csv`) across Groq and OpenRouter models loads in under a second with zero API cost.
- **Executive Visualizations:** Pareto Frontier (Cost vs. Quality), Latency & Throughput bars, Multi-Task Capability Radar, and Per-Task Quality Matrix.
- **Unified Live Prompt Arena:** Compare **Groq** and **OpenRouter** models side-by-side on the same prompt at the same time; results automatically update all dashboard KPIs and charts.
- **Monthly Cost Estimator:** Interactive daily-request slider projecting monthly USD spend per model + CSV export.

## Setup & Run (Virtual Environment)
```bash
cd L3-12_Model_Evaluation_Dashboard
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional: add GROQ_API_KEY and/or OPENROUTER_API_KEY in .env for Live Arena
cp .env.example .env

python evaluator.py
streamlit run dashboard.py
```

## Deploy on Streamlit Community Cloud
- **Main file path:** `L3-12_Model_Evaluation_Dashboard/dashboard.py`
- **Secrets (optional for Live Arena):**
  ```toml
  GROQ_API_KEY = "gsk_..."
  OPENROUTER_API_KEY = "sk-or-..."
  ```

## Deliverables
- [`evaluator.py`](./evaluator.py) — Benchmark generator, cost calculator, deterministic scorer, and unified Groq/OpenRouter live runner.
- [`dashboard.py`](./dashboard.py) — Interactive Plotly dashboard, Live Prompt Arena, and Monthly Cost Estimator.
- [`evaluation_report.md`](./evaluation_report.md) — Summary metrics, methodology, and model-routing recommendations.
- [`benchmark_results.csv`](./benchmark_results.csv) & [`benchmark_results.json`](./benchmark_results.json) — Reproducible evaluation dataset.
