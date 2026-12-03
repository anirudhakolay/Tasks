# L3-12: Model Evaluation Dashboard

## Overview
An interactive Streamlit + Plotly dashboard for comparing multiple LLMs across **latency**, **token cost**, and **output quality**.

## Setup & Run
```bash
cd L3-12_Model_Evaluation_Dashboard
pip install -r requirements.txt
python evaluator.py
streamlit run dashboard.py
```

## Deliverables
- [`evaluator.py`](./evaluator.py) — Benchmark runner and cost calculator.
- [`dashboard.py`](./dashboard.py) — Interactive Streamlit dashboard.
- [`evaluation_report.md`](./evaluation_report.md) — Written evaluation report and recommendations.
