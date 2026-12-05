# L3-12: Model Evaluation Report

## 1. Objective
Benchmark 6 **Groq** and **OpenRouter** LLMs (`openai/gpt-oss-20b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-120b`, `nvidia/nemotron-3.5-super-vl:free`, `nvidia/nemotron-3-ultra-550b-a55b:free`, `openrouter/free`) across 4 enterprise tasks (**Summarization**, **Coding**, **Reasoning**, and **Extraction**) on:
- **Latency (ms) & Throughput (tokens/sec)**
- **Token Cost (USD per 4-task run & projected monthly spend)**
- **Quality Score (0–10)**

## 2. Summary Findings (`benchmark_results.csv`)
| Model | Provider | Avg Latency (ms) | Avg Throughput (tok/s) | Total Cost (4 runs) | Avg Quality (0–10) | Best Use Case |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `openai/gpt-oss-120b` | Groq | 1030.0 | 209.6 | \$0.001776 | **9.40** | Complex coding & reasoning at fast LPU speeds |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | OpenRouter | 4725.0 | 43.3 | **\$0.000000** | 9.33 | Zero-cost deep reasoning (higher latency) |
| `qwen/qwen3.8-27b` | Groq | 595.0 | 328.9 | \$0.000586 | 9.05 | Balanced speed, coding & structured extraction |
| `nvidia/nemotron-3.5-super-vl:free` | OpenRouter | 3650.0 | 51.3 | **\$0.000000** | 8.98 | Free multi-step reasoning |
| `openai/gpt-oss-20b` | Groq | **500.0** | **379.5** | \$0.000381 | 8.75 | Ultra-low-latency chatbots & RAG |
| `openrouter/free` | OpenRouter | 2800.0 | 64.1 | **\$0.000000** | 8.58 | Free auto-routed fallback |

## 3. Recommendations
- **Latency-First:** Use Groq `openai/gpt-oss-20b` (~500 ms avg, ~379.5 tok/s) for real-time RAG and chat.
- **Quality + Speed Balance:** Use Groq `qwen/qwen3.8-27b` or `openai/gpt-oss-120b`.
- **Zero-Cost Evaluation:** Use OpenRouter `:free` models when latency (3–5 s) is acceptable.
