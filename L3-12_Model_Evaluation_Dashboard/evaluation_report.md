# L3-12: Model Evaluation Report

## 1. Objective
Compare 5 LLMs across 4 representative enterprise tasks (**Summarization**, **Coding**, **Reasoning**, and **Extraction**) on three dimensions:
- **Latency (ms)**
- **Cost (USD per run)**
- **Quality Score (0–10)**

## 2. Summary Findings
| Model | Provider | Avg Latency (ms) | Total Cost (4 runs) | Avg Quality (0–10) | Best Use Case |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `claude-3.5-sonnet` | Anthropic | 1380 | \$0.01725 | **9.53** | Complex coding & reasoning |
| `gpt-4o` | OpenAI | 1308 | \$0.01190 | 9.45 | High-accuracy general tasks |
| `gemini-2.5-flash` | Google | **513** | \$0.00044 | 8.78 | Low-latency, cost-sensitive production |
| `gpt-4o-mini` | OpenAI | 625 | \$0.00068 | 8.70 | High-volume structured extraction |
| `llama-3.1-8b-local` | Ollama (Local) | 1038 | **\$0.00000** | 7.65 | Air-gapped / strict privacy workloads |

## 3. Recommendations
- **Quality-First**: Use `claude-3.5-sonnet` or `gpt-4o` for coding and multi-step reasoning.
- **Cost & Latency-First**: Use `gemini-2.5-flash` or `gpt-4o-mini` (over **20x cheaper** than frontier models with ~90%+ of the quality).
- **Privacy-First**: Use `llama-3.1-8b-local` via Ollama when zero external data egress is required.
