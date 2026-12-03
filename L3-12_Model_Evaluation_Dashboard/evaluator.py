"""Multi-LLM Evaluation Harness for L3-12 Model Evaluation Dashboard."""

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List


@dataclass
class EvalRecord:
    model: str
    provider: str
    task: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    quality_score: float


# Pricing per 1M tokens (input, output) in USD
MODEL_PRICING = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-3.5-sonnet": (3.00, 15.00),
    "gemini-2.5-flash": (0.10, 0.40),
    "llama-3.1-8b-local": (0.00, 0.00),
}


def compute_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING.get(model, (0.0, 0.0))
    return round((prompt_tokens / 1_000_000) * in_price + (completion_tokens / 1_000_000) * out_price, 6)


def generate_benchmark_dataset() -> List[EvalRecord]:
    """Produce a reproducible multi-model evaluation dataset across 4 task categories."""
    raw_runs = [
        # (model, provider, task, latency_ms, prompt_tokens, completion_tokens, quality_score)
        ("gpt-4o", "OpenAI", "Summarization", 1120, 420, 140, 9.3),
        ("gpt-4o", "OpenAI", "Coding", 1480, 380, 260, 9.5),
        ("gpt-4o", "OpenAI", "Reasoning", 1650, 310, 290, 9.4),
        ("gpt-4o", "OpenAI", "Extraction", 980, 450, 110, 9.6),
        ("gpt-4o-mini", "OpenAI", "Summarization", 540, 420, 135, 8.7),
        ("gpt-4o-mini", "OpenAI", "Coding", 710, 380, 240, 8.6),
        ("gpt-4o-mini", "OpenAI", "Reasoning", 790, 310, 270, 8.4),
        ("gpt-4o-mini", "OpenAI", "Extraction", 460, 450, 105, 9.1),
        ("claude-3.5-sonnet", "Anthropic", "Summarization", 1240, 420, 150, 9.4),
        ("claude-3.5-sonnet", "Anthropic", "Coding", 1520, 380, 275, 9.7),
        ("claude-3.5-sonnet", "Anthropic", "Reasoning", 1710, 310, 300, 9.5),
        ("claude-3.5-sonnet", "Anthropic", "Extraction", 1050, 450, 115, 9.5),
        ("gemini-2.5-flash", "Google", "Summarization", 430, 420, 130, 8.8),
        ("gemini-2.5-flash", "Google", "Coding", 590, 380, 230, 8.7),
        ("gemini-2.5-flash", "Google", "Reasoning", 640, 310, 255, 8.6),
        ("gemini-2.5-flash", "Google", "Extraction", 390, 450, 100, 9.0),
        ("llama-3.1-8b-local", "Ollama (Local)", "Summarization", 880, 420, 125, 7.8),
        ("llama-3.1-8b-local", "Ollama (Local)", "Coding", 1190, 380, 210, 7.4),
        ("llama-3.1-8b-local", "Ollama (Local)", "Reasoning", 1320, 310, 220, 7.2),
        ("llama-3.1-8b-local", "Ollama (Local)", "Extraction", 760, 450, 95, 8.2),
    ]

    records: List[EvalRecord] = []
    for model, provider, task, latency, p_tok, c_tok, quality in raw_runs:
        records.append(
            EvalRecord(
                model=model,
                provider=provider,
                task=task,
                latency_ms=latency,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                cost_usd=compute_cost(model, p_tok, c_tok),
                quality_score=quality,
            )
        )
    return records


def save_results(records: List[EvalRecord], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "benchmark_results.json"
    csv_path = out_dir / "benchmark_results.csv"

    json_path.write_text(json.dumps([asdict(r) for r in records], indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(records[0]).keys()))
        writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))


if __name__ == "__main__":
    results = generate_benchmark_dataset()
    save_results(results, Path(__file__).parent)
    print(f"Saved {len(results)} evaluation records to benchmark_results.json and benchmark_results.csv.")
