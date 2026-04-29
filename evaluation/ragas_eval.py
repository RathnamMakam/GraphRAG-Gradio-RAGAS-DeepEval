"""
RAGAS evaluation pipeline.
Evaluates the Graph RAG system using faithfulness, answer_relevancy,
context_precision, and context_recall — all judged by local Gemma 4.

Usage:
    python -m evaluation.ragas_eval --testset evaluation/test_cases/testset.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import httpx
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings

from backend.config import settings

API_BASE = "http://localhost:8000"
METRICS = [faithfulness, answer_relevancy, context_precision, context_recall]


def query_rag(case: dict) -> dict:
    payload = {
        "product_line": case.get("product_line") or "",
        "product": case.get("product") or "",
        "model_numbers": [case["model"]] if case.get("model") else [],
        "issue_description": case["question"],
        "error_codes": [case["error_code"]] if case.get("error_code") else [],
        "symptoms": "",
    }
    r = httpx.post(f"{API_BASE}/query/chat", json=payload, timeout=660)
    r.raise_for_status()
    result = r.json()
    # RAGAS expects non-empty contexts list
    contexts = [c.get("text", "") for c in result.get("citations", []) if c.get("text")]
    if not contexts:
        contexts = ["No context retrieved."]
    return {
        "question": case["question"],
        "answer": result["answer"],
        "contexts": contexts,
        "ground_truth": case["ground_truth"],
    }


def print_results(results, output_path: Path) -> None:
    print("\n── RAGAS Results ────────────────────────────────────")
    scores = {}
    try:
        # RAGAS 0.2.x: EvaluationResult supports dict-like access per metric
        df = results.to_pandas()
        metric_cols = [c for c in df.columns if c not in ("question", "answer", "contexts", "ground_truth")]
        for col in metric_cols:
            mean_score = df[col].dropna().mean()
            scores[col] = round(float(mean_score), 4)
            print(f"  {col:30s}: {mean_score:.4f}")
    except Exception:
        # Fallback: try direct dict access for known metrics
        for m in METRICS:
            name = m.name if hasattr(m, "name") else str(m)
            try:
                val = results[name]
                scores[name] = round(float(val), 4)
                print(f"  {name:30s}: {val:.4f}")
            except Exception:
                pass

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(scores, f, indent=2)
    print(f"\nResults saved to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--testset", default="evaluation/test_cases/testset.json")
    parser.add_argument("--output", default="evaluation/ragas_results.json")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    with open(args.testset) as f:
        test_cases = json.load(f)
    if args.limit:
        test_cases = test_cases[: args.limit]

    print(f"Running {len(test_cases)} test cases through RAG pipeline...")
    rows = []
    for i, case in enumerate(test_cases):
        print(f"  [{i+1}/{len(test_cases)}] {case['question'][:70]}...")
        try:
            rows.append(query_rag(case))
        except Exception as e:
            print(f"    ✘ Failed: {e}")

    if not rows:
        print("No successful results — aborting evaluation.")
        return

    dataset = Dataset.from_list(rows)

    # Judge LLM: local Gemma 4 via llama.cpp OpenAI-compatible API
    judge_llm = LangchainLLMWrapper(
        ChatOpenAI(
            base_url=settings.llm_base_url,
            api_key="not-required",
            model=settings.llm_model_name,
            temperature=0.0,
            request_timeout=settings.llm_timeout,
        )
    )

    # Judge embeddings: local BGE-M3 on CPU
    judge_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": settings.embedding_device},
            encode_kwargs={"normalize_embeddings": True},
        )
    )

    print("Running RAGAS evaluation (this will take a while with a local LLM)...")
    results = evaluate(
        dataset,
        metrics=METRICS,
        llm=judge_llm,
        embeddings=judge_embeddings,
    )

    print_results(results, Path(args.output))


if __name__ == "__main__":
    main()
