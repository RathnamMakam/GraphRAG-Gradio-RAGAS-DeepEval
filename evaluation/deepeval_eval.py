"""
DeepEval evaluation pipeline.
Uses AnswerRelevancyMetric, FaithfulnessMetric, HallucinationMetric
judged by local Gemma 4 via llama.cpp.

Usage:
    python -m evaluation.deepeval_eval --testset evaluation/test_cases/testset.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import httpx
from deepeval import evaluate
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, HallucinationMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from openai import OpenAI

from backend.config import settings

API_BASE = "http://localhost:8000"


class LocalGemmaJudge(DeepEvalBaseLLM):
    """Routes DeepEval judge calls to the local Gemma 4 llama.cpp server."""

    def __init__(self):
        self._client = OpenAI(
            base_url=settings.llm_base_url,
            api_key="not-required",
            timeout=settings.llm_timeout,
        )

    def load_model(self):
        return self._client

    def generate(self, prompt: str, schema=None) -> str:
        response = self._client.chat.completions.create(
            model=settings.llm_model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=1024,
        )
        return response.choices[0].message.content

    async def a_generate(self, prompt: str, schema=None) -> str:
        return self.generate(prompt)

    def get_model_name(self) -> str:
        return settings.llm_model_name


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
    return r.json()


def print_results(test_results: list, output_path: Path) -> None:
    summary = []
    for tc in test_results:
        passed = getattr(tc, "success", getattr(tc, "passed", False))
        metrics_data = getattr(tc, "metrics_data", getattr(tc, "metrics_metadata", []))
        scores = {}
        for m in metrics_data:
            scores[m.name] = round(float(m.score), 4) if m.score is not None else None
        summary.append({
            "input": tc.input[:100],
            "passed": passed,
            "scores": scores,
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)

    total = len(summary)
    passed_count = sum(1 for r in summary if r["passed"])

    print("\n── DeepEval Results ──────────────────────────────────")
    print(f"  Passed: {passed_count}/{total}")

    # Aggregate mean per metric
    metric_names = list(summary[0]["scores"].keys()) if summary else []
    for name in metric_names:
        vals = [r["scores"][name] for r in summary if r["scores"].get(name) is not None]
        if vals:
            print(f"  {name:30s}: {sum(vals)/len(vals):.4f} (mean over {len(vals)} cases)")

    print(f"\nResults saved to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--testset", default="evaluation/test_cases/testset.json")
    parser.add_argument("--output", default="evaluation/deepeval_results.json")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    with open(args.testset) as f:
        test_cases = json.load(f)
    if args.limit:
        test_cases = test_cases[: args.limit]

    judge = LocalGemmaJudge()
    metrics = [
        AnswerRelevancyMetric(threshold=0.7, model=judge),
        FaithfulnessMetric(threshold=0.7, model=judge),
        HallucinationMetric(threshold=0.3, model=judge),
    ]

    print(f"Building {len(test_cases)} test cases...")
    deepeval_cases = []
    for i, case in enumerate(test_cases):
        print(f"  [{i+1}/{len(test_cases)}] Querying RAG: {case['question'][:60]}...")
        try:
            result = query_rag(case)
            contexts = [c.get("text", "") for c in result.get("citations", []) if c.get("text")]
            if not contexts:
                contexts = ["No context retrieved."]
            deepeval_cases.append(
                LLMTestCase(
                    input=case["question"],
                    actual_output=result["answer"],
                    expected_output=case["ground_truth"],
                    retrieval_context=contexts,
                    context=contexts,
                )
            )
        except Exception as e:
            print(f"    ✘ Failed: {e}")

    if not deepeval_cases:
        print("No successful results — aborting evaluation.")
        return

    print(f"\nRunning DeepEval on {len(deepeval_cases)} cases (this will take a while)...")
    eval_result = evaluate(deepeval_cases, metrics)

    print_results(eval_result.test_results, Path(args.output))


if __name__ == "__main__":
    main()
