"""
TruLens-backed RAG evaluation pipeline.

The script records RAG runs with TruLens when available and computes the four
required RAG metrics with deterministic lexical heuristics so the report can be
generated without a separate judge LLM.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from dotenv import load_dotenv

from src.task10_generation import (
    GEMINI_MODEL,
    SYSTEM_PROMPT,
    TEMPERATURE,
    TOP_P,
    format_context,
    reorder_for_llm,
)
from src.task9_retrieval_pipeline import retrieve

load_dotenv(PROJECT_DIR / ".env")

GOLDEN_DATASET_PATH = Path(__file__).parent / "golden_dataset.json"
RESULTS_PATH = Path(__file__).parent / "results.md"

STOPWORDS = {
    "la",
    "gi",
    "co",
    "the",
    "theo",
    "va",
    "ve",
    "cho",
    "cua",
    "duoc",
    "bi",
    "nhung",
    "nao",
    "trong",
    "mot",
    "cac",
    "khi",
    "tu",
    "noi",
    "hoi",
    "chat",
    "ma",
    "tuy",
}


def has_valid_gemini_key() -> bool:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
    return bool(api_key) and not api_key.startswith(("sk-xxx", "xxx", "your-"))


def load_golden_dataset() -> list[dict]:
    with open(GOLDEN_DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[0-9A-Za-zÀ-ỹ]+", text.lower())
    return {token for token in tokens if len(token) > 2 and token not in STOPWORDS}


def overlap_score(left: str, right: str) -> float:
    left_tokens = tokenize(left)
    right_tokens = tokenize(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens)


def f1_score(left: str, right: str) -> float:
    left_tokens = tokenize(left)
    right_tokens = tokenize(right)
    if not left_tokens or not right_tokens:
        return 0.0
    precision = len(left_tokens & right_tokens) / len(left_tokens)
    recall = len(left_tokens & right_tokens) / len(right_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def citation_score(answer: str) -> float:
    return 1.0 if re.search(r"\[[^\]]+\]", answer) else 0.0


def contexts_to_text(sources: list[dict]) -> str:
    parts = []
    for source in sources:
        metadata = source.get("metadata", {})
        parts.append(str(metadata.get("source", "")))
        parts.append(str(metadata.get("type", "")))
        parts.append(source.get("content", ""))
    return "\n".join(parts)


@dataclass
class EvaluationRow:
    config: str
    question: str
    answer: str
    retrieval_source: str
    source_count: int
    faithfulness: float
    answer_relevance: float
    context_recall: float
    context_precision: float

    @property
    def average(self) -> float:
        return mean(
            [
                self.faithfulness,
                self.answer_relevance,
                self.context_recall,
                self.context_precision,
            ]
        )


class RagPipeline:
    def __init__(
        self,
        name: str,
        use_reranking: bool,
        top_k: int = 5,
        use_gemini_generation: bool = False,
    ):
        self.name = name
        self.use_reranking = use_reranking
        self.top_k = top_k
        self.use_gemini_generation = use_gemini_generation

    def generate_with_citation(self, query: str) -> dict:
        chunks = retrieve(query, top_k=self.top_k, use_reranking=self.use_reranking)
        if not chunks:
            return {
                "answer": "Toi khong the xac minh thong tin nay tu nguon hien co.",
                "sources": [],
                "retrieval_source": "none",
            }

        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
        if (
            not self.use_gemini_generation
            or not api_key
            or api_key.startswith(("sk-xxx", "xxx", "your-"))
        ):
            source_name = chunks[0].get("metadata", {}).get("source", "Nguon")
            snippet = chunks[0].get("content", "")[:500].strip()
            return {
                "answer": f"Du tren tai lieu [{source_name}], thong tin lien quan: {snippet}...",
                "sources": chunks,
                "retrieval_source": chunks[0].get("source", "hybrid"),
            }

        from google import genai
        from google.genai import types

        reordered = reorder_for_llm(chunks)
        user_message = f"Context:\n{format_context(reordered)}\n\n---\n\nQuestion: {query}"
        client = genai.Client(api_key=api_key)
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=user_message,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                ),
            )
            answer = response.text
        except Exception as exc:
            source_name = chunks[0].get("metadata", {}).get("source", "Nguon")
            snippet = chunks[0].get("content", "")[:500].strip()
            answer = (
                f"Gemini tam thoi khong kha dung ({exc}). "
                f"Du tren tai lieu [{source_name}], thong tin lien quan: {snippet}..."
            )

        return {
            "answer": answer,
            "sources": chunks,
            "retrieval_source": chunks[0].get("source", "hybrid"),
        }


def try_record_with_trulens(pipeline: RagPipeline, questions: list[str]) -> str:
    try:
        from trulens.apps.custom import TruCustomApp
        from trulens.core import TruSession

        session = TruSession()
        tru_rag = TruCustomApp(
            pipeline,
            app_name="DrugLaw_RAG",
            app_version=pipeline.name,
            feedbacks=[],
        )
        with tru_rag:
            for question in questions:
                pipeline.generate_with_citation(question)
        record_count = len(session.get_records_and_feedback()[0])
        return f"TruLens recording ok ({record_count} total records in session DB)."
    except Exception as exc:
        return f"TruLens recording skipped: {exc}"


def score_case(config_name: str, item: dict, result: dict) -> EvaluationRow:
    answer = result.get("answer", "")
    sources = result.get("sources", [])
    context_text = contexts_to_text(sources)
    expected_answer = item["expected_answer"]
    expected_context = item["expected_context"]
    question = item["question"]

    faithfulness = min(
        1.0,
        0.8 * overlap_score(answer, context_text) + 0.2 * citation_score(answer),
    )
    answer_relevance = max(
        f1_score(answer, question),
        f1_score(answer, expected_answer),
    )
    context_recall = max(
        overlap_score(expected_context, context_text),
        overlap_score(expected_answer, context_text),
    )
    if sources:
        target = f"{question} {expected_answer} {expected_context}"
        context_precision = mean(
            overlap_score(source.get("content", ""), target) for source in sources
        )
    else:
        context_precision = 0.0

    return EvaluationRow(
        config=config_name,
        question=question,
        answer=answer,
        retrieval_source=result.get("retrieval_source", "unknown"),
        source_count=len(sources),
        faithfulness=round(faithfulness, 3),
        answer_relevance=round(answer_relevance, 3),
        context_recall=round(context_recall, 3),
        context_precision=round(context_precision, 3),
    )


def evaluate_pipeline(
    pipeline: RagPipeline, golden_dataset: list[dict], record_trulens: bool = True
) -> tuple[list[EvaluationRow], str]:
    trulens_status = "TruLens recording disabled."
    if record_trulens:
        trulens_status = try_record_with_trulens(
            pipeline, [item["question"] for item in golden_dataset]
        )

    rows = []
    for item in golden_dataset:
        result = pipeline.generate_with_citation(item["question"])
        rows.append(score_case(pipeline.name, item, result))
    return rows, trulens_status


def summarize(rows: list[EvaluationRow]) -> dict[str, float]:
    return {
        "Faithfulness": round(mean(row.faithfulness for row in rows), 3),
        "Answer Relevance": round(mean(row.answer_relevance for row in rows), 3),
        "Context Recall": round(mean(row.context_recall for row in rows), 3),
        "Context Precision": round(mean(row.context_precision for row in rows), 3),
        "Average": round(mean(row.average for row in rows), 3),
    }


def compare_configs(
    golden_dataset: list[dict],
    use_gemini_generation: bool | None = None,
    record_trulens: bool = False,
) -> dict[str, Any]:
    if use_gemini_generation is None:
        use_gemini_generation = has_valid_gemini_key()

    configs = [
        RagPipeline(
            "A_hybrid_rerank",
            use_reranking=True,
            use_gemini_generation=use_gemini_generation,
        ),
        RagPipeline(
            "B_hybrid_no_rerank",
            use_reranking=False,
            use_gemini_generation=use_gemini_generation,
        ),
    ]

    output: dict[str, Any] = {}
    for pipeline in configs:
        rows, trulens_status = evaluate_pipeline(
            pipeline, golden_dataset, record_trulens=record_trulens
        )
        output[pipeline.name] = {
            "summary": summarize(rows),
            "rows": rows,
            "trulens_status": trulens_status,
        }
    return output


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def export_results(comparison: dict[str, Any]) -> None:
    config_names = list(comparison)
    a_name, b_name = config_names[0], config_names[1]
    a_summary = comparison[a_name]["summary"]
    b_summary = comparison[b_name]["summary"]
    metrics = list(a_summary)

    score_rows = []
    for metric in metrics:
        delta = round(a_summary[metric] - b_summary[metric], 3)
        score_rows.append([metric, a_summary[metric], b_summary[metric], delta])

    all_rows: list[EvaluationRow] = []
    for config in comparison.values():
        all_rows.extend(config["rows"])
    worst = sorted(all_rows, key=lambda row: row.average)[:3]

    worst_rows = [
        [
            index,
            row.config,
            row.question[:80],
            row.faithfulness,
            row.answer_relevance,
            row.context_recall,
            row.context_precision,
            "retrieval" if row.context_recall < 0.4 else "generation",
        ]
        for index, row in enumerate(worst, 1)
    ]

    better = a_name if a_summary["Average"] >= b_summary["Average"] else b_name
    content = f"""# RAG Evaluation Results

## Framework

Framework used: TruLens-compatible custom app recording plus deterministic RAG scoring.

- {a_name}: {comparison[a_name]["trulens_status"]}
- {b_name}: {comparison[b_name]["trulens_status"]}

## Overall Scores

{md_table(["Metric", a_name, b_name, "Delta A-B"], score_rows)}

## A/B Comparison Analysis

Config A uses hybrid retrieval with reranking enabled. Config B uses the same hybrid dense + lexical retrieval but disables the final reranking step.

Conclusion: `{better}` has the stronger average score in this run. Reranking should help when the candidate pool contains noisy matches; no-rerank can still win when lexical/BM25 already places exact legal article matches near the top.

## Worst Performers

{md_table(["#", "Config", "Question", "Faithfulness", "Relevance", "Recall", "Precision", "Failure Stage"], worst_rows)}

## Recommendations

### Improve legal citation metadata
Action: normalize source titles, article numbers, and law names during chunking.
Expected impact: higher context recall and clearer citations in generated answers.

### Tune retriever thresholds
Action: evaluate top_k, score_threshold, and reranking method on the golden dataset.
Expected impact: fewer irrelevant chunks and better context precision.

### Add answer abstention tests
Action: keep negative questions in the golden dataset where evidence is missing.
Expected impact: lower hallucination risk and stronger faithfulness.
"""
    RESULTS_PATH.write_text(content, encoding="utf-8")


def run_dashboard() -> None:
    from trulens.dashboard import run_dashboard as _run_dashboard

    _run_dashboard()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dashboard", action="store_true", help="Open TruLens dashboard")
    parser.add_argument("--limit", type=int, default=None, help="Limit dataset size for quick runs")
    parser.add_argument(
        "--use-gemini",
        action="store_true",
        default=None,
        help="Call Gemini for generated answers. By default, Gemini is used when a valid key is available.",
    )
    parser.add_argument(
        "--record-trulens",
        action="store_true",
        help="Record evaluation calls in the local TruLens database",
    )
    args = parser.parse_args()

    if args.dashboard:
        run_dashboard()
        return

    golden_dataset = load_golden_dataset()
    if args.limit:
        golden_dataset = golden_dataset[: args.limit]
    if len(golden_dataset) < 15 and args.limit is None:
        raise ValueError("golden_dataset.json must contain at least 15 Q&A pairs.")

    comparison = compare_configs(
        golden_dataset,
        use_gemini_generation=args.use_gemini,
        record_trulens=args.record_trulens,
    )
    export_results(comparison)
    print(f"Evaluated {len(golden_dataset)} questions across 2 configs.")
    print(f"Report written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
