"""运行提交前的 3 篇论文 / 12 问题验收实验。"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.generation.confidence import assess_answer, enforce_rejection, has_source_reference
from src.generation.llm_interface import DeepSeekLLM
from src.generation.local_answer import format_local_answer, generate_local_answer
from src.generation.prompt_builder import build_context, build_user_prompt
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.index_store import IndexBundle
from src.utils.config import PROJECT_ROOT
from src.utils.file_utils import ensure_dir, save_json


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


DEFAULT_CASES = PROJECT_ROOT / "docs" / "acceptance_cases.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "docs" / "experiment_results"


def _all_pages(chunks) -> list[int]:
    return sorted({page for chunk in chunks for page in (chunk.pages or [chunk.page])})


def _matches_expected_figure(figures, expected: list[str]) -> bool | None:
    if not expected:
        return None
    needles = [item.lower().replace(" ", "") for item in expected]
    for fig in figures:
        haystack = f"{fig.figure_id} {fig.caption or ''}".lower().replace(" ", "")
        if any(needle in haystack for needle in needles):
            return True
    return False


def _write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def _source_matches_expectation(
    answer: str,
    expected_pages: list[int],
    expected_figures: list[str],
) -> bool:
    """检查回答引用的具体页码/Figure 是否与人工标注相交。"""
    cited_pages = {
        int(value)
        for value in re.findall(r"第\s*(\d+)\s*页|page\s*(\d+)", answer, re.IGNORECASE)
        for value in value
        if value
    }
    page_match = bool(set(expected_pages).intersection(cited_pages))
    normalized = answer.lower().replace(" ", "")
    figure_match = any(
        figure.lower().replace(" ", "") in normalized for figure in expected_figures
    )
    if expected_pages or expected_figures:
        return page_match or figure_match
    return has_source_reference(answer)


def run(
    mode: str,
    cases_path: Path,
    output_root: Path,
    *,
    reuse_existing: bool = False,
) -> dict[str, Any]:
    config = json.loads(cases_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    llm = DeepSeekLLM() if mode == "llm" and not reuse_existing else None

    for paper in config["papers"]:
        pdf_path = PROJECT_ROOT / paper["file"]
        index_dir = PROJECT_ROOT / "data" / "index" / pdf_path.stem
        print(f"[acceptance] 加载 {paper['paper_id']}: {index_dir}")
        bundle = IndexBundle.load(index_dir)
        retriever = HybridRetriever(bundle)

        for case in paper["cases"]:
            case_id = case["case_id"]
            question = case["question"]
            output_path = output_root / mode / f"{paper['paper_id']}-{case_id}-{mode}.txt"
            result = retriever.search(
                question,
                recall_k=10,
                final_k=config.get("top_k", 5),
                image_k=3,
                use_reranker=False,
            )
            figures = [hit.payload for hit in result.image_hits if hit.payload is not None]
            retrieved_pages = _all_pages(result.reranked_chunks)
            expected_pages = case.get("expected_pages", [])
            text_hit = (
                bool(set(expected_pages).intersection(retrieved_pages))
                if expected_pages
                else None
            )
            figure_hit = _matches_expected_figure(figures, case.get("expected_figures", []))

            if mode == "dry_run":
                answer = build_context(result.reranked_chunks, figures)
                rejected = None
                source_ok = None
                source_present = None
            elif mode == "local":
                local_answer = generate_local_answer(question, result.reranked_chunks, figures)
                answer = format_local_answer(local_answer)
                rejected = local_answer.confidence == "low"
                source_ok = bool(local_answer.sources)
                source_present = bool(local_answer.sources)
            else:
                if reuse_existing and output_path.exists():
                    raw_answer = output_path.read_text(encoding="utf-8")
                else:
                    raw_answer = llm.generate(
                        build_user_prompt(question, result.reranked_chunks, figures)
                    )
                decision = assess_answer(raw_answer)
                answer = enforce_rejection(raw_answer, decision)
                rejected = decision.should_reject
                source_present = has_source_reference(raw_answer) and not rejected
                source_ok = (
                    _source_matches_expectation(
                        raw_answer,
                        expected_pages,
                        case.get("expected_figures", []),
                    )
                    and not rejected
                )

            _write_text(output_path, answer)
            record = {
                "paper_id": paper["paper_id"],
                "case_id": case_id,
                "kind": case["kind"],
                "question": question,
                "should_reject": case["should_reject"],
                "expected_pages": expected_pages,
                "retrieved_pages": retrieved_pages,
                "text_hit": text_hit,
                "expected_figures": case.get("expected_figures", []),
                "retrieved_figures": [
                    {
                        "figure_id": fig.figure_id,
                        "page": fig.page,
                        "caption": fig.caption,
                    }
                    for fig in figures
                ],
                "figure_hit": figure_hit,
                "rejected": rejected,
                "source_ok": source_ok,
                "source_present": source_present,
                "output": str(output_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            }
            records.append(record)
            print(
                f"[acceptance] {case_id}: text_hit={text_hit} "
                f"figure_hit={figure_hit} rejected={rejected}"
            )

    positives = [
        item
        for item in records
        if not item["should_reject"]
        and item["kind"] in {"text", "text_and_figure", "table"}
        and item["text_hit"] is not None
    ]
    figure_table_cases = [
        item
        for item in records
        if not item["should_reject"] and item["kind"] in {"figure", "text_and_figure", "table"}
    ]
    negatives = [item for item in records if item["should_reject"]]
    answerable = [item for item in records if not item["should_reject"]]
    metrics = {
        "text_evidence_hit_rate": (
            sum(bool(item["text_hit"]) for item in positives) / len(positives) if positives else None
        ),
        "figure_table_hit_rate": (
            sum(
                bool(item["figure_hit"] if item["figure_hit"] is not None else item["text_hit"])
                for item in figure_table_cases
            )
            / len(figure_table_cases)
            if figure_table_cases
            else None
        ),
        "source_presence_rate": (
            sum(bool(item["source_present"]) for item in answerable) / len(answerable)
            if mode != "dry_run" and answerable
            else None
        ),
        "expected_source_overlap_rate": (
            sum(bool(item["source_ok"]) for item in answerable) / len(answerable)
            if mode != "dry_run" and answerable
            else None
        ),
        "rejection_accuracy": (
            sum(item["rejected"] is True for item in negatives) / len(negatives)
            if mode != "dry_run" and negatives
            else None
        ),
    }
    summary = {"mode": mode, "records": records, "metrics": metrics}
    save_json(summary, output_root / f"summary-{mode}.json")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="运行多模态 RAG 验收实验")
    parser.add_argument("--mode", choices=("dry_run", "local", "llm"), required=True)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="复用已保存回答，只重新计算检索与评价指标",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    run(
        args.mode,
        args.cases.resolve(),
        args.output.resolve(),
        reuse_existing=args.reuse_existing,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
