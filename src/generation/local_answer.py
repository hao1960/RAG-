"""本地抽取式答案生成。

不调用外部 LLM，只基于检索到的 chunk 和 figure 元数据生成一个可追溯的简短回答。
适合无 API Key、离线演示和快速回归验证。
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

from src.ingest.chunker import Chunk
from src.ingest.figure_extractor import ExtractedFigure


@dataclass
class LocalAnswer:
    """本地回答结果。"""

    answer: str
    sources: list[str]
    confidence: str


def _clean_text(text: str, *, max_chars: int = 900) -> str:
    """压缩空白并截断过长文本。"""
    compact = " ".join(text.split())
    return compact[:max_chars].rstrip()


def _query_terms(question: str) -> set[str]:
    """提取用于本地排序的查询词。"""
    terms = {term.lower() for term in re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]", question)}
    stopwords = {"what", "is", "the", "a", "an", "of", "and", "or", "to", "in"}
    return {term for term in terms if term not in stopwords}


def _local_score(question: str, chunk: Chunk) -> int:
    """用关键词重合度给 chunk 做轻量排序。"""
    text = chunk.text.lower()
    score = sum(1 for term in _query_terms(question) if term in text)
    if "architecture" in question.lower() and "model architecture" in text:
        score += 3
    if "architecture" in question.lower() and "encoder" in text and "decoder" in text:
        score += 2
    if "figure" in text and ("figure" in question.lower() or "architecture" in question.lower()):
        score += 1
    return score


def generate_local_answer(
    question: str,
    chunks: Sequence[Chunk],
    figures: Sequence[ExtractedFigure],
    *,
    max_chunks: int = 3,
) -> LocalAnswer:
    """根据检索上下文生成抽取式回答。"""
    if not chunks and not figures:
        return LocalAnswer(
            answer="根据当前索引检索结果，未找到足够材料回答该问题。",
            sources=[],
            confidence="low",
        )

    selected_chunks = sorted(
        list(chunks),
        key=lambda chunk: (_local_score(question, chunk), -chunk.page),
        reverse=True,
    )[:max_chunks]
    sources: list[str] = []
    answer_parts: list[str] = []

    for idx, chunk in enumerate(selected_chunks, start=1):
        page_label = ", ".join(str(page) for page in (chunk.pages or [chunk.page]))
        sources.append(f"第 {page_label} 页，{chunk.chunk_id}")
        prefix = "主要证据" if idx == 1 else f"补充证据 {idx}"
        answer_parts.append(f"{prefix}：{_clean_text(chunk.text)}")

    if figures:
        figure_summaries = []
        for fig in figures[:3]:
            sources.append(f"第 {fig.page} 页，{fig.figure_id}")
            caption = fig.caption or "无图注"
            figure_summaries.append(f"{fig.figure_id}（第 {fig.page} 页）：{caption}")
        answer_parts.append("相关图片：" + "；".join(figure_summaries))

    confidence = "medium" if selected_chunks else "low"
    answer = (
        f"问题：{question}\n\n"
        "本地抽取式回答：\n"
        + "\n\n".join(answer_parts)
        + "\n\n说明：该回答未调用外部大模型，只对检索结果做抽取和整理。"
    )
    return LocalAnswer(answer=answer, sources=sources, confidence=confidence)


def format_local_answer(local_answer: LocalAnswer) -> str:
    """格式化为 CLI 可直接打印的文本。"""
    source_text = "\n".join(f"- {source}" for source in local_answer.sources) or "- 无"
    return (
        f"{local_answer.answer}\n\n"
        f"来源：\n{source_text}\n\n"
        f"confidence：{local_answer.confidence}"
    )
