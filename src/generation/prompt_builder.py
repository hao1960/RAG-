"""问答 Prompt 组装。"""
from __future__ import annotations

from typing import Sequence

from src.ingest.chunker import Chunk
from src.ingest.figure_extractor import ExtractedFigure


SYSTEM_PROMPT = """你是一个严谨的学术论文分析助手。你只能基于提供的论文上下文回答问题。

必须遵守：
1. 只使用上下文中的信息，不要编造论文中没有出现的结论。
2. 每个关键结论都要给出来源页码，例如“第 2 页”。
3. 如果上下文不足，请明确回答“根据提供的材料，我无法判断”。
4. 如果使用了图片或图注，请标明 figure id 或图片页码。
5. 最终输出必须严格包含三段：
   答案：
   来源：
   confidence：high/medium/low
"""


def build_context(chunks: Sequence[Chunk], figures: Sequence[ExtractedFigure]) -> str:
    """把检索结果转换成文本上下文。"""
    parts: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        pages = chunk.pages or [chunk.page]
        page_label = ", ".join(str(page) for page in pages)
        parts.append(
            f"【文本 {idx} | 第 {page_label} 页 | {chunk.chunk_id}】\n"
            f"{chunk.text.strip()}"
        )
    for idx, fig in enumerate(figures, start=1):
        caption = fig.caption or "无图注"
        parts.append(
            f"【图片 {idx} | 第 {fig.page} 页 | {fig.figure_id}】\n"
            f"图注：{caption}\n"
            f"图片路径：{fig.image_path}"
        )
    return "\n\n".join(parts)


def build_user_prompt(question: str, chunks: Sequence[Chunk], figures: Sequence[ExtractedFigure]) -> str:
    """构造用户消息。"""
    context = build_context(chunks, figures)
    return f"""论文上下文：

{context}

用户问题：
{question}

请用中文回答，并严格使用以下格式：

答案：
<直接回答问题，必要时分点说明>

来源：
- 第 x 页：<对应依据>
- 如引用图片，写出 figure id 和页码

confidence：high/medium/low
"""
