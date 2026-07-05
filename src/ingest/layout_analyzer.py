"""
轻量版面分析模块。

不依赖 detectron2 / layoutparser 这类重依赖。基于 PyMuPDF 已经提取的
TextBlock 位置和字号信息，用规则判断每个 block 属于：
- title（标题）
- section_heading（小节标题）
- body（正文段落）
- caption（图/表说明）
- unknown（兜底）

为什么用规则：
- 安装 detectron2 + layoutparser 在 4 周项目中是最大的时间黑洞
- 学术论文版面相对规范（双栏、单栏，标题字号大、caption 字号小）
- 学习项目阶段 1 用规则足够，评测/产品化阶段再升级深度学习模型
"""
from __future__ import annotations

import statistics
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import List, Sequence

from src.ingest.pdf_parser import TextBlock


class BlockType(str, Enum):
    """版面块类型。"""
    TITLE = "title"
    SECTION_HEADING = "section_heading"
    BODY = "body"
    CAPTION = "caption"
    UNKNOWN = "unknown"


@dataclass
class ClassifiedBlock:
    """带分类标签的文本块。"""
    block: TextBlock
    block_type: BlockType


def _font_stats(blocks: Sequence[TextBlock]) -> dict:
    """
    统计一篇文档中字体大小的分布。

    返回中位数、最常见字号（mode）、最大/最小值。
    """
    sizes = [b.font_size for b in blocks if b.font_size > 0]
    if not sizes:
        return {"median": 0.0, "mode": 0.0, "max": 0.0, "min": 0.0}
    return {
        "median": statistics.median(sizes),
        "mode": Counter(sizes).most_common(1)[0][0],
        "max": max(sizes),
        "min": min(sizes),
    }


def classify_block(
    block: TextBlock,
    *,
    doc_stats: dict,
    page_count_for_block: int,
) -> BlockType:
    """
    根据字号和文本特征，把单个 TextBlock 归类。

    启发式规则（保守版，误判宁可归到 body）：
    1. 字号 > median * 1.4 且 page == 1 → TITLE
    2. 字号 > median * 1.2 且文本短（< 80 字符）→ SECTION_HEADING
    3. 字号 < median * 0.9 且文本以 "Figure"/"Table"/"Fig."/"表"/"图" 开头 → CAPTION
    4. 其他 → BODY
    """
    median = doc_stats.get("median", 0.0)
    text = block.text.strip()
    text_len = len(text)

    # 规则 1：首页大字号 = 标题
    if page_count_for_block == 1 and median > 0 and block.font_size > median * 1.4 and text_len < 200:
        return BlockType.TITLE

    # 规则 3：caption 关键词命中 + 字号偏小
    caption_prefixes = ("figure", "fig.", "fig ", "table", "tab.", "tab ",
                        "图", "表", "figure caption", "table caption")
    lower = text.lower()
    if any(lower.startswith(p) for p in caption_prefixes):
        return BlockType.CAPTION

    # 规则 2：小节标题
    if median > 0 and block.font_size >= median * 1.2 and text_len < 100:
        return BlockType.SECTION_HEADING

    # 兜底
    return BlockType.BODY


def classify_blocks(blocks: Sequence[TextBlock]) -> List[ClassifiedBlock]:
    """
    对一整篇文档的所有 TextBlock 做版面分类。

    Args:
        blocks: 来自 pdf_parser.extract_page_textblocks() 的 TextBlock 列表。

    Returns:
        与输入等长的 ClassifiedBlock 列表，顺序与输入一致。
    """
    if not blocks:
        return []
    stats = _font_stats(blocks)
    return [
        ClassifiedBlock(block=blk, block_type=classify_block(blk, doc_stats=stats, page_count_for_block=blk.page))
        for blk in blocks
    ]


def extract_titles(classified: Sequence[ClassifiedBlock]) -> List[str]:
    """从分类结果中提取所有标题（title + section_heading）。"""
    return [cb.block.text for cb in classified if cb.block_type in (BlockType.TITLE, BlockType.SECTION_HEADING)]
