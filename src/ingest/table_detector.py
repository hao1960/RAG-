"""轻量表格检测模块。

不引入 Camelot、Tabula 等外部工具，先通过文本形态识别可能的表格块。
这能让预处理产物中包含 table 候选元数据，后续再替换为更强的表格解析器。
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional

from src.ingest.pdf_parser import TextBlock
from src.utils.file_utils import save_json


_TABLE_CAPTION_RE = re.compile(r"^\s*(table|tab\.|表)\s*\d*", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"\S+\s{2,}\S+")
_NUMERIC_ROW_RE = re.compile(r"(\d+(\.\d+)?\s+){3,}")


@dataclass
class TableCandidate:
    """可能的表格片段。"""

    page: int
    block_no: int
    bbox: tuple
    text: str
    reason: str

    def to_dict(self) -> dict:
        data = asdict(self)
        data["bbox"] = list(self.bbox)
        return data


def classify_table_reason(text: str) -> Optional[str]:
    """返回文本像表格的原因；不是表格则返回 None。"""
    stripped = text.strip()
    if not stripped:
        return None
    if _TABLE_CAPTION_RE.search(stripped):
        return "table_caption"
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if len(lines) >= 2 and sum(1 for line in lines if _MULTI_SPACE_RE.search(line)) >= 2:
        return "aligned_columns"
    if len(lines) >= 2 and sum(1 for line in lines if _NUMERIC_ROW_RE.search(line)) >= 1:
        return "numeric_rows"
    return None


def looks_like_table(text: str) -> bool:
    """判断文本是否像表格。"""
    return classify_table_reason(text) is not None


def detect_table_candidates(blocks: Iterable[TextBlock]) -> List[TableCandidate]:
    """从文本块中检测表格候选。"""
    candidates: List[TableCandidate] = []
    for block in blocks:
        reason = classify_table_reason(block.text)
        if reason is None:
            continue
        candidates.append(
            TableCandidate(
                page=block.page,
                block_no=block.block_no,
                bbox=block.bbox,
                text=block.text,
                reason=reason,
            )
        )
    return candidates


def save_table_candidates(candidates: Iterable[TableCandidate], output_path: Path) -> None:
    """保存表格候选到 JSON。"""
    save_json([candidate.to_dict() for candidate in candidates], output_path)
