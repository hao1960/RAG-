"""table_detector 单元测试。"""
from __future__ import annotations

from src.ingest.pdf_parser import TextBlock
from src.ingest.table_detector import detect_table_candidates, looks_like_table


def _block(text: str) -> TextBlock:
    return TextBlock(text=text, page=1, bbox=(0, 0, 10, 10), block_no=1)


def test_looks_like_table_caption():
    assert looks_like_table("Table 1: Results on WMT14")


def test_detect_table_candidates_numeric_rows():
    text = "Model\nbase  27.3  28.4  41.8\nbig   28.4  29.1  42.0"
    candidates = detect_table_candidates([_block("plain paragraph"), _block(text)])
    assert len(candidates) == 1
    assert candidates[0].reason in {"aligned_columns", "numeric_rows"}
