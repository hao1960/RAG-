"""formula_recognizer 单元测试。"""
from __future__ import annotations

from src.ingest.formula_recognizer import detect_formula_candidates, extract_inline_formula_text, looks_like_formula
from src.ingest.pdf_parser import TextBlock


def _block(text: str) -> TextBlock:
    return TextBlock(text=text, page=1, bbox=(0, 0, 10, 10), block_no=1)


def test_extract_inline_formula_text():
    assert extract_inline_formula_text(_block("loss is $L = x + y$ here")) == "L = x + y"


def test_looks_like_formula_symbol():
    assert looks_like_formula("attention = softmax(QK^T / √d)")


def test_detect_formula_candidates():
    candidates = detect_formula_candidates([_block("normal text"), _block("y = Wx + b")])
    assert len(candidates) == 1
    assert candidates[0].reason == "equation_shape"
