"""confidence 单元测试。"""
from __future__ import annotations

from src.generation.confidence import assess_answer, extract_confidence


def test_extract_confidence_label():
    assert extract_confidence("confidence：high") == "high"
    assert extract_confidence("confidence: low") == "low"


def test_assess_rejects_missing_page_reference():
    decision = assess_answer("答案：Transformer 是模型。confidence：high")
    assert decision.should_reject is True


def test_assess_accepts_page_reference():
    decision = assess_answer("答案：见第 3 页。confidence：medium")
    assert decision.should_reject is False
