"""confidence 单元测试。"""
from __future__ import annotations

from src.generation.confidence import assess_answer, enforce_rejection, extract_confidence


def test_extract_confidence_label():
    assert extract_confidence("confidence：high") == "high"
    assert extract_confidence("confidence: low") == "low"


def test_assess_rejects_missing_page_reference():
    decision = assess_answer("答案：Transformer 是模型。confidence：high")
    assert decision.should_reject is True


def test_assess_accepts_page_reference():
    decision = assess_answer("答案：见第 3 页。confidence：medium")
    assert decision.should_reject is False


def test_enforce_rejection_replaces_untrusted_answer():
    answer = "这是一个没有来源的答案。confidence：high"
    decision = assess_answer(answer)

    final_answer = enforce_rejection(answer, decision)

    assert answer not in final_answer
    assert "无法基于当前检索证据可靠回答" in final_answer


def test_enforce_rejection_keeps_accepted_answer():
    answer = "答案见第 3 页。confidence：medium"
    assert enforce_rejection(answer, assess_answer(answer)) == answer
