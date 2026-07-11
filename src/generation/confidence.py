"""答案置信度与拒答策略。"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class ConfidenceDecision:
    """置信度判断结果。"""

    label: str
    should_reject: bool
    reason: str


REJECTION_MESSAGE = "无法基于当前检索证据可靠回答该问题。请尝试换一种问法，或确认论文中包含相关内容。"


def extract_confidence(answer: str) -> str:
    """从 LLM 输出中提取 high/medium/low。"""
    match = re.search(r"confidence\s*[:：]\s*(high|medium|low|高|中|低)", answer, re.IGNORECASE)
    if match:
        raw = match.group(1).lower()
        mapping = {"高": "high", "中": "medium", "低": "low"}
        return mapping.get(raw, raw)
    if "无法" in answer or "不足" in answer or "无法判断" in answer:
        return "low"
    return "medium"


def has_source_reference(answer: str) -> bool:
    """检查答案是否包含页码或 figure 来源。"""
    return bool(
        re.search(r"第\s*\d+\s*页|page\s*\d+|figure\s*\d+|fig\.?\s*\d+", answer, re.IGNORECASE)
    )


def assess_answer(answer: str) -> ConfidenceDecision:
    """根据置信度标签和页码引用判断是否建议拒答。"""
    label = extract_confidence(answer)
    if label == "low":
        return ConfidenceDecision(label=label, should_reject=True, reason="模型给出 low 置信度")
    if not has_source_reference(answer):
        return ConfidenceDecision(label=label, should_reject=True, reason="答案缺少页码或 figure 来源")
    return ConfidenceDecision(label=label, should_reject=False, reason="答案包含来源且置信度可接受")


def enforce_rejection(answer: str, decision: ConfidenceDecision) -> str:
    """把拒答决策落实到最终输出，避免继续展示不可信答案。"""
    if decision.should_reject:
        return REJECTION_MESSAGE
    return answer
