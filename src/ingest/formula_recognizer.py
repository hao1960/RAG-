"""轻量公式识别模块。

本模块不依赖 pix2tex 等重模型，先用规则从文本块中识别可能包含公式的内容，
并保留页码、bbox 和识别原因。后续如果需要图片公式转 LaTeX，可在
image_to_latex() 中接入 pix2tex 或 MathPix。
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional

from src.ingest.pdf_parser import TextBlock
from src.utils.file_utils import save_json


_INLINE_LATEX_RE = re.compile(r"\$([^$]+)\$")
_LATEX_COMMAND_RE = re.compile(r"\\[a-zA-Z]+")
_MATH_SYMBOL_RE = re.compile(r"[∑∏∫√∞≈≠≤≥±×÷∂∇α-ωΑ-Ω]")
_EQUATION_SHAPE_RE = re.compile(r"(^|[^A-Za-z])([a-zA-Z]\s*[=<>]\s*[^,.;:]+)")


@dataclass
class FormulaCandidate:
    """可能的公式片段。"""

    page: int
    block_no: int
    bbox: tuple
    text: str
    inline_latex: Optional[str]
    reason: str

    def to_dict(self) -> dict:
        data = asdict(self)
        data["bbox"] = list(self.bbox)
        return data


def extract_inline_formula_text(text_block: TextBlock) -> Optional[str]:
    """提取形如 $...$ 的第一个行内 LaTeX 公式。"""
    match = _INLINE_LATEX_RE.search(text_block.text)
    return match.group(1).strip() if match else None


def classify_formula_reason(text: str) -> Optional[str]:
    """返回文本像公式的原因；不是公式则返回 None。"""
    stripped = text.strip()
    if not stripped:
        return None
    if _INLINE_LATEX_RE.search(stripped):
        return "inline_latex"
    if _LATEX_COMMAND_RE.search(stripped):
        return "latex_command"
    if _MATH_SYMBOL_RE.search(stripped):
        return "math_symbol"
    if _EQUATION_SHAPE_RE.search(stripped) and len(stripped) <= 220:
        return "equation_shape"
    return None


def looks_like_formula(text: str) -> bool:
    """判断文本是否像公式。"""
    return classify_formula_reason(text) is not None


def detect_formula_candidates(blocks: Iterable[TextBlock]) -> List[FormulaCandidate]:
    """从文本块中检测公式候选。"""
    candidates: List[FormulaCandidate] = []
    for block in blocks:
        reason = classify_formula_reason(block.text)
        if reason is None:
            continue
        candidates.append(
            FormulaCandidate(
                page=block.page,
                block_no=block.block_no,
                bbox=block.bbox,
                text=block.text,
                inline_latex=extract_inline_formula_text(block),
                reason=reason,
            )
        )
    return candidates


def save_formula_candidates(candidates: Iterable[FormulaCandidate], output_path: Path) -> None:
    """保存公式候选到 JSON。"""
    save_json([candidate.to_dict() for candidate in candidates], output_path)


def image_to_latex(image_path) -> str:
    """把图片公式转 LaTeX；未安装 pix2tex 时返回空字符串。"""
    try:
        from pix2tex.cli import LatexOCR  # type: ignore
    except ImportError:
        return ""
    model = LatexOCR()
    return model(str(image_path))
