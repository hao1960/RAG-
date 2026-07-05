"""
公式识别模块（可选增强）。

学术论文里的数学公式是重要内容。我们留一个轻量占位实现：
- 检测含数学符号的段落
- 调用 pix2tex（LaTeX-OCR）把图片公式转为 LaTeX 字符串

注意：
- pix2tex 需要单独 pip install pix2tex[gui]（未在 requirements.txt 锁）
- 公式识别耗时长，建议在阶段 1 MVP 里**先跳过**（空跑），后续按需启用
- 用 lazy import，避免没装 pix2tex 时整个模块 import 失败
"""
from __future__ import annotations

import re
from typing import List, Optional

from src.ingest.pdf_parser import TextBlock

# 常见数学符号 / LaTeX 命令特征
_MATH_HINT = re.compile(r"[∑∏∫∂∇∈∀∃≤≥≠±×÷√]|\$[^$]+\$|\\\\[a-zA-Z]+")


def looks_like_formula(text: str) -> bool:
    """
    粗略判断一段文本是否含数学公式。

    这是启发式判断，**仅用于提示**——真正要识别公式图片还得用 pix2tex。
    """
    return bool(_MATH_HINT.search(text))


def extract_inline_formula_text(text_block: TextBlock) -> Optional[str]:
    """
    从一个文本块中提取形如 $...$ 的行内公式。

    Returns:
        第一个匹配到的 $...$ 字符串，没有则返回 None。
    """
    match = re.search(r"\$([^$]+)\$", text_block.text)
    return match.group(1).strip() if match else None


def image_to_latex(image_path) -> str:
    """
    把图片公式转 LaTeX（占位实现，需要 pix2tex 才能用）。

    Args:
        image_path: 公式图片路径。

    Returns:
        LaTeX 字符串。pix2tex 未装时返回空字符串 + 警告。
    """
    try:
        from pix2tex.cli import LatexOCR  # type: ignore
    except ImportError:
        return ""  # 未装就静默返回
    model = LatexOCR()
    return model(str(image_path))
