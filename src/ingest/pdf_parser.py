"""
PDF 解析模块：把学术论文 PDF 拆成可处理的结构化单元。

主要功能：
1. pdf_to_images() — 把 PDF 每页渲染为 PNG 图片
2. extract_page_text() — 从单页提取文字 + 位置信息
3. parse_pdf() — 一站式解析，返回结构化数据

设计原则：
- 优先使用 PyMuPDF 自带的文本提取（不依赖 OCR）
- 保留页码、坐标信息，方便后续版面分析
- 函数粒度小，便于单独测试
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import fitz  # PyMuPDF

from src.utils.file_utils import ensure_dir


@dataclass
class TextBlock:
    """PDF 中一个文本块（通常对应一段或一行）。"""
    text: str
    page: int
    bbox: tuple  # (x0, y0, x1, y1) in PDF points
    block_no: int
    font_size: float = 0.0
    font_name: str = ""


@dataclass
class ParsedPage:
    """PDF 中一页的解析结果。"""
    page_number: int  # 1-indexed
    image_path: Optional[Path] = None  # 渲染后的 PNG 路径
    text_blocks: List[TextBlock] = field(default_factory=list)
    raw_text: str = ""  # 按阅读顺序拼接的全文


@dataclass
class ParsedDocument:
    """整篇 PDF 的解析结果。"""
    pdf_path: Path
    pages: List[ParsedPage] = field(default_factory=list)

    @property
    def total_pages(self) -> int:
        return len(self.pages)
