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


def open_pdf(pdf_path: Path) -> fitz.Document:
    """
    打开一个 PDF 文件并返回 fitz.Document 对象。

    Args:
        pdf_path: PDF 文件路径。

    Returns:
        fitz.Document: PyMuPDF 的文档对象。

    Raises:
        FileNotFoundError: 文件不存在时。
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF 文件不存在: {pdf_path}")
    return fitz.open(pdf_path)


def render_page_to_image(
    page: fitz.Page,
    output_path: Path,
    *,
    dpi: int = 200,
) -> Path:
    """
    把单页 PDF 渲染为 PNG 图片。

    Args:
        page: fitz.Page 对象。
        output_path: 输出 PNG 路径（包含文件名）。
        dpi: 渲染分辨率，默认 200（DPI 越高越清晰，文件也越大）。

    Returns:
        实际写入的图片路径。
    """
    ensure_dir(output_path.parent)
    # 1 英寸 = 72 PDF points；矩阵缩放 = dpi / 72
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    pix.save(str(output_path))
    return output_path


def pdf_to_images(
    pdf_path: Path,
    output_dir: Path,
    *,
    dpi: int = 200,
    image_format: str = "png",
) -> List[Path]:
    """
    把 PDF 每页渲染为图片，按页码顺序返回路径列表。

    Args:
        pdf_path: 输入 PDF 路径。
        output_dir: 输出图片目录（自动创建）。
        dpi: 渲染分辨率。
        image_format: 图片后缀（png/jpg 等）。

    Returns:
        按页码顺序排列的图片路径列表（index 0 = 第 1 页）。
    """
    doc = open_pdf(pdf_path)
    image_paths: List[Path] = []
    try:
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            output_path = output_dir / f"page_{page_idx + 1:04d}.{image_format}"
            render_page_to_image(page, output_path, dpi=dpi)
            image_paths.append(output_path)
    finally:
        doc.close()
    return image_paths


def extract_page_textblocks(page: fitz.Page, page_number: int) -> List[TextBlock]:
    """
    从单页提取所有文本块（含位置和字体信息）。

    PyMuPDF 的 page.get_text("dict") 返回层级结构：
    page → blocks → lines → spans
    我们把每个 block 拍平为一个 TextBlock（text 字段是行拼接的结果）。

    Args:
        page: fitz.Page 对象。
        page_number: 页码（1-indexed），便于在 TextBlock 中保留。

    Returns:
        TextBlock 列表，按 PDF 中出现的顺序。
    """
    raw = page.get_text("dict")
    blocks: List[TextBlock] = []
    for block_no, block in enumerate(raw.get("blocks", [])):
        if block.get("type") != 0:  # 0 = text block, 1 = image block
            continue
        # 把一个 block 内所有 line 的 text 拼起来
        lines = block.get("lines", [])
        text_pieces: List[str] = []
        first_span = None
        for line in lines:
            for span in line.get("spans", []):
                if first_span is None:
                    first_span = span
                text_pieces.append(span.get("text", ""))
        text = "".join(text_pieces).strip()
        if not text:
            continue
        # 字体大小取第一个 span 的
        font_size = first_span.get("size", 0.0) if first_span else 0.0
        font_name = first_span.get("font", "") if first_span else ""
        blocks.append(
            TextBlock(
                text=text,
                page=page_number,
                bbox=tuple(block.get("bbox", (0, 0, 0, 0))),
                block_no=block_no,
                font_size=font_size,
                font_name=font_name,
            )
        )
    return blocks


def extract_page_raw_text(page: fitz.Page) -> str:
    """
    提取单页纯文本（按阅读顺序拼接的全文）。

    Args:
        page: fitz.Page 对象。

    Returns:
        单页完整文本字符串。
    """
    return page.get_text("text")


def parse_pdf(
    pdf_path: Path,
    output_image_dir: Optional[Path] = None,
    *,
    dpi: int = 200,
    render_images: bool = True,
) -> ParsedDocument:
    """
    一站式解析：把整本 PDF 拆成 ParsedDocument。

    Args:
        pdf_path: 输入 PDF 路径。
        output_image_dir: 渲染图片的输出目录（None 时不渲染）。
        dpi: 渲染分辨率。
        render_images: 是否渲染每页为 PNG。版面分析不依赖图片时关掉可加速。

    Returns:
        ParsedDocument 对象，含每页的文本块和原文。
    """
    doc = open_pdf(pdf_path)
    document = ParsedDocument(pdf_path=pdf_path)
    try:
        for page_idx in range(len(doc)):
            page_number = page_idx + 1
            page = doc[page_idx]
            parsed_page = ParsedPage(
                page_number=page_number,
                text_blocks=extract_page_textblocks(page, page_number),
                raw_text=extract_page_raw_text(page),
            )
            if render_images and output_image_dir is not None:
                image_path = output_image_dir / f"page_{page_number:04d}.png"
                render_page_to_image(page, image_path, dpi=dpi)
                parsed_page.image_path = image_path
            document.pages.append(parsed_page)
    finally:
        doc.close()
    return document
