"""
Figure 提取模块。

从已解析的 PDF 中找出 figure 区域，裁剪为独立图片文件保存。

设计选择：
- 不依赖 detectron2 / layoutparser 这类重模型
- 用 PyMuPDF 的 page.get_images() + page.get_image_bbox() 拿图片原生位置
- 用 layout_analyzer 的 caption 分类结果做"图注配对"
- 复杂版面（多图并列）的论文效果会下降，但 4 周项目够用

输出：
- data/processed/<stem>/figures/figure_001.png 等裁剪后的图片
- data/processed/<stem>/figures.json — figure 元信息（caption, page, bbox, path）

依赖：Week 1 的 pdf_parser.py + layout_analyzer.py
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional

import fitz  # PyMuPDF

from src.ingest.layout_analyzer import BlockType, ClassifiedBlock
from src.ingest.pdf_parser import ParsedPage
from src.utils.file_utils import ensure_dir, save_json


@dataclass
class ExtractedFigure:
    """一篇 PDF 中的一张 figure。"""
    figure_id: str  # e.g. "fig_001"
    page: int
    bbox: tuple  # (x0, y0, x1, y1) in PDF points
    image_path: Optional[Path]  # 裁剪后 PNG 的路径
    caption: Optional[str]  # 关联的 caption 文本
    source_image_index: int  # PyMuPDF page.get_images() 的索引


def _render_bbox_to_png(
    page: fitz.Page,
    bbox: tuple,
    output_path: Path,
    *,
    dpi: int = 200,
) -> Path:
    """
    把页面的某个 bbox 区域裁剪并渲染为 PNG。

    Args:
        page: fitz.Page 对象。
        bbox: (x0, y0, x1, y1) 裁剪区域（PDF 坐标系，points）。
        output_path: 输出 PNG 路径。
        dpi: 渲染分辨率。

    Returns:
        实际写入路径。
    """
    ensure_dir(output_path.parent)
    # PyMuPDF 的 clip 参数接受 Rect（按 points）
    clip = fitz.Rect(*bbox)
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, clip=clip, alpha=False)
    pix.save(str(output_path))
    return output_path


def extract_figures_from_page(
    page_obj: fitz.Page,
    page_number: int,
    figures_dir: Path,
    *,
    caption_blocks: Optional[List[ClassifiedBlock]] = None,
    dpi: int = 200,
) -> List[ExtractedFigure]:
    """
    从单页 PDF 中提取所有 figure（图片型）。

    Args:
        page_obj: fitz.Page 对象。
        page_number: 1-indexed 页码。
        figures_dir: 裁剪图片的输出目录。
        caption_blocks: 当前页的 caption 分类结果（用于"图-注配对"）。
        dpi: 渲染分辨率。

    Returns:
        ExtractedFigure 列表（按 PyMuPDF 给出图片的顺序）。
    """
    figures: List[ExtractedFigure] = []
    image_list = page_obj.get_images(full=True)

    for img_idx, img in enumerate(image_list):
        xref = img[0]
        try:
            # get_image_bbox 返回 PDF points
            bbox = page_obj.get_image_bbox(img)
        except Exception:
            # 部分老旧 PDF 拿不到 bbox，跳过
            continue
        if bbox.is_empty or bbox.width < 5 or bbox.height < 5:
            # 过滤掉超小图（很可能是装饰性 icon）
            continue

        figure_id = f"fig_{page_number:03d}_{img_idx + 1:02d}"
        image_path = figures_dir / f"{figure_id}.png"
        _render_bbox_to_png(page_obj, tuple(bbox), image_path, dpi=dpi)

        # 配对 caption：选同页 + y 坐标最接近图片下方的 caption
        caption_text: Optional[str] = None
        if caption_blocks:
            candidates = [
                cb for cb in caption_blocks
                if cb.block.page == page_number
                and cb.block_type == BlockType.CAPTION
                and cb.block.bbox[1] >= bbox.y1 - 5  # caption 顶部在图片底部附近
            ]
            if candidates:
                # 取距离最近的
                candidates.sort(key=lambda cb: abs(cb.block.bbox[1] - bbox.y1))
                caption_text = candidates[0].block.text

        figures.append(
            ExtractedFigure(
                figure_id=figure_id,
                page=page_number,
                bbox=tuple(bbox),
                image_path=image_path,
                caption=caption_text,
                source_image_index=img_idx,
            )
        )
    return figures


def extract_figures_from_pdf(
    pdf_path: Path,
    output_dir: Path,
    classified_blocks: List[ClassifiedBlock],
    *,
    dpi: int = 200,
) -> List[ExtractedFigure]:
    """
    一站式：从 PDF 中提取所有 figure，配套 caption，存盘。

    Args:
        pdf_path: PDF 路径。
        output_dir: 根输出目录（figures/ 子目录和 figures.json 会建在这里）。
        classified_blocks: 全文档的版面分类结果（来自 layout_analyzer.classify_blocks）。
        dpi: 渲染分辨率。

    Returns:
        所有页的 ExtractedFigure 列表（按页码 + 图片索引顺序）。
    """
    figures_dir = ensure_dir(output_dir / "figures")
    doc = fitz.open(pdf_path)
    all_figures: List[ExtractedFigure] = []
    try:
        for page_idx in range(len(doc)):
            page_number = page_idx + 1
            page_obj = doc[page_idx]
            page_figs = extract_figures_from_page(
                page_obj,
                page_number,
                figures_dir,
                caption_blocks=classified_blocks,
                dpi=dpi,
            )
            all_figures.extend(page_figs)
    finally:
        doc.close()

    # 存 JSON 元信息
    payload = [
        {
            "figure_id": f.figure_id,
            "page": f.page,
            "bbox": list(f.bbox),
            "image_path": str(f.image_path.relative_to(output_dir)) if f.image_path else None,
            "caption": f.caption,
            "source_image_index": f.source_image_index,
        }
        for f in all_figures
    ]
    save_json(payload, output_dir / "figures.json")
    return all_figures
