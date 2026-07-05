"""figure_extractor 单元测试。"""
from __future__ import annotations

from pathlib import Path

import fitz

from src.ingest.figure_extractor import (
    ExtractedFigure,
    _render_bbox_to_png,
    extract_figures_from_page,
)
from src.ingest.layout_analyzer import BlockType, ClassifiedBlock
from src.ingest.pdf_parser import TextBlock


def _make_classified(text: str, page: int, y_top: float, block_type: BlockType) -> ClassifiedBlock:
    block = TextBlock(
        text=text,
        page=page,
        bbox=(0, y_top, 100, y_top + 20),
        block_no=0,
        font_size=10.0,
    )
    return ClassifiedBlock(block=block, block_type=block_type)


def test_render_bbox_to_png_creates_file(tmp_path: Path):
    """单页 PyMuPDF，bbox 裁剪应该写出 PNG。"""
    pdf_path = tmp_path / "tiny.pdf"
    # 写一个 1 页空白 PDF
    doc = fitz.open()
    page = doc.new_page(width=200, height=200)
    doc.save(str(pdf_path))
    doc.close()

    doc2 = fitz.open(pdf_path)
    page2 = doc2[0]
    out = tmp_path / "out" / "crop.png"
    result = _render_bbox_to_png(page2, (10, 10, 100, 100), out)
    doc2.close()

    assert result.exists()
    assert result.stat().st_size > 0


def test_extract_figures_from_page_finds_images(tmp_path: Path):
    """在 PDF 里贴一张真实图片，extract 应该能找到并裁剪。"""
    pdf_path = tmp_path / "with_img.pdf"
    # 先创建一个含 PNG 图片的 PDF
    png_path = tmp_path / "dot.png"
    # 50x50 红色 PNG
    import struct
    import zlib

    def make_png(w: int, h: int) -> bytes:
        # 极简 PNG：纯色块
        sig = b"\x89PNG\r\n\x1a\n"
        def chunk(typ, data):
            return struct.pack(">I", len(data)) + typ + data + struct.pack(">I", zlib.crc32(typ + data) & 0xffffffff)
        ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)  # 8-bit RGB
        raw = b""
        for _ in range(h):
            raw += b"\x00" + b"\xff\x00\x00" * w  # 红色
        idat = zlib.compress(raw)
        return sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")

    png_path.write_bytes(make_png(50, 50))

    doc = fitz.open()
    page = doc.new_page(width=400, height=400)
    page.insert_image(fitz.Rect(50, 50, 150, 150), filename=str(png_path))
    doc.save(str(pdf_path))
    doc.close()

    doc2 = fitz.open(pdf_path)
    page2 = doc2[0]
    figs_dir = tmp_path / "figs"
    figs = extract_figures_from_page(page2, page_number=1, figures_dir=figs_dir, caption_blocks=None)
    doc2.close()

    assert len(figs) >= 1
    assert figs[0].image_path.exists()
    assert figs[0].bbox[2] - figs[0].bbox[0] > 5  # 宽 > 5
    assert figs[0].caption is None  # 没传 caption_blocks


def test_extract_figures_pairs_caption(tmp_path: Path):
    """传入 caption 分类结果，应该正确配对。"""
    pdf_path = tmp_path / "with_img.pdf"  # 复用上面的 fixture 思路
    import struct
    import zlib

    def make_png(w, h):
        sig = b"\x89PNG\r\n\x1a\n"
        def chunk(typ, data):
            return struct.pack(">I", len(data)) + typ + data + struct.pack(">I", zlib.crc32(typ + data) & 0xffffffff)
        ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
        raw = b""
        for _ in range(h):
            raw += b"\x00" + b"\xff\x00\x00" * w
        return sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")

    png = tmp_path / "p.png"
    png.write_bytes(make_png(50, 50))
    doc = fitz.open()
    page = doc.new_page(width=400, height=400)
    page.insert_image(fitz.Rect(50, 50, 150, 150), filename=str(png))
    doc.save(str(pdf_path))
    doc.close()

    doc2 = fitz.open(pdf_path)
    page2 = doc2[0]
    # caption 在图下方 y=170
    captions = [_make_classified("Figure 1: A test figure", page=1, y_top=170, block_type=BlockType.CAPTION)]
    figs = extract_figures_from_page(page2, 1, tmp_path / "figs", caption_blocks=captions)
    doc2.close()

    assert len(figs) == 1
    assert figs[0].caption == "Figure 1: A test figure"
