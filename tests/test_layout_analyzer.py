"""layout_analyzer 单元测试。"""
from __future__ import annotations

from src.ingest.layout_analyzer import (
    BlockType,
    classify_block,
    classify_blocks,
    extract_titles,
)
from src.ingest.pdf_parser import TextBlock


def _make_block(text: str, font_size: float, page: int = 1, block_no: int = 0) -> TextBlock:
    return TextBlock(
        text=text,
        page=page,
        bbox=(0, 0, 100, 20),
        block_no=block_no,
        font_size=font_size,
    )


def test_classify_block_title_on_page1():
    """首页大字号短文本应该被识别为标题。"""
    blocks = [
        _make_block("Attention Is All You Need", 24.0, page=1, block_no=0),
        _make_block("Vaswani et al.", 12.0, page=1, block_no=1),
        _make_block("Abstract: We propose...", 10.0, page=1, block_no=2),
    ]
    classified = classify_blocks(blocks)
    types = [cb.block_type for cb in classified]
    assert types[0] == BlockType.TITLE
    assert types[1] == BlockType.BODY
    assert types[2] == BlockType.BODY


def test_classify_block_caption():
    """以 Figure/Table 开头的应该被识别为 caption。"""
    block = _make_block("Figure 1: Model architecture overview", 9.0, page=2)
    classified = classify_block(block, doc_stats={"median": 10.0, "mode": 10.0, "max": 24, "min": 8}, page_count_for_block=2)
    assert classified == BlockType.CAPTION


def test_classify_block_section_heading():
    """字号偏大且文本短应该被识别为小节标题。"""
    block = _make_block("3. Method", 14.0, page=2)
    classified = classify_block(block, doc_stats={"median": 10.0, "mode": 10.0, "max": 24, "min": 8}, page_count_for_block=2)
    assert classified == BlockType.SECTION_HEADING


def test_classify_block_body_default():
    """普通正文应该归为 BODY。"""
    block = _make_block("This is a normal paragraph in the body of the paper.", 10.0, page=2)
    classified = classify_block(block, doc_stats={"median": 10.0, "mode": 10.0, "max": 24, "min": 8}, page_count_for_block=2)
    assert classified == BlockType.BODY


def test_extract_titles_includes_title_and_section_headings():
    blocks = [
        _make_block("Title of Paper", 24.0, page=1),
        _make_block("Abstract", 16.0, page=1),
        _make_block("This is body text.", 10.0, page=1),
        _make_block("Figure 1: caption", 9.0, page=2),
    ]
    classified = classify_blocks(blocks)
    titles = extract_titles(classified)
    assert "Title of Paper" in titles
    assert "Abstract" in titles
    assert "This is body text." not in titles


def test_classify_blocks_empty_input():
    assert classify_blocks([]) == []
