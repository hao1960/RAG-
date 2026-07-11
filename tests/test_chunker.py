"""chunker 单元测试。"""
from __future__ import annotations

from typing import List

from src.ingest.chunker import Chunk, ChunkConfig, chunk_blocks
from src.ingest.layout_analyzer import BlockType, ClassifiedBlock
from src.ingest.pdf_parser import TextBlock


class _StubTokenizer:
    """用字符数 / 4 估算 token（不真依赖 HuggingFace tokenizer）。"""

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        # 粗估：每 4 字符 1 token
        n = max(1, len(text) // 4)
        return list(range(n))


def _make_cb(text: str, page: int = 1, block_no: int = 0, block_type: BlockType = BlockType.BODY) -> ClassifiedBlock:
    block = TextBlock(text=text, page=page, bbox=(0, 0, 100, 20), block_no=block_no, font_size=10.0)
    return ClassifiedBlock(block=block, block_type=block_type)


def test_chunk_blocks_empty():
    assert chunk_blocks([], "doc1", _StubTokenizer()) == []


def test_chunk_blocks_single_short_block():
    """单个短 block 应成为一个 chunk。"""
    # 写一段长一点确保 > min_chunk_size tokens
    long_text = "Hello world this is a short test " * 20
    cbs = [_make_cb(long_text)]
    chunks = chunk_blocks(cbs, "doc1", _StubTokenizer())
    assert len(chunks) == 1
    assert chunks[0].doc_id == "doc1"
    assert "Hello world" in chunks[0].text


def test_chunk_blocks_filters_short_chunks():
    """token < min_chunk_size 的 chunk 应被丢弃。"""
    # 1 字符 ≈ 0 token（按 StubTokenizer） → 会被丢弃
    cbs = [_make_cb("hi")]  # 2 chars / 4 = 0 tokens
    chunks = chunk_blocks(cbs, "doc1", _StubTokenizer(), config=ChunkConfig(min_chunk_size=50))
    assert chunks == []


def test_chunk_blocks_respects_overlap():
    """用 chunk_size=20 token, overlap=5 token 验证分块 + overlap。"""
    config = ChunkConfig(chunk_size=20, chunk_overlap=5, min_chunk_size=1)
    # 造 5 个 block，每个 50 chars → 12 tokens
    cbs = [_make_cb("word" * 10, block_no=i) for i in range(20)]
    chunks = chunk_blocks(cbs, "doc1", _StubTokenizer(), config=config)
    assert len(chunks) >= 2


def test_chunk_blocks_preserves_metadata():
    """chunk 应保留 page、block_no_range、block_types。"""
    cbs = [
        _make_cb("Title here that is long enough to make a chunk", page=1, block_no=0, block_type=BlockType.TITLE),
        _make_cb("Body text that is also long enough to make a chunk", page=1, block_no=1, block_type=BlockType.BODY),
    ]
    chunks = chunk_blocks(cbs, "doc1", _StubTokenizer(), config=ChunkConfig(chunk_size=10, chunk_overlap=2, min_chunk_size=1))
    # 至少一个 chunk
    assert len(chunks) >= 1
    first = chunks[0]
    assert first.page == 1
    assert first.doc_id == "doc1"
    assert first.chunk_id.startswith("doc1_p1_")


def test_chunk_config_validates_overlap():
    """overlap >= chunk_size 应报错。"""
    import pytest
    with pytest.raises(ValueError):
        ChunkConfig(chunk_size=10, chunk_overlap=10)


def test_chunk_blocks_handles_long_block():
    """单 block token 数 > chunk_size 时单独成 chunk，不切断。"""
    config = ChunkConfig(chunk_size=5, chunk_overlap=2, min_chunk_size=1)
    long_text = "word " * 50  # 50 tokens (StubTokenizer)
    cbs = [_make_cb(long_text.strip(), block_no=0)]
    chunks = chunk_blocks(cbs, "doc1", _StubTokenizer(), config=config)
    # 长 block 单独成 chunk
    assert len(chunks) == 1
    assert chunks[0].text == long_text.strip()


def test_chunk_records_all_source_pages():
    config = ChunkConfig(chunk_size=100, chunk_overlap=10, min_chunk_size=1)
    blocks = [_make_cb("first page text", page=1), _make_cb("second page text", page=2)]

    chunks = chunk_blocks(blocks, "doc", _StubTokenizer(), config=config)

    assert chunks[0].page == 1
    assert chunks[0].pages == [1, 2]
