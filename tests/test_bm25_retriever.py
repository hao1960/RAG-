"""bm25_retriever 单元测试（不依赖深度学习模型）。"""
from __future__ import annotations

from src.ingest.chunker import Chunk
from src.retrieval.bm25_retriever import BM25Retriever, tokenize


def _make_chunk(chunk_id: str, text: str, page: int = 1) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="test",
        text=text,
        page=page,
        block_no_range=(0, 0),
        block_types=["body"],
        token_count=len(text.split()),
    )


def test_tokenize_english():
    """英文文本应按单词+标点切分。"""
    tokens = tokenize("Hello, World! This is a test.")
    assert "hello" in tokens
    assert "world" in tokens
    assert "test" in tokens
    # 标点应被过滤
    assert "," not in tokens
    assert "!" not in tokens


def test_tokenize_chinese_char_level():
    """中文按单字切。"""
    tokens = tokenize("深度学习模型")
    assert "深" in tokens
    assert "度" in tokens
    assert "学" in tokens
    assert "习" in tokens
    assert "模" in tokens
    assert "型" in tokens


def test_tokenize_mixed():
    """中英文混合都能切。"""
    tokens = tokenize("Transformer 注意力机制")
    assert "transformer" in tokens
    assert "注" in tokens
    assert "意" in tokens
    assert "力" in tokens


def test_bm25_empty_corpus():
    """空语料应返回空 hits。"""
    r = BM25Retriever()
    assert r.search("anything", top_k=5) == []


def test_bm25_search_finds_relevant_chunk():
    """BM25 应该返回与查询词匹配的 chunk。"""
    r = BM25Retriever()
    chunks = [
        _make_chunk("c1", "深度学习是一种机器学习方法，使用神经网络进行特征提取"),
        _make_chunk("c2", "Transformer 是一种基于注意力机制的深度学习模型"),
        _make_chunk("c3", "RAG 是检索增强生成，结合了检索和生成两个阶段"),
    ]
    r.add_chunks(chunks)

    hits = r.search("Transformer 注意力", top_k=3)
    assert len(hits) >= 1
    # c2 包含 "Transformer" 和 "注意力"，应该排第一
    assert hits[0].chunk_id == "c2"


def test_bm25_scores_are_nonnegative():
    chunks = [
        _make_chunk("c1", "alpha beta gamma"),
        _make_chunk("c2", "delta epsilon zeta"),
    ]
    r = BM25Retriever()
    r.add_chunks(chunks)
    hits = r.search("alpha", top_k=5)
    for h in hits:
        assert h.score >= 0


def test_bm25_search_top_k_limit():
    chunks = [_make_chunk(f"c{i}", f"topic {i}") for i in range(20)]
    r = BM25Retriever()
    r.add_chunks(chunks)
    hits = r.search("topic", top_k=5)
    assert len(hits) == 5


def test_bm25_save_load_roundtrip(tmp_path):
    chunks = [
        _make_chunk("c1", "machine learning is fun"),
        _make_chunk("c2", "deep learning is also fun"),
    ]
    r = BM25Retriever()
    r.add_chunks(chunks)
    r.save(tmp_path)

    r2 = BM25Retriever()
    r2.load(tmp_path)
    assert len(r2.chunks) == 2

    hits = r2.search("learning", top_k=3)
    assert len(hits) == 2
    # rank-bm25 在小 corpus 下可能算负分；只要 != 0 就算命中
    assert all(h.score != 0 for h in hits)
