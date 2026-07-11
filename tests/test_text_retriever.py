"""文本索引磁盘格式与一致性回归测试。"""
from __future__ import annotations

import numpy as np

from src.ingest.chunker import Chunk
from src.retrieval.text_retriever import TextRetriever


def test_text_index_round_trip_supports_unicode_path(tmp_path):
    import faiss

    chunk = Chunk(chunk_id="doc_c1", doc_id="doc", text="text", page=1, pages=[1])
    retriever = TextRetriever()
    retriever.chunks = [chunk]
    retriever.dim = 2
    retriever.index = faiss.IndexFlatIP(2)
    retriever.index.add(np.array([[1.0, 0.0]], dtype="float32"))
    index_dir = tmp_path / "中文索引"

    retriever.save(index_dir)
    loaded = TextRetriever()
    loaded.load(index_dir)

    assert loaded.index.ntotal == 1
    assert loaded.chunks[0].pages == [1]
