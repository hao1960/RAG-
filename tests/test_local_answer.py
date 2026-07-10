"""local_answer 单元测试。"""
from __future__ import annotations

from src.generation.local_answer import format_local_answer, generate_local_answer
from src.ingest.chunker import Chunk


def _chunk(text: str, page: int = 2) -> Chunk:
    return Chunk(
        chunk_id="sample_p2_c0001",
        doc_id="sample",
        text=text,
        page=page,
        block_no_range=(1, 2),
        block_types=["body"],
        token_count=20,
    )


def test_generate_local_answer_uses_sources():
    answer = generate_local_answer("What is Transformer?", [_chunk("Transformer uses attention.")], [])

    assert "Transformer uses attention." in answer.answer
    assert answer.sources == ["第 2 页，sample_p2_c0001"]
    assert answer.confidence == "medium"


def test_generate_local_answer_empty_context():
    answer = generate_local_answer("unknown", [], [])

    assert "未找到足够材料" in answer.answer
    assert answer.sources == []
    assert answer.confidence == "low"


def test_format_local_answer_includes_confidence():
    answer = generate_local_answer("What is Transformer?", [_chunk("Transformer uses attention.")], [])
    text = format_local_answer(answer)

    assert "confidence：medium" in text
    assert "来源：" in text
