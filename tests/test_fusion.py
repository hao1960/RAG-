"""fusion 单元测试。"""
from __future__ import annotations

from src.retrieval.fusion import RankedItem, reciprocal_rank_fusion


def test_rrf_merges_same_item_from_multiple_sources():
    a = [
        RankedItem(item_id="c1", score=0.9, source="text", payload="c1"),
        RankedItem(item_id="c2", score=0.8, source="text", payload="c2"),
    ]
    b = [
        RankedItem(item_id="c2", score=3.0, source="bm25", payload="c2"),
        RankedItem(item_id="c3", score=2.0, source="bm25", payload="c3"),
    ]

    hits = reciprocal_rank_fusion([a, b], top_k=3)

    assert hits[0].item_id == "c2"
    assert hits[0].sources == ["text", "bm25"]
    assert len(hits) == 3


def test_rrf_respects_top_k():
    ranked = [[RankedItem(item_id=f"c{i}", score=1.0, source="x", payload=i) for i in range(5)]]
    hits = reciprocal_rank_fusion(ranked, top_k=2)
    assert len(hits) == 2
