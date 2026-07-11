"""混合检索：文本向量、BM25、图片向量、RRF、可选 rerank。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from src.ingest.chunker import Chunk
from src.ingest.figure_extractor import ExtractedFigure
from src.retrieval.fusion import FusedHit, RankedItem, reciprocal_rank_fusion
from src.retrieval.index_store import IndexBundle
from src.retrieval.reranker import BGEReranker


@dataclass
class HybridSearchResult:
    """混合检索结果。"""

    text_hits: List[FusedHit] = field(default_factory=list)
    image_hits: List[FusedHit] = field(default_factory=list)
    reranked_chunks: List[Chunk] = field(default_factory=list)
    rerank_scores: List[float] = field(default_factory=list)


class HybridRetriever:
    """统一执行多路召回与融合。"""

    def __init__(self, bundle: IndexBundle, reranker: Optional[BGEReranker] = None) -> None:
        self.bundle = bundle
        self.reranker = reranker

    def search(
        self,
        query: str,
        *,
        recall_k: int = 10,
        final_k: int = 5,
        image_k: int = 3,
        use_reranker: bool = True,
    ) -> HybridSearchResult:
        """执行混合检索。"""
        if recall_k < 1 or final_k < 1 or image_k < 0:
            raise ValueError("recall_k/final_k 必须为正数，image_k 不能为负数")
        text_hits = self.bundle.text.search(query, top_k=recall_k)
        bm25_hits = self.bundle.bm25.search(query, top_k=recall_k)
        image_hits = self.bundle.image.search_by_text(query, top_k=image_k)

        text_items = [
            RankedItem(item_id=hit.chunk_id, score=hit.score, source="text_vector", payload=hit.chunk)
            for hit in text_hits
            if hit.chunk is not None
        ]
        bm25_items = [
            RankedItem(item_id=hit.chunk_id, score=hit.score, source="bm25", payload=hit.chunk)
            for hit in bm25_hits
            if hit.chunk is not None
        ]
        image_items = [
            RankedItem(item_id=hit.figure_id, score=hit.score, source="image_vector", payload=hit.figure)
            for hit in image_hits
            if hit.figure is not None
        ]

        fused_text = reciprocal_rank_fusion([text_items, bm25_items], top_k=max(recall_k, final_k))
        fused_images = reciprocal_rank_fusion([image_items], top_k=image_k)

        chunks = [hit.payload for hit in fused_text if isinstance(hit.payload, Chunk)]
        reranked_chunks: List[Chunk] = chunks[:final_k]
        rerank_scores: List[float] = []
        if use_reranker and self.reranker is not None and chunks:
            try:
                reranked = self.reranker.rerank(query, chunks, top_k=final_k)
                reranked_chunks = [item.chunk for item in reranked]
                rerank_scores = [item.score for item in reranked]
            except Exception as exc:
                print(f"[reranker] 跳过重排: {exc}")

        return HybridSearchResult(
            text_hits=fused_text[:final_k],
            image_hits=fused_images,
            reranked_chunks=reranked_chunks,
            rerank_scores=rerank_scores,
        )
