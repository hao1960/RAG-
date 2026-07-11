"""检索结果融合算法。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence


@dataclass(frozen=True)
class RankedItem:
    """一个可参与融合的候选项。"""

    item_id: str
    score: float
    source: str
    payload: object


@dataclass
class FusedHit:
    """融合后的候选项。"""

    item_id: str
    score: float
    sources: List[str]
    payload: object


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RankedItem]],
    *,
    k: int = 60,
    top_k: int = 10,
) -> List[FusedHit]:
    """
    RRF 融合多路召回结果。

    同一个 item_id 在多路结果中出现时会累加 1 / (k + rank)。
    payload 保留第一次出现的对象。
    """
    fused_scores: dict[str, float] = {}
    payloads: dict[str, object] = {}
    sources: dict[str, list[str]] = {}

    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            fused_scores[item.item_id] = fused_scores.get(item.item_id, 0.0) + 1.0 / (k + rank)
            payloads.setdefault(item.item_id, item.payload)
            if item.source not in sources.setdefault(item.item_id, []):
                sources[item.item_id].append(item.source)

    hits = [
        FusedHit(
            item_id=item_id,
            score=score,
            sources=sources[item_id],
            payload=payloads[item_id],
        )
        for item_id, score in fused_scores.items()
    ]
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:top_k]


def normalize_ranked_items(items: Iterable[RankedItem]) -> List[RankedItem]:
    """返回 score 降序的 RankedItem 列表。"""
    return sorted(items, key=lambda item: item.score, reverse=True)
