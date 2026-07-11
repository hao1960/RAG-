"""BGE Reranker 包装。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import torch

from src.ingest.chunker import Chunk
from src.utils.models import CACHE_DIR, get_device, resolve_model_path


@dataclass
class RerankResult:
    """重排序结果。"""

    chunk: Chunk
    score: float


class BGEReranker:
    """基于 BAAI/bge-reranker-v2-m3 的交叉编码器重排序器。"""

    MODEL_NAME = "BAAI/bge-reranker-v2-m3"

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or self.MODEL_NAME
        self.tokenizer = None
        self.model = None
        self.device = get_device()

    def _ensure_model(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        local_path = resolve_model_path(self.model_name)
        source = str(local_path) if local_path is not None else self.model_name
        if local_path is None:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    source,
                    cache_dir=str(CACHE_DIR),
                    local_files_only=True,
                )
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    source,
                    cache_dir=str(CACHE_DIR),
                    local_files_only=True,
                )
            except Exception:
                self.tokenizer = AutoTokenizer.from_pretrained(source, cache_dir=str(CACHE_DIR))
                self.model = AutoModelForSequenceClassification.from_pretrained(source, cache_dir=str(CACHE_DIR))
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(source)
            self.model = AutoModelForSequenceClassification.from_pretrained(source)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def rerank(self, query: str, chunks: Sequence[Chunk], *, top_k: int = 5) -> List[RerankResult]:
        """对文本 chunk 做相关性重排序。"""
        if not chunks:
            return []
        self._ensure_model()
        pairs = [[query, chunk.text] for chunk in chunks]
        inputs = self.tokenizer(
            pairs,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=512,
        ).to(self.device)
        logits = self.model(**inputs).logits.squeeze(-1)
        scores = logits.detach().cpu().tolist()
        if isinstance(scores, float):
            scores = [scores]
        results = [RerankResult(chunk=chunk, score=float(score)) for chunk, score in zip(chunks, scores)]
        results.sort(key=lambda item: item.score, reverse=True)
        return results[:top_k]
