"""
BM25 关键词检索器。

用 rank-bm25 实现，作为向量检索的补充（关键词精确匹配场景）。

注意：
- 同一个 chunk 文本如果多个检索器都用，要去重（在融合阶段处理）
- 中英文混合分词简单按空格 + 标点切，中文按字符切
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from rank_bm25 import BM25Okapi

from src.ingest.chunker import Chunk
from src.utils.file_utils import ensure_dir, save_json, load_json


@dataclass
class BM25Hit:
    """BM25 检索命中结果。"""
    chunk_id: str
    score: float
    chunk: Optional[Chunk] = None


# 极简中英文分词：英文/数字按单词、中文按单字
# 用 re.UNICODE 让 \w 也能匹配中文（实际上不行），更稳的做法是显式分两类
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> List[str]:
    """
    简单分词：英文/数字按单词、中文按单字。

    Args:
        text: 原始文本。

    Returns:
        token 列表。
    """
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """
    BM25 关键词检索器。

    用法：
        retriever = BM25Retriever()
        retriever.add_chunks(chunks)
        hits = retriever.search("Transformer attention", top_k=10)
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        # BM25Okapi 默认参数 k1=1.5, b=0.75
        self.k1 = k1
        self.b = b
        self.chunks: List[Chunk] = []
        self.bm25: Optional[BM25Okapi] = None
        self.tokenized_corpus: List[List[str]] = []

    def add_chunks(self, chunks: List[Chunk]) -> None:
        """把 chunks 加入 BM25 索引。"""
        if not chunks:
            return
        if self.chunks:
            chunks = self.chunks + chunks
        self.chunks = chunks
        self.tokenized_corpus = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)
        print(f"[bm25] 索引就绪：n={len(chunks)}")

    def search(self, query: str, top_k: int = 10) -> List[BM25Hit]:
        """检索 top_k 个最相关的 chunk（按 BM25 分数降序）。"""
        if self.bm25 is None or not self.chunks:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = self.bm25.get_scores(query_tokens)
        # 取 top_k（按分数降序），过滤掉 0 分（无意义命中）
        # rank-bm25 在小 corpus 下可能算出负分（库自身的平滑策略），
        # 所以这里按 score 降序排，过滤严格 == 0
        top_indices = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
        hits: List[BM25Hit] = []
        for idx in top_indices:
            if scores[idx] == 0:
                continue
            chunk = self.chunks[idx]
            hits.append(BM25Hit(chunk_id=chunk.chunk_id, score=float(scores[idx]), chunk=chunk))
        return hits

    def save(self, index_dir: Path) -> None:
        """保存 chunks + 配置到 JSON。BM25 模型无需单独序列化。"""
        ensure_dir(index_dir)
        meta = {
            "k1": self.k1,
            "b": self.b,
            "chunks": [c.to_dict() for c in self.chunks],
        }
        save_json(meta, index_dir / "bm25_meta.json")
        print(f"[bm25] 已保存到 {index_dir}")

    def load(self, index_dir: Path) -> None:
        """从 JSON 恢复 chunks 并重建 BM25 索引。"""
        meta = load_json(index_dir / "bm25_meta.json")
        self.k1 = meta["k1"]
        self.b = meta["b"]
        self.chunks = [Chunk(**c) for c in meta["chunks"]]
        self.tokenized_corpus = [tokenize(c.text) for c in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)
        print(f"[bm25] 已加载 {len(self.chunks)} 个 chunk")
