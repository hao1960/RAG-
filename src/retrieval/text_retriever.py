"""
文本向量检索器。

基于 sentence-transformers + FAISS，实现"问题 → Top-K 文本块"。

设计：
- 文本块预先 embed 成单位向量，存到 FAISS 索引
- 用户提问时 embed → FAISS 内积搜索 → Top-K chunk id
- chunk id → 原始 chunk 的映射存在 JSON metadata 里

为什么用 IndexFlatIP：
- 4 周项目数据量 < 1000 chunk（1 篇论文解析出来也就几百 chunk）
- 暴力搜索够用，Recall@K = 100%（exact）
- 真要上百万 chunk 再换 IndexIVFFlat

依赖：
- sentence-transformers 加载 BGE 模型
- numpy
- faiss-cpu
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from src.ingest.chunker import Chunk
from src.utils.models import load_sentence_transformer
from src.utils.file_utils import ensure_dir, save_json, load_json


@dataclass
class TextHit:
    """一次文本检索命中的结果。"""
    chunk_id: str
    score: float  # 余弦相似度
    chunk: Optional[Chunk] = None  # 命中的 chunk 完整对象（可选填充）


class TextRetriever:
    """
    文本向量检索器。

    用法：
        retriever = TextRetriever()
        retriever.add_chunks(chunks)
        hits = retriever.search("Figure 3 是什么？", top_k=5)
    """

    MODEL_NAME = "BAAI/bge-small-zh-v1.5"

    def __init__(self) -> None:
        self.model = None  # 懒加载
        self.chunks: List[Chunk] = []
        self.chunk_id_to_idx: dict = {}
        self.embeddings: Optional[np.ndarray] = None
        self.index = None
        self.dim: Optional[int] = None

    def _ensure_model(self) -> None:
        if self.model is None:
            self.model = load_sentence_transformer(self.MODEL_NAME)

    def add_chunks(self, chunks: List[Chunk], *, batch_size: int = 32) -> None:
        """
        把 chunks 加进索引（首次添加时建索引，后续 add 需 rebuild）。

        Args:
            chunks: 来自 chunker.chunk_blocks 的结果。
            batch_size: 编码 batch 大小。
        """
        self._ensure_model()
        if not chunks:
            return
        # 如果已经有数据，rebuild（更简单；后续可优化为 add）
        if self.chunks:
            chunks = self.chunks + chunks

        texts = [c.text for c in chunks]
        print(f"[text_retriever] 编码 {len(texts)} 个 chunk（model={self.MODEL_NAME}）")
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,  # 归一化后内积 = 余弦相似度
            convert_to_numpy=True,
        )
        self.embeddings = embeddings.astype("float32")
        self.dim = embeddings.shape[1]
        self.chunks = chunks
        self.chunk_id_to_idx = {c.chunk_id: i for i, c in enumerate(chunks)}

        # 建 FAISS 索引
        import faiss
        self.index = faiss.IndexFlatIP(self.dim)  # 内积
        self.index.add(self.embeddings)
        print(f"[text_retriever] 索引就绪：dim={self.dim}，n={self.index.ntotal}")

    def search(self, query: str, top_k: int = 10) -> List[TextHit]:
        """
        检索 top_k 个最相关的 chunk。

        Args:
            query: 用户问题。
            top_k: 返回前 K 个结果。

        Returns:
            按相似度降序的 TextHit 列表。
        """
        if self.index is None or self.index.ntotal == 0:
            return []
        self._ensure_model()
        q_vec = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")
        scores, indices = self.index.search(q_vec, top_k)
        hits: List[TextHit] = []
        for score, idx in zip(scores[0].tolist(), indices[0].tolist()):
            if idx < 0:  # FAISS 在不够 K 个时会返回 -1
                continue
            chunk = self.chunks[idx]
            hits.append(TextHit(chunk_id=chunk.chunk_id, score=float(score), chunk=chunk))
        return hits

    def save(self, index_dir: Path) -> None:
        """把索引和元数据保存到 index_dir。"""
        import faiss
        ensure_dir(index_dir)
        # FAISS 索引
        if self.index is not None:
            serialized = faiss.serialize_index(self.index)
            (index_dir / "text.index").write_bytes(serialized.tobytes())
        # metadata: chunks + 配置
        meta = {
            "model_name": self.MODEL_NAME,
            "dim": self.dim,
            "chunks": [c.to_dict() for c in self.chunks],
        }
        save_json(meta, index_dir / "text_meta.json")
        print(f"[text_retriever] 已保存到 {index_dir}")

    def load(self, index_dir: Path) -> None:
        """从 index_dir 加载索引和元数据。"""
        import faiss
        meta = load_json(index_dir / "text_meta.json")
        self.MODEL_NAME = meta["model_name"]
        self.dim = meta["dim"]
        self.chunks = [Chunk(**c) for c in meta["chunks"]]
        self.chunk_id_to_idx = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        index_path = index_dir / "text.index"
        serialized = np.frombuffer(index_path.read_bytes(), dtype="uint8")
        self.index = faiss.deserialize_index(serialized)
        if self.index.ntotal != len(self.chunks):
            raise ValueError(
                f"文本索引与元数据数量不一致: vectors={self.index.ntotal}, chunks={len(self.chunks)}"
            )
        print(f"[text_retriever] 已加载 {self.index.ntotal} 个向量")
