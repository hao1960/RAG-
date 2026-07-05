"""
索引存储工具。

把 TextRetriever / ImageRetriever / BM25Retriever 三个索引一起保存和加载。

设计：
- 三个索引都存到同一个 index_dir 下
- 子目录：text/、image/、bm25/
- load 时一次性加载三个，组成 IndexBundle
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.ingest.chunker import Chunk
from src.ingest.figure_extractor import ExtractedFigure
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.image_retriever import ImageRetriever
from src.retrieval.text_retriever import TextRetriever


@dataclass
class IndexBundle:
    """一个完整的索引包。"""
    text: TextRetriever
    image: ImageRetriever
    bm25: BM25Retriever
    index_dir: Path

    def save(self) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.text.save(self.index_dir / "text")
        self.image.save(self.index_dir / "image")
        self.bm25.save(self.index_dir / "bm25")

    @classmethod
    def load(cls, index_dir: Path) -> "IndexBundle":
        text = TextRetriever()
        text.load(index_dir / "text")
        image = ImageRetriever()
        image.load(index_dir / "image")
        bm25 = BM25Retriever()
        bm25.load(index_dir / "bm25")
        return cls(text=text, image=image, bm25=bm25, index_dir=index_dir)
