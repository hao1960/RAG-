"""
图片向量检索器。

基于 CLIP + FAISS，实现"问题 → Top-K 图片"。

依赖：
- transformers 加载 CLIP
- PIL.Image 读 PNG
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from PIL import Image

from src.ingest.figure_extractor import ExtractedFigure
from src.utils.models import load_clip, get_device
from src.utils.file_utils import ensure_dir, save_json, load_json


@dataclass
class ImageHit:
    """图片检索命中结果。"""
    figure_id: str
    score: float
    figure: Optional[ExtractedFigure] = None


class ImageRetriever:
    """
    图片向量检索器（CLIP）。

    用法：
        retriever = ImageRetriever()
        retriever.add_figures(figures, figures_dir)
        hits = retriever.search_by_text("model architecture diagram", top_k=5)
    """

    MODEL_NAME = "openai/clip-vit-base-patch32"

    def __init__(self) -> None:
        self.processor = None
        self.model = None
        self.device = None
        self.figures: List[ExtractedFigure] = []
        self.embeddings: Optional[np.ndarray] = None
        self.index = None
        self.dim: Optional[int] = None

    def _ensure_model(self) -> None:
        if self.model is None:
            self.device = get_device()
            self.processor, self.model = load_clip(self.MODEL_NAME, device=self.device)

    @torch.no_grad()
    def _encode_images(self, image_paths: List[Path], *, batch_size: int = 8) -> np.ndarray:
        self._ensure_model()
        all_vecs: List[np.ndarray] = []
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            images = []
            for path in batch_paths:
                with Image.open(path) as source:
                    images.append(source.convert("RGB"))
            inputs = self.processor(images=images, return_tensors="pt").to(self.device)
            feats = self.model.get_image_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)  # 归一化
            all_vecs.append(feats.cpu().numpy().astype("float32"))
        return np.concatenate(all_vecs, axis=0)

    @torch.no_grad()
    def _encode_text(self, texts: List[str]) -> np.ndarray:
        self._ensure_model()
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        feats = self.model.get_text_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype("float32")

    def add_figures(self, figures: List[ExtractedFigure]) -> None:
        """
        把 figures 加进索引。

        Args:
            figures: 来自 figure_extractor.extract_figures_from_pdf 的结果。
        """
        self._ensure_model()
        if not figures:
            return
        if self.figures:
            figures = self.figures + figures

        valid_figures = [f for f in figures if f.image_path is not None]
        image_paths = [f.image_path for f in valid_figures]
        if not image_paths:
            print("[image_retriever] 没有可用的图片路径")
            return

        print(f"[image_retriever] 编码 {len(image_paths)} 张图")
        self.embeddings = self._encode_images(image_paths)
        self.dim = self.embeddings.shape[1]
        self.figures = valid_figures

        import faiss
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(self.embeddings)
        print(f"[image_retriever] 索引就绪：dim={self.dim}，n={self.index.ntotal}")

    def search_by_text(self, query: str, top_k: int = 5) -> List[ImageHit]:
        """用文本查最相似的图片。"""
        if self.index is None or self.index.ntotal == 0:
            return []
        q_vec = self._encode_text([query])
        scores, indices = self.index.search(q_vec, top_k)
        hits: List[ImageHit] = []
        for score, idx in zip(scores[0].tolist(), indices[0].tolist()):
            if idx < 0:
                continue
            fig = self.figures[idx]
            hits.append(ImageHit(figure_id=fig.figure_id, score=float(score), figure=fig))
        return hits

    def save(self, index_dir: Path) -> None:
        import faiss
        ensure_dir(index_dir)
        if self.index is not None:
            serialized = faiss.serialize_index(self.index)
            (index_dir / "image.index").write_bytes(serialized.tobytes())
        meta = {
            "model_name": self.MODEL_NAME,
            "dim": self.dim,
            "figures": [
                {
                    "figure_id": f.figure_id,
                    "page": f.page,
                    "bbox": list(f.bbox),
                    "image_path_relative_to_index": (
                        os.path.relpath(Path(f.image_path).resolve(), start=index_dir.resolve())
                        if f.image_path
                        else None
                    ),
                    "caption": f.caption,
                    "source_image_index": f.source_image_index,
                }
                for f in self.figures
            ],
        }
        save_json(meta, index_dir / "image_meta.json")
        print(f"[image_retriever] 已保存到 {index_dir}")

    def load(self, index_dir: Path) -> None:
        import faiss
        meta = load_json(index_dir / "image_meta.json")
        self.MODEL_NAME = meta["model_name"]
        self.dim = meta["dim"]
        self.figures = [
            ExtractedFigure(
                figure_id=fd["figure_id"],
                page=fd["page"],
                bbox=tuple(fd["bbox"]),
                image_path=(
                    (index_dir / fd["image_path_relative_to_index"]).resolve()
                    if fd.get("image_path_relative_to_index")
                    else Path(fd["image_path"])
                    if fd.get("image_path")
                    else None
                ),
                caption=fd["caption"],
                source_image_index=fd["source_image_index"],
            )
            for fd in meta["figures"]
        ]
        index_path = index_dir / "image.index"
        if not self.figures:
            self.index = None
            print("[image_retriever] 图片索引为空，跳过加载")
            return
        if not index_path.exists():
            raise FileNotFoundError(f"图片索引元数据非空，但索引文件不存在: {index_path}")
        serialized = np.frombuffer(index_path.read_bytes(), dtype="uint8")
        self.index = faiss.deserialize_index(serialized)
        if self.index.ntotal != len(self.figures):
            raise ValueError(
                f"图片索引与元数据数量不一致: vectors={self.index.ntotal}, figures={len(self.figures)}"
            )
        print(f"[image_retriever] 已加载 {self.index.ntotal} 个图片向量")
