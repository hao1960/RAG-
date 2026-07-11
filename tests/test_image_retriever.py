"""图片索引可选分支的回归测试。"""
from __future__ import annotations

import shutil

import numpy as np

from src.ingest.figure_extractor import ExtractedFigure
from src.retrieval.image_retriever import ImageRetriever


def test_empty_image_index_can_round_trip(tmp_path):
    index_dir = tmp_path / "image"
    ImageRetriever().save(index_dir)

    loaded = ImageRetriever()
    loaded.load(index_dir)

    assert loaded.index is None
    assert loaded.figures == []
    assert loaded.search_by_text("anything") == []


def test_image_paths_remain_valid_after_project_is_moved(tmp_path):
    import faiss

    original = tmp_path / "original"
    image_path = original / "data" / "processed" / "paper" / "figures" / "fig.png"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"image")
    index_dir = original / "data" / "index" / "paper" / "image"

    retriever = ImageRetriever()
    retriever.figures = [
        ExtractedFigure("fig_001", 1, (0, 0, 10, 10), image_path, "caption", 0)
    ]
    retriever.dim = 2
    retriever.index = faiss.IndexFlatIP(2)
    retriever.index.add(np.array([[1.0, 0.0]], dtype="float32"))
    retriever.save(index_dir)

    moved = tmp_path / "moved"
    shutil.copytree(original, moved)
    loaded = ImageRetriever()
    loaded.load(moved / "data" / "index" / "paper" / "image")

    assert loaded.figures[0].image_path == (
        moved / "data" / "processed" / "paper" / "figures" / "fig.png"
    ).resolve()
