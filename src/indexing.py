"""端到端索引构建流程。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.ingest.chunker import ChunkConfig, chunk_blocks
from src.ingest.figure_extractor import extract_figures_from_pdf
from src.ingest.formula_recognizer import detect_formula_candidates, save_formula_candidates
from src.ingest.layout_analyzer import classify_blocks
from src.ingest.pdf_parser import parse_pdf
from src.ingest.table_detector import detect_table_candidates, save_table_candidates
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.image_retriever import ImageRetriever
from src.retrieval.index_store import IndexBundle
from src.retrieval.text_retriever import TextRetriever
from src.utils.file_utils import ensure_dir
from src.utils.models import load_sentence_transformer


@dataclass
class BuildIndexResult:
    """索引构建结果摘要。"""

    pdf_path: Path
    processed_dir: Path
    index_dir: Path
    page_count: int
    text_block_count: int
    figure_count: int
    table_count: int
    formula_count: int
    chunk_count: int


def build_index_for_pdf(
    pdf_path: Path,
    *,
    processed_root: Path = Path("data/processed"),
    index_root: Path = Path("data/index"),
    dpi: int = 200,
    include_images: bool = True,
) -> BuildIndexResult:
    """
    从 PDF 构建文本向量、图片向量和 BM25 三套索引。

    Args:
        pdf_path: 输入论文 PDF。
        processed_root: 中间产物输出根目录。
        index_root: 索引输出根目录。
        dpi: figure 裁剪渲染 DPI。
        include_images: 是否构建 CLIP 图片索引。

    Returns:
        构建结果摘要。
    """
    pdf_path = pdf_path.resolve()
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF 不存在: {pdf_path}")

    doc = parse_pdf(pdf_path, render_images=False)
    all_blocks = [tb for p in doc.pages for tb in p.text_blocks]
    classified = classify_blocks(all_blocks)

    processed_dir = ensure_dir(processed_root / pdf_path.stem)
    figures = extract_figures_from_pdf(pdf_path, processed_dir, classified, dpi=dpi)
    tables = detect_table_candidates(all_blocks)
    formulas = detect_formula_candidates(all_blocks)
    save_table_candidates(tables, processed_dir / "tables.json")
    save_formula_candidates(formulas, processed_dir / "formulas.json")

    model = load_sentence_transformer()
    chunks = chunk_blocks(
        classified,
        doc_id=pdf_path.stem,
        tokenizer=model.tokenizer,
        config=ChunkConfig(),
    )
    if not chunks:
        raise ValueError("PDF 未提取到足够文本，无法构建文本检索索引")

    text_retriever = TextRetriever()
    text_retriever.model = model
    text_retriever.add_chunks(chunks)

    image_retriever = ImageRetriever()
    if include_images:
        image_retriever.add_figures(figures)

    bm25_retriever = BM25Retriever()
    bm25_retriever.add_chunks(chunks)

    index_dir = ensure_dir(index_root / pdf_path.stem)
    bundle = IndexBundle(
        text=text_retriever,
        image=image_retriever,
        bm25=bm25_retriever,
        index_dir=index_dir,
    )
    bundle.save()

    return BuildIndexResult(
        pdf_path=pdf_path,
        processed_dir=processed_dir,
        index_dir=index_dir,
        page_count=doc.total_pages,
        text_block_count=len(all_blocks),
        figure_count=len(figures),
        table_count=len(tables),
        formula_count=len(formulas),
        chunk_count=len(chunks),
    )
