"""
01_build_index.py — 端到端"解析 PDF → 构建三套索引"。

用法：
    python scripts/01_build_index.py [pdf_path]

默认读 data/papers/sample.pdf，输出到 data/index/sample/。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from src.ingest.chunker import chunk_blocks, ChunkConfig
from src.ingest.figure_extractor import extract_figures_from_pdf
from src.ingest.layout_analyzer import classify_blocks
from src.ingest.pdf_parser import parse_pdf
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.image_retriever import ImageRetriever
from src.retrieval.index_store import IndexBundle
from src.retrieval.text_retriever import TextRetriever
from src.utils.config import get_config
from src.utils.file_utils import ensure_dir


def main() -> int:
    pdf_path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/papers/sample.pdf").resolve()
    if not pdf_path.exists():
        print(f"[fail] PDF 不存在: {pdf_path}")
        return 1

    # 检查 DeepSeek API key（虽然不直接用，但有就更好）
    try:
        config = get_config()
        print(f"[ok] 配置加载成功 (DeepSeek model: {config.deepseek.model})")
    except ValueError:
        print("[warn] 跳过配置检查（Week 2 不用 LLM）")

    # 1. 解析
    print(f"[step 1] 解析 PDF: {pdf_path.name}")
    doc = parse_pdf(pdf_path, render_images=False)
    all_blocks = [tb for p in doc.pages for tb in p.text_blocks]
    classified = classify_blocks(all_blocks)
    print(f"  - 文本块: {len(all_blocks)}")
    print(f"  - 标题数: {len({c for c in classified if c.block_type.value in ('title', 'section_heading')})}")

    # 2. 提取 figures
    print("[step 2] 提取 figures")
    work_dir = ensure_dir(Path("data/processed") / pdf_path.stem)
    figures = extract_figures_from_pdf(pdf_path, work_dir, classified)
    print(f"  - figures: {len(figures)}")

    # 3. 分块
    print("[step 3] 分块（512 token + 128 overlap）")
    # 用 BGE 的 tokenizer；这里 lazy 加载
    from src.utils.models import load_sentence_transformer

    model = load_sentence_transformer()
    tokenizer = model.tokenizer
    chunks = chunk_blocks(classified, doc_id=pdf_path.stem, tokenizer=tokenizer, config=ChunkConfig())
    print(f"  - chunks: {len(chunks)}")
    if chunks:
        print(f"  - 前 3 个 chunk token 数: {[c.token_count for c in chunks[:3]]}")

    # 4. 建三套索引
    print("[step 4] 构建三套索引")

    print("  [4a] TextRetriever (BGE + FAISS)...")
    text_retr = TextRetriever()
    text_retr.add_chunks(chunks)

    print("  [4b] ImageRetriever (CLIP + FAISS)...")
    img_retr = ImageRetriever()
    img_retr.add_figures(figures)

    print("  [4c] BM25Retriever (rank-bm25)...")
    bm25_retr = BM25Retriever()
    bm25_retr.add_chunks(chunks)

    # 5. 保存
    print("[step 5] 保存索引")
    index_dir = ensure_dir(Path("data/index") / pdf_path.stem)
    bundle = IndexBundle(text=text_retr, image=img_retr, bm25=bm25_retr, index_dir=index_dir)
    bundle.save()
    print(f"  - 索引目录: {index_dir}")

    # 6. Smoke test
    print("[step 6] smoke test 检索")
    q = "Transformer 模型架构"
    print(f"  query: {q!r}")
    text_hits = text_retr.search(q, top_k=3)
    bm25_hits = bm25_retr.search(q, top_k=3)
    img_hits = img_retr.search_by_text("model architecture diagram", top_k=2)
    print(f"  text hits: {len(text_hits)}（top score: {text_hits[0].score:.3f}）" if text_hits else "  text hits: 0")
    print(f"  bm25 hits: {len(bm25_hits)}（top score: {bm25_hits[0].score:.3f}）" if bm25_hits else "  bm25 hits: 0")
    print(f"  image hits: {len(img_hits)}（top score: {img_hits[0].score:.3f}）" if img_hits else "  image hits: 0")
    for h in text_hits[:2]:
        snippet = h.chunk.text[:80].replace("\n", " ")
        print(f"    [{h.score:.3f}] page {h.chunk.page}: {snippet}...")

    print()
    print("=" * 60)
    print("Week 2 索引构建完成！下一步：Week 3 融合 + 重排")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
