"""
项目端到端 CLI 入口。

子命令：
  ingest   解析 PDF，渲染图片，提取文本块
  index    构建向量索引（Week 2）
  ask      混合检索 + 生成答案（Week 3/4）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

from src.generation.confidence import assess_answer, enforce_rejection
from src.generation.llm_interface import DeepSeekLLM
from src.generation.local_answer import format_local_answer, generate_local_answer
from src.generation.prompt_builder import build_context, build_user_prompt
from src.ingest.figure_extractor import extract_figures_from_pdf
from src.ingest.formula_recognizer import detect_formula_candidates, save_formula_candidates
from src.ingest.layout_analyzer import classify_blocks, extract_titles
from src.ingest.pdf_parser import parse_pdf
from src.ingest.table_detector import detect_table_candidates, save_table_candidates
from src.indexing import build_index_for_pdf
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.index_store import IndexBundle
from src.retrieval.reranker import BGEReranker
from src.utils.file_utils import ensure_dir, save_json


def _write_output_if_requested(text: str, output_path: str | None) -> None:
    """按需把 CLI 输出保存到文件。"""
    if not output_path:
        return
    path = Path(output_path)
    ensure_dir(path.parent if path.parent != Path("") else Path("."))
    path.write_text(text, encoding="utf-8")
    print(f"[output] 已保存到 {path}")


def cmd_ingest(args: argparse.Namespace) -> int:
    """
    处理 'ingest' 子命令：解析 PDF，保存中间产物。

    输出：
      data/processed/<stem>/pages_meta.json — 每页的元信息
      data/processed/<stem>/text_blocks.json — 所有 TextBlock（含版面分类）
      data/processed/<stem>/titles.json — 提取出的标题列表
      data/processed/<stem>/figures/ — 每页 figure 裁剪 PNG（如果 PDF 包含图）
      data/processed/<stem>/figures.json — figure 元信息（caption, page, bbox）
      data/processed/<stem>/images/ — 每页渲染 PNG（如果 --render-images）
    """
    pdf_path = Path(args.pdf).resolve()
    out_root = ensure_dir(Path(args.out).resolve())
    stem = pdf_path.stem
    work_dir = ensure_dir(out_root / stem)
    image_dir = ensure_dir(work_dir / "images") if args.render_images else None

    print(f"[ingest] 解析 {pdf_path}")
    doc = parse_pdf(
        pdf_path,
        output_image_dir=image_dir,
        render_images=args.render_images,
        dpi=args.dpi,
    )

    # 1. 每页元信息
    pages_meta = [
        {
            "page_number": p.page_number,
            "image_path": str(p.image_path.relative_to(out_root)) if p.image_path else None,
            "text_block_count": len(p.text_blocks),
            "raw_text_length": len(p.raw_text),
        }
        for p in doc.pages
    ]
    save_json(pages_meta, work_dir / "pages_meta.json")

    # 2. 所有文本块（含版面分类）
    all_blocks = [tb for p in doc.pages for tb in p.text_blocks]
    classified = classify_blocks(all_blocks)
    blocks_payload = [
        {
            "page": cb.block.page,
            "block_no": cb.block.block_no,
            "bbox": list(cb.block.bbox),
            "font_size": cb.block.font_size,
            "font_name": cb.block.font_name,
            "block_type": cb.block_type.value,
            "text": cb.block.text,
        }
        for cb in classified
    ]
    save_json(blocks_payload, work_dir / "text_blocks.json")

    # 3. 标题列表
    titles = extract_titles(classified)
    save_json(titles, work_dir / "titles.json")

    # 4. Figure 提取（Week 2 新增）
    figures = extract_figures_from_pdf(pdf_path, work_dir, classified, dpi=args.dpi)
    print(f"[ingest] 提取 figure: {len(figures)} 张")

    # 5. 表格 / 公式候选检测（轻量规则版）
    tables = detect_table_candidates(all_blocks)
    formulas = detect_formula_candidates(all_blocks)
    save_table_candidates(tables, work_dir / "tables.json")
    save_formula_candidates(formulas, work_dir / "formulas.json")
    print(f"[ingest] 表格候选: {len(tables)} 个")
    print(f"[ingest] 公式候选: {len(formulas)} 个")

    # 6. 控制台摘要
    print(f"[ingest] 完成 {len(doc.pages)} 页")
    print(f"[ingest] 文本块总数: {len(all_blocks)}")
    print(f"[ingest] 标题数: {len(titles)}")
    print(f"[ingest] 输出目录: {work_dir}")
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    """构建文本向量、图片向量和 BM25 索引。"""
    try:
        result = build_index_for_pdf(
            Path(args.pdf),
            processed_root=Path(args.processed_out),
            index_root=Path(args.index_out),
            dpi=args.dpi,
            include_images=not args.no_images,
        )
    except Exception as exc:
        print(f"[index] 失败: {exc}")
        return 1

    print("[index] 完成")
    print(f"[index] PDF: {result.pdf_path}")
    print(f"[index] 页数: {result.page_count}")
    print(f"[index] 文本块: {result.text_block_count}")
    print(f"[index] figures: {result.figure_count}")
    print(f"[index] tables: {result.table_count}")
    print(f"[index] formulas: {result.formula_count}")
    print(f"[index] chunks: {result.chunk_count}")
    print(f"[index] processed: {result.processed_dir}")
    print(f"[index] index: {result.index_dir}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    """加载索引，执行混合检索并生成答案。"""
    index_dir = Path(args.index).resolve()
    if not index_dir.exists():
        print(f"[ask] 索引目录不存在: {index_dir}")
        return 1

    try:
        bundle = IndexBundle.load(index_dir)
    except Exception as exc:
        print(f"[ask] 加载索引失败: {exc}")
        return 1

    use_reranker = args.reranker and not args.no_reranker
    reranker = BGEReranker() if use_reranker else None
    retriever = HybridRetriever(bundle, reranker=reranker)
    result = retriever.search(
        args.question,
        recall_k=args.recall_k,
        final_k=args.top_k,
        image_k=args.image_k,
        use_reranker=use_reranker,
    )

    figures = [hit.payload for hit in result.image_hits if hit.payload is not None]
    if args.dry_run:
        print("[ask] dry-run：仅展示检索上下文，不调用 LLM")
        context = build_context(result.reranked_chunks, figures)
        print(context)
        _write_output_if_requested(context, args.output)
        return 0

    if args.local:
        local_answer = generate_local_answer(args.question, result.reranked_chunks, figures)
        output = format_local_answer(local_answer)
        print(output)
        _write_output_if_requested(output, args.output)
        return 0

    prompt = build_user_prompt(args.question, result.reranked_chunks, figures)
    try:
        answer = DeepSeekLLM().generate(prompt)
    except Exception as exc:
        print(f"[ask] LLM 调用失败: {exc}")
        print("[ask] 已完成检索，可用 --dry-run 查看上下文")
        return 1

    decision = assess_answer(answer)
    final_answer = enforce_rejection(answer, decision)
    print(final_answer)
    print()
    confidence_line = f"[confidence] {decision.label} | reject={decision.should_reject} | {decision.reason}"
    print(confidence_line)
    _write_output_if_requested(f"{final_answer}\n\n{confidence_line}\n", args.output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="学术论文多模态 RAG 问答系统")
    sub = parser.add_subparsers(dest="command", required=True)

    # ingest
    p_ingest = sub.add_parser("ingest", help="解析 PDF 论文")
    p_ingest.add_argument("pdf", help="输入 PDF 文件路径")
    p_ingest.add_argument("--out", default="data/processed", help="输出根目录")
    p_ingest.add_argument("--dpi", type=int, default=200, help="渲染 DPI")
    p_ingest.add_argument("--no-images", dest="render_images", action="store_false", help="不渲染图片（加速）")
    p_ingest.set_defaults(render_images=True, func=cmd_ingest)

    # index
    p_index = sub.add_parser("index", help="构建向量索引（Week 2）")
    p_index.add_argument("pdf", help="输入 PDF 文件路径")
    p_index.add_argument("--processed-out", default="data/processed", help="中间产物输出根目录")
    p_index.add_argument("--index-out", default="data/index", help="索引输出根目录")
    p_index.add_argument("--dpi", type=int, default=200, help="figure 裁剪 DPI")
    p_index.add_argument("--no-images", action="store_true", help="跳过 CLIP 图片索引")
    p_index.set_defaults(func=cmd_index)

    # ask
    p_ask = sub.add_parser("ask", help="向论文提问（Week 4）")
    p_ask.add_argument("question", help="用户问题")
    p_ask.add_argument("--index", required=True, help="索引目录，如 data/index/sample")
    p_ask.add_argument("--top-k", type=int, default=5, help="最终文本上下文数量")
    p_ask.add_argument("--recall-k", type=int, default=10, help="每路文本召回数量")
    p_ask.add_argument("--image-k", type=int, default=3, help="图片召回数量")
    p_ask.add_argument("--reranker", action="store_true", help="启用 BGE reranker（首次需下载较大模型）")
    p_ask.add_argument("--no-reranker", action="store_true", help=argparse.SUPPRESS)
    p_ask.add_argument("--dry-run", action="store_true", help="只展示检索上下文，不调用 LLM")
    p_ask.add_argument("--local", action="store_true", help="使用本地抽取式回答，不调用 DeepSeek")
    p_ask.add_argument("--output", help="把回答或 dry-run 上下文保存到指定 UTF-8 文件")
    p_ask.set_defaults(func=cmd_ask)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
