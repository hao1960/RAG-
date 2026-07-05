"""
项目端到端 CLI 入口。

子命令（Week 1 阶段 1 范围）：
  ingest   解析 PDF，渲染图片，提取文本块
  index    构建向量索引（Week 2）
  ask      提问 + 生成答案（Week 4）

Week 1 只实现 ingest。其他子命令的占位会随着阶段推进替换。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.ingest.figure_extractor import extract_figures_from_pdf
from src.ingest.layout_analyzer import classify_blocks, extract_titles
from src.ingest.pdf_parser import parse_pdf
from src.utils.file_utils import ensure_dir, save_json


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

    # 5. 控制台摘要
    print(f"[ingest] 完成 {len(doc.pages)} 页")
    print(f"[ingest] 文本块总数: {len(all_blocks)}")
    print(f"[ingest] 标题数: {len(titles)}")
    print(f"[ingest] 输出目录: {work_dir}")
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    """Week 2 实现。"""
    print("[index] 暂未实现 — Week 2 阶段上线")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    """Week 4 实现。"""
    print("[ask] 暂未实现 — Week 4 阶段上线")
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
    p_index.set_defaults(func=cmd_index)

    # ask
    p_ask = sub.add_parser("ask", help="向论文提问（Week 4）")
    p_ask.add_argument("question", help="用户问题")
    p_ask.set_defaults(func=cmd_ask)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
