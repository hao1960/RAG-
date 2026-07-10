"""端到端构建索引脚本。

用法：
    python scripts/01_build_index.py [pdf_path]
"""
from __future__ import annotations

import sys
from pathlib import Path

from src.indexing import build_index_for_pdf


def main() -> int:
    pdf_path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/papers/sample.pdf")
    try:
        result = build_index_for_pdf(pdf_path)
    except Exception as exc:
        print(f"[fail] {exc}")
        return 1

    print("[ok] Week 2 索引构建完成")
    print(f"  PDF: {result.pdf_path}")
    print(f"  pages: {result.page_count}")
    print(f"  text blocks: {result.text_block_count}")
    print(f"  figures: {result.figure_count}")
    print(f"  tables: {result.table_count}")
    print(f"  formulas: {result.formula_count}")
    print(f"  chunks: {result.chunk_count}")
    print(f"  processed: {result.processed_dir}")
    print(f"  index: {result.index_dir}")
    print("下一步：python -m src.pipeline ask \"你的问题\" --index <index_dir>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
