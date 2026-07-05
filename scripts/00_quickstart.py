"""
00_quickstart.py — 5 分钟跑通 PDF 解析。

直接执行：
    .venv/Scripts/python.exe scripts/00_quickstart.py

会做：
1. 检查 data/papers/sample.pdf 是否存在，不存在就下载
2. 跑 src.pipeline 的 ingest 子命令
3. 打印摘要：多少页、多少文本块、几个标题

Week 2 之后可以扩展：把解析结果直接喂给向量化模块。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from src.ingest.pdf_parser import parse_pdf
from src.ingest.layout_analyzer import classify_blocks, extract_titles
from src.utils.config import get_config


def main() -> int:
    print("=" * 60)
    print("Quickstart: 解析示例 PDF")
    print("=" * 60)

    # 触发 config 校验（确保 .env 至少存在）
    try:
        config = get_config()
        print(f"[ok] 配置加载成功 (DeepSeek model: {config.deepseek.model})")
    except ValueError as e:
        print(f"[warn] 配置未就绪: {e}")
        print("[warn] 继续 — 阶段 1 解析不需要 API Key")

    # 1. 检查/下载示例 PDF
    sample_pdf = Path("data/papers/sample.pdf").resolve()
    if not sample_pdf.exists():
        print(f"[step 1] 示例 PDF 不存在，下载中...")
        rc = subprocess.run([sys.executable, "scripts/download_sample.py"]).returncode
        if rc != 0:
            print("[fail] 下载失败，请检查网络或手动放置 PDF")
            return 1
    print(f"[step 1] 示例 PDF: {sample_pdf} ({sample_pdf.stat().st_size / 1024:.1f} KB)")

    # 2. 调用 pipeline ingest
    print("[step 2] 解析中...")
    out_dir = Path("data/processed")
    cmd = [sys.executable, "-m", "src.pipeline", "ingest", str(sample_pdf), "--out", str(out_dir)]
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        print(f"[fail] pipeline ingest 退出码 {rc}")
        return rc

    # 3. 打印摘要
    print("[step 3] 摘要")
    work_dir = out_dir / sample_pdf.stem
    pages_meta = json.loads((work_dir / "pages_meta.json").read_text(encoding="utf-8"))
    titles = json.loads((work_dir / "titles.json").read_text(encoding="utf-8"))

    print(f"  - 总页数: {len(pages_meta)}")
    print(f"  - 标题数: {len(titles)}")
    print(f"  - 前 5 个标题: {titles[:5]}")
    print(f"  - 第 1 页块数: {pages_meta[0]['text_block_count']}")
    print()
    print("=" * 60)
    print("完成。下一步：进入 Week 2（向量化与索引）")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
