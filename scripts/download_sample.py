"""
下载示例论文到 data/papers/sample.pdf。

为什么不用 arXiv 直链：很多 arXiv 论文的 PDF 链接会 302 重定向到外部 CDN，
WebFetch 工具处理重定向比较麻烦。改用 arxiv.org/abs 页面的 PDF 链接直接下载。

选择标准：
- 计算机相关（CV/NLP/Systems 任意方向）
- 篇幅适中（5-15 页最佳，太长 PDF 解析慢）
- 公开许可（arXiv 论文均符合）
- 经典或近期有影响力（避免选太偏的）
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

# 选 "Attention Is All You Need" (1706.03762) — Transformer 原始论文
# - 经典、有图有表、12 页、文本型 PDF
# - 我们的代码刚好可以拿它的 "Figure 1" 来测多模态生成
SAMPLE_ARXIV_ID = "1706.03762"
SAMPLE_PDF_URL = f"https://arxiv.org/pdf/{SAMPLE_ARXIV_ID}.pdf"


def download_sample(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        print(f"[sample] 跳过（已存在）: {target}")
        return target
    print(f"[sample] 下载 {SAMPLE_PDF_URL} → {target}")
    req = urllib.request.Request(
        SAMPLE_PDF_URL,
        headers={"User-Agent": "RAG-QA-System/0.1 (educational use)"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        target.write_bytes(resp.read())
    print(f"[sample] 完成，{target.stat().st_size / 1024:.1f} KB")
    return target


def main() -> int:
    target = Path("data/papers/sample.pdf").resolve()
    try:
        download_sample(target)
    except Exception as e:
        print(f"[sample] 失败: {e}", file=sys.stderr)
        print("[sample] 你可以手动下载 arXiv 论文放到该路径", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
