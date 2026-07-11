"""
文本分块模块。

把 layout_analyzer 输出的 ClassifiedBlock 列表切成适合 embedding 的 chunk。

设计原则：
- 固定 token 长度（512）+ 重叠（128），与 BGE max_seq_length 对齐
- 用 HuggingFace tokenizer 准确算 token 数（不靠字符数估算）
- 每个 chunk 必带元数据：doc_id, page, block_no, block_type
- 段落级合并：尽量不切断一个 block

为什么用 token 而不是字符：
- BGE 是基于 BERT 的模型，输入是 token 序列
- 字符数与 token 数对中文偏差大（一个汉字 = 1-3 tokens）
- 用 tokenizer 算才能保证不超 512
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Sequence

from src.ingest.layout_analyzer import ClassifiedBlock
from src.ingest.pdf_parser import TextBlock


@dataclass
class Chunk:
    """一个可被 embedding/检索的最小文本单元。"""
    chunk_id: str  # 唯一标识，如 "doc1_p3_b12_5"
    doc_id: str   # PDF 文件名（不含扩展名）
    text: str     # 实际可被 embedding 的文本
    page: int
    pages: List[int] = field(default_factory=list)  # chunk 跨页时保留全部来源页
    block_no_range: tuple = field(default_factory=tuple)  # 包含的 block 编号范围
    block_types: List[str] = field(default_factory=list)  # 包含的 block 类型列表
    token_count: int = 0
    # 后续可扩展：embedding, image_refs 等

    def to_dict(self) -> dict:
        d = asdict(self)
        d["block_no_range"] = list(self.block_no_range)
        return d


@dataclass
class ChunkConfig:
    """分块配置。"""
    chunk_size: int = 512  # tokens
    chunk_overlap: int = 128  # tokens
    min_chunk_size: int = 50  # tokens（小于此的块直接丢弃，避免 embedding 浪费）

    def __post_init__(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap 必须小于 chunk_size")


def _count_tokens(tokenizer, text: str) -> int:
    """用预加载的 tokenizer 算 token 数（不添加特殊符号，估算更准）。"""
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


def chunk_blocks(
    classified_blocks: Sequence[ClassifiedBlock],
    doc_id: str,
    tokenizer,
    config: Optional[ChunkConfig] = None,
) -> List[Chunk]:
    """
    把 ClassifiedBlock 列表切成 Chunk。

    算法：
    1. 维护一个"当前 chunk 候选" buffer
    2. 逐个 block 加入 buffer
    3. 当累计 token 数超过 chunk_size 时：
       - 把 buffer 内容固化为一个 Chunk
       - 保留尾部 token 数 ≈ chunk_overlap 的 blocks 到下一个 chunk
    4. 短 chunk（token < min_chunk_size）直接丢弃或并入前一个

    Args:
        classified_blocks: 来自 layout_analyzer.classify_blocks 的结果。
        doc_id: 文档标识（通常用 PDF stem）。
        tokenizer: HuggingFace tokenizer 实例。
        config: 分块配置。None 时用默认 512/128。

    Returns:
        Chunk 列表，按出现顺序。
    """
    if config is None:
        config = ChunkConfig()
    chunks: List[Chunk] = []
    buffer: List[ClassifiedBlock] = []
    buffer_tokens: int = 0
    chunk_index: int = 0

    def _emit(blocks: List[ClassifiedBlock]) -> None:
        """把 buffer 固化为一个 Chunk。"""
        nonlocal chunk_index
        if not blocks:
            return
        text = "\n".join(cb.block.text for cb in blocks).strip()
        if not text:
            return
        tok_count = _count_tokens(tokenizer, text)
        if tok_count < config.min_chunk_size:
            return
        chunk_index += 1
        chunk = Chunk(
            chunk_id=f"{doc_id}_p{blocks[0].block.page}_c{chunk_index:04d}",
            doc_id=doc_id,
            text=text,
            page=blocks[0].block.page,
            pages=sorted({cb.block.page for cb in blocks}),
            block_no_range=(blocks[0].block.block_no, blocks[-1].block.block_no),
            block_types=list({cb.block_type.value for cb in blocks}),
            token_count=tok_count,
        )
        chunks.append(chunk)

    def _emit_with_overlap(blocks: List[ClassifiedBlock]) -> List[ClassifiedBlock]:
        """
        固化 buffer 并返回应该保留到下一个 chunk 的尾部 blocks。
        """
        _emit(blocks)
        # 倒着累加 token，直到达到 overlap
        keep: List[ClassifiedBlock] = []
        running = 0
        for cb in reversed(blocks):
            t = _count_tokens(tokenizer, cb.block.text)
            if running + t > config.chunk_overlap:
                break
            keep.insert(0, cb)
            running += t
        return keep

    for cb in classified_blocks:
        block_text = cb.block.text.strip()
        if not block_text:
            continue
        t = _count_tokens(tokenizer, block_text)

        # 如果单 block 就超长 chunk_size，单独成 chunk（不切断）
        if t >= config.chunk_size:
            # 先把当前 buffer 固化
            if buffer:
                buffer = _emit_with_overlap(buffer)
                buffer_tokens = sum(_count_tokens(tokenizer, b.block.text) for b in buffer)
            # 这个超长 block 自己一个 chunk
            _emit([cb])
            continue

        # 加进 buffer 看看会不会超
        if buffer_tokens + t > config.chunk_size:
            buffer = _emit_with_overlap(buffer)
            buffer_tokens = sum(_count_tokens(tokenizer, b.block.text) for b in buffer)

        buffer.append(cb)
        buffer_tokens += t

    # 收尾
    if buffer:
        _emit(buffer)

    return chunks
