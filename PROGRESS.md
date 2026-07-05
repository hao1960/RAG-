# RAG 问答系统 — 项目进度

> 本文件按时间倒序记录项目进展。每个 commit 关联到本文件相应章节。
> 详细设计见 `design.md`，学习路线见 `learning.md`。

---

## Week 1 — 环境搭建 + 文档预处理（阶段 0+1）

**目标**：跑通 PDF 按页提取 + 基础文本/版面切分

**计划交付**：
- [x] 项目初始化（git init, .gitignore, README）
- [x] 对齐完成的工作流（见 `plan.md`）
- [x] Python 3.12 venv + 核心依赖
- [x] `src/utils/config.py` 配置加载
- [x] `src/ingest/pdf_parser.py` PDF 按页提取
- [x] `src/ingest/layout_analyzer.py` 轻量版面切分
- [x] `src/ingest/formula_recognizer.py` 公式识别占位
- [x] 1 个示例论文 `data/papers/sample.pdf`（Attention Is All You Need, 2.1MB）
- [x] `scripts/00_quickstart.py` 一键跑通
- [x] `src/pipeline.py` CLI 入口（ingest/index/ask）
- [x] 12 个单元测试全部通过

**端到端验证**：
- 解析 15 页 → 512 个文本块、16 个标题、15 张 PNG
- 标题识别准确（"Attention Is All You Need"、"Abstract"、各小节标题）
- `python -m src.pipeline ingest data/papers/sample.pdf` 成功

**当前状态**：Week 1 完成 ✅，准备进 Week 2（向量化）

---

## Week 2 — 向量化与索引构建（阶段 2）[当前阶段]

### 前置补充：阶段 1.2 Figure 提取（Week 2 前半段）

Week 1 没做 figure 裁剪，CLIP 索引需要"按图搜"必须先把 figure 单独提出来。
- [ ] `src/ingest/figure_extractor.py` — 用 PyMuPDF 提取 figure bbox + 裁剪图片
- [ ] figure 元数据存为 `data/processed/<stem>/figures.json`

### 阶段 2：向量化与索引

- [ ] `src/ingest/chunker.py` — 固定长度分块（512 token + 128 重叠）
- [ ] `src/retrieval/text_retriever.py` — BGE 文本嵌入 + FAISS
- [ ] `src/retrieval/image_retriever.py` — CLIP 图片嵌入 + FAISS
- [ ] `src/retrieval/bm25_retriever.py` — BM25 关键词索引
- [ ] `src/retrieval/index_store.py` — 索引持久化（save/load）
- [ ] `pipeline index` 子命令实现
- [ ] `scripts/01_build_index.py` 端到端"解析+索引"
- [ ] 关键算法测试 + 内存/磁盘占用报告

### Week 2 决策（2026-07-05 对齐）
- 分块：固定长度 512 token + 128 重叠
- chunk 元数据：必带（doc_id/page/block_no/block_type）
- 索引：三套独立（text FAISS + image FAISS + BM25）
- 存储：FAISS 原生 + JSON metadata
- 模型加载：本地优先 → Hub fallback
- CLIP 图源：Figure 裁剪图（先把 figure 提取做了）

---

## 后续周次

- Week 3：阶段 3 混合检索与重排序
- Week 4：阶段 4 多模态生成 + 端到端联调
