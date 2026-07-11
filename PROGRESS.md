# RAG 问答系统 — 项目进度

## 2026-07-11 — 代码审查修复

- [x] 修复 `--no-images` / 纯文本索引无法重新加载的问题
- [x] 将置信度拒答决策落实到 CLI 和 Web 最终输出
- [x] 修复 Web 图注、figure 元数据插入 `innerHTML` 导致的 XSS 风险
- [x] 增加 25 MB 上传上限、PDF 文件头校验、问题长度与 Top-K 边界
- [x] 限制 Web 只能加载 `data/index` 下的完整索引，修复 artifact 路径前缀绕过
- [x] 上传文档 ID 加入内容摘要和索引模式，避免同名 PDF 相互覆盖
- [x] 串行化索引构建与本地模型检索，降低并发内存峰值
- [x] FAISS 改为字节序列化，支持中文工程路径
- [x] 图片路径改为相对索引目录保存，项目移动后仍可加载
- [x] 校验 FAISS 向量数量与元数据数量一致性
- [x] chunk 保存全部来源页，跨页引用不再只标记第一页
- [x] 新增索引、Web 安全和拒答回归测试；全量验证：53 passed

> 本文件按时间倒序记录项目进展。每个 commit 关联到本文件相应章节。
> 详细设计见 `design.md`，学习路线见 `learning.md`。

---

## Week 4 — 基础问答生成链路（阶段 3+4 补齐）

- [x] `src/indexing.py` — 抽出可复用索引构建流程，`pipeline index` 正式接入
- [x] `src/retrieval/fusion.py` — RRF 融合
- [x] `src/retrieval/reranker.py` — BGE reranker 包装（CLI 用 `--reranker` 显式启用）
- [x] `src/retrieval/hybrid_retriever.py` — 文本向量 + BM25 + 图片向量混合检索
- [x] `src/generation/prompt_builder.py` — 问答上下文与 Prompt 组装
- [x] `src/generation/llm_interface.py` — DeepSeek/OpenAI 兼容接口
- [x] `src/generation/confidence.py` — high/medium/low 置信度解析与页码引用检查
- [x] `src/generation/local_answer.py` — 本地抽取式回答，不依赖 DeepSeek API
- [x] `src/ingest/table_detector.py` — 轻量表格候选检测
- [x] `src/ingest/formula_recognizer.py` — 轻量公式候选检测
- [x] `src/web_app.py` — 本地 Web 前端，支持上传 PDF、构建索引和问答
- [x] `pipeline ask` — 加载索引、混合检索、dry-run、LLM 生成入口
- [x] 新增 `tests/test_fusion.py`、`tests/test_confidence.py`、`tests/test_local_answer.py`、`tests/test_table_detector.py`、`tests/test_formula_recognizer.py`

### 本轮验证（2026-07-06）

- `python -m pytest -q --basetemp=.pytest_tmp2`：43 passed
- `python -m src.pipeline index data\papers\sample.pdf`：成功
  - 15 页，512 个文本块，3 张 figure，33 个 chunk
  - 索引输出：`data/index/sample`
- `python -m src.pipeline ask 'What is the Transformer architecture?' --index data\index\sample --dry-run`：成功
- DeepSeek 生成已接入；无 API Key 时可用 `--local` 做离线抽取式回答

---

## Week 2 — 向量化与索引构建（阶段 2）

### 前置补充：阶段 1.2 Figure 提取（Week 2 前半段）

- [x] `src/ingest/figure_extractor.py` — PyMuPDF 提取 figure bbox + 裁剪 + caption 配对
- [x] `tests/test_figure_extractor.py` — 3 个测试
- [x] pipeline 集成：ingest 自动跑 figure 提取
- 验证：sample.pdf 提取 3 张图（Figure 1 + Figure 2 左右），caption 配对正确

### 阶段 2：向量化与索引

- [x] `src/ingest/chunker.py` — 固定 token 分块（512 + 128 overlap）
- [x] `src/retrieval/text_retriever.py` — BGE 文本嵌入 + FAISS IndexFlatIP
- [x] `src/retrieval/image_retriever.py` — CLIP 图片嵌入 + FAISS
- [x] `src/retrieval/bm25_retriever.py` — BM25 关键词索引（中英分词 + rank-bm25）
- [x] `src/retrieval/index_store.py` — IndexBundle 统一 save/load
- [x] `src/utils/models.py` — 模型加载工具（本地优先 + Hub fallback）
- [x] `scripts/01_build_index.py` — 端到端索引构建
- [x] `tests/test_bm25_retriever.py` — 8 个测试
- [x] `tests/test_chunker.py` — 7 个测试用 StubTokenizer

### Week 2 环境

- Python 3.12.8 venv @ `.venv/`
- torch 2.5.1+cu124 (CUDA 12.4) — 验证 `cuda True`
- transformers 4.46.3, sentence-transformers 3.2.1, faiss-cpu 1.9.0
- numpy 2.5.1, sympy 1.13.1, huggingface-hub 0.36.2
- 沙盒无法访问 HuggingFace Hub（SSL 证书）— **本机首次跑会下载 BGE/CLIP 模型**

### 沙盒限制（重要）

- ❌ git push 走代理时 TLS 握手失败
- ❌ HuggingFace Hub 下载 SSL 失败
- ✅ git ls-remote / 单元测试 / FAISS 都能跑
- ✅ numpy 2.x 与 faiss-cpu 兼容
- ✅ torch CUDA 正常工作

### 周末回顾

- **30 个测试全过**（12 layout/file_utils/figure + 7 chunker + 8 bm25 + 3 figure）
- 14 个新 commit
- 端到端：parse → extract figures → chunk → embed → index — 全部代码就位
- 等用户本机跑 `scripts/01_build_index.py` 验证完整链路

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
- **已 push 到 GitHub**：commit `1bba461` 起到 `ea90860`，共 13 个 commits

**当前状态**：Week 1 完成 ✅

---

## 后续周次

- Week 3：阶段 3 混合检索与重排序
- Week 4：阶段 4 多模态生成 + 端到端联调
