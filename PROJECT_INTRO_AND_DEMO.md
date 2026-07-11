# 学术论文多模态 RAG 问答系统项目介绍与功能展示

## 1. 项目概述

本项目是一个面向学术论文的多模态 RAG（Retrieval-Augmented Generation，检索增强生成）问答系统。系统目标是让用户上传或指定一篇 PDF 学术论文后，可以用自然语言向论文提问，系统自动从论文中检索相关文字、图片和图注信息，再调用大语言模型生成带来源依据的回答。

与普通文本问答系统不同，本项目重点处理学术论文中的多模态信息，包括：

- 论文正文、标题、摘要、参考文献等文本信息；
- 论文中的 figure 图片及其图注；
- 页码、文本块位置、图片路径等可追溯元数据；
- 文本向量检索、关键词检索和图片向量检索三路召回结果。

项目当前已经实现从 PDF 解析、索引构建、混合检索到 LLM 问答生成的基础端到端流程，适合作为学习型 RAG 系统、课程设计或学术论文智能问答原型。

## 2. 项目背景与意义

学术论文通常篇幅较长，信息密度高，包含大量公式、图表、实验设置和引用。传统关键词搜索只能找到局部匹配内容，难以回答类似“这篇论文的模型结构是什么”“图 1 展示了什么”“该方法为什么比 RNN 更适合并行计算”这类需要综合理解的问题。

RAG 方法将“检索”和“生成”结合起来：

1. 检索阶段负责从论文中找到相关证据；
2. 生成阶段负责基于证据组织自然语言答案；
3. 来源追溯机制负责告诉用户答案来自哪些页码、文本片段或图片。

因此，本项目的核心意义在于：把静态 PDF 论文转化成一个可查询、可追溯、可交互的知识源。

## 3. 系统总体架构

系统采用四阶段流水线：

```text
PDF 论文
  ↓
文档解析与预处理
  - PyMuPDF 提取文本块
  - 渲染页面图片
  - 识别标题、正文、图注
  - 提取 figure 图片
  ↓
索引构建
  - 文本 chunk 切分
  - BGE 文本向量嵌入
  - CLIP 图片向量嵌入
  - BM25 关键词索引
  - FAISS 向量索引保存
  ↓
混合检索
  - 文本向量检索
  - BM25 关键词检索
  - 图片向量检索
  - RRF 融合排序
  - 可选 BGE reranker 重排序
  ↓
答案生成
  - 组装 Prompt
  - 调用 DeepSeek/OpenAI 兼容接口
  - 输出答案、来源、confidence
```

## 4. 主要模块说明

### 4.1 文档解析模块

位置：`src/ingest/`

主要文件：

- `pdf_parser.py`：使用 PyMuPDF 解析 PDF，提取每页文本块、页码、bbox、字体等信息；
- `layout_analyzer.py`：基于规则识别标题、正文、图注等版面类型；
- `figure_extractor.py`：提取论文中的 figure 图片，保存裁剪后的 PNG，并与 caption 配对；
- `table_detector.py`：基于图表标题、对齐列和数字行检测表格候选；
- `formula_recognizer.py`：基于 LaTeX、数学符号和等式形态检测公式候选；
- `chunker.py`：将文本块切分为适合 embedding 的 chunk，默认 512 token，128 token overlap。

该模块的输出主要保存在：

```text
data/processed/<paper_name>/
```

例如示例论文输出目录为：

```text
data/processed/sample/
```

其中包含：

- `text_blocks.json`
- `titles.json`
- `figures.json`
- `tables.json`
- `formulas.json`
- `figures/*.png`

### 4.2 索引构建模块

位置：`src/indexing.py`、`src/retrieval/`

系统构建三类索引：

| 索引类型 | 工具 | 作用 |
|---|---|---|
| 文本向量索引 | BGE + FAISS | 根据语义相似度召回文本片段 |
| 图片向量索引 | CLIP + FAISS | 根据文本问题召回相关论文图片 |
| 关键词索引 | BM25 | 根据精确关键词召回文本片段 |

索引统一保存到：

```text
data/index/<paper_name>/
```

示例论文的索引目录为：

```text
data/index/sample/
```

其结构如下：

```text
data/index/sample/
├── text/
│   ├── text.index
│   └── text_meta.json
├── image/
│   ├── image.index
│   └── image_meta.json
└── bm25/
    └── bm25_meta.json
```

### 4.3 混合检索模块

位置：`src/retrieval/`

主要文件：

- `text_retriever.py`：文本向量检索；
- `image_retriever.py`：图片向量检索；
- `bm25_retriever.py`：BM25 关键词检索；
- `fusion.py`：RRF（Reciprocal Rank Fusion）融合；
- `reranker.py`：BGE reranker 包装；
- `hybrid_retriever.py`：统一执行文本、关键词和图片检索。

混合检索的优势是：

- 文本向量适合语义相似问题；
- BM25 适合术语、模型名、图号等精确匹配；
- CLIP 图片检索可以找出与问题相关的论文图片；
- RRF 能平衡多路召回结果，降低单一检索方式的偏差。

### 4.4 答案生成模块

位置：`src/generation/`

主要文件：

- `prompt_builder.py`：将检索结果组装为 LLM 可读的上下文；
- `llm_interface.py`：调用 DeepSeek/OpenAI 兼容接口；
- `confidence.py`：解析 LLM 输出中的 confidence，并检查是否包含页码来源。
- `local_answer.py`：不调用外部 API 的本地抽取式回答生成，用于离线演示。

如果配置了 `.env` 中的 `DEEPSEEK_API_KEY`，系统可以输出最终自然语言答案。如果不配置 API，也可以使用 `--dry-run` 查看检索上下文。

## 5. 当前完成度

截至当前版本，项目已经完成：

- PDF 文本解析；
- 页面与文本块元数据保留；
- figure 图片提取；
- caption 配对；
- 表格候选检测；
- 公式候选检测；
- 文本 chunk 切分；
- BGE 文本向量索引；
- CLIP 图片向量索引；
- BM25 关键词索引；
- FAISS 索引保存与加载；
- RRF 混合检索；
- 可选 reranker；
- DeepSeek 问答接口；
- 本地抽取式问答模式；
- 本地 Web 前端，支持上传 PDF、构建索引和浏览器问答；
- dry-run 检索上下文展示；
- 53 个单元与回归测试通过。

仍可继续增强的方向：

- 表格结构化抽取；
- 公式识别与 LaTeX 化；
- 更强的版面分析模型；
- 更稳定的 reranker 默认流程；
- 前端界面；
- 批量论文库检索；
- 自动生成引用截图和高亮区域。

## 6. 运行与验证方式

### 6.1 安装依赖

```powershell
cd D:\RAG\RAG-
pip install -r requirements.txt
```

### 6.2 下载示例论文

```powershell
python scripts/download_sample.py
```

示例论文会保存到：

```text
data/papers/sample.pdf
```

### 6.3 构建索引

```powershell
python -m src.pipeline index data\papers\sample.pdf
```

成功后可以看到类似结果：

```text
[index] 完成
[index] 页数: 15
[index] 文本块: 512
[index] figures: 3
[index] chunks: 33
[index] index: data\index\sample
```

### 6.4 只验证检索，不调用 LLM

```powershell
python -m src.pipeline ask 'What is the Transformer architecture?' --index data\index\sample --dry-run
```

该命令会输出检索到的文本片段、图片图注和图片路径。

也可以直接保存到文件：

```powershell
python -m src.pipeline ask 'What is the Transformer architecture?' --index data\index\sample --dry-run --output result.txt
```

### 6.5 本地抽取式回答，不调用 API

```powershell
python -m src.pipeline ask 'What is the Transformer architecture?' --index data\index\sample --local --output local_answer.txt
```

该模式不会调用 DeepSeek，只会基于检索到的文本和图注生成一个可追溯的抽取式答案。它适合无 API Key、课堂演示或快速检查检索效果。

### 6.6 调用 DeepSeek 生成最终答案

在项目根目录创建 `.env`：

```env
DEEPSEEK_API_KEY=你的 API Key
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_MODEL=deepseek-chat
```

然后运行：

```powershell
python -m src.pipeline ask 'What is the Transformer architecture?' --index data\index\sample
```

### 6.7 启动 Web 前端

```powershell
python -m src.web_app
```

然后在浏览器打开：

```text
http://127.0.0.1:8000
```

前端页面支持：

- 上传 PDF 学术文档；
- 自动构建文本、图片和 BM25 索引；
- 选择已有索引文档；
- 输入自然语言问题；
- 选择 DeepSeek 生成、本地抽取式回答或 dry-run 检索上下文；
- 展示相关 figure 图注和图片。

## 7. 引用文献与功能展示

### 7.1 引用文献

本项目使用的示例论文为：

> Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. arXiv:1706.03762.

论文链接：

```text
https://arxiv.org/abs/1706.03762
```

该论文提出了 Transformer 架构。根据 arXiv 页面记录，论文作者包括 Ashish Vaswani、Noam Shazeer、Niki Parmar、Jakob Uszkoreit、Llion Jones、Aidan N. Gomez、Łukasz Kaiser 和 Illia Polosukhin，发布时间为 2017 年 6 月 12 日。

### 7.2 选择该文献的原因

选择《Attention Is All You Need》作为功能展示文献，原因如下：

1. 论文结构完整，包含标题、摘要、模型结构、实验结果、参考文献等典型学术论文元素；
2. 论文包含关键 figure，例如 Figure 1 展示 Transformer 模型架构，Figure 2 展示 Scaled Dot-Product Attention 和 Multi-Head Attention；
3. 论文篇幅适中，适合快速解析和索引；
4. 论文内容与现代大模型和 RAG 系统高度相关，便于展示问答价值。

### 7.3 示例问题一：Transformer 的模型架构是什么？

用户问题：

```text
What is the Transformer architecture?
```

运行命令：

```powershell
python -m src.pipeline ask 'What is the Transformer architecture?' --index data\index\sample
```

系统流程：

1. 加载 `data/index/sample` 中的文本、图片和 BM25 索引；
2. 将问题编码为 BGE 文本向量；
3. 在 FAISS 文本索引中检索语义相关 chunk；
4. 使用 BM25 检索包含 `Transformer`、`architecture` 等关键词的文本；
5. 使用 CLIP 根据问题检索相关 figure；
6. 使用 RRF 融合文本向量与 BM25 结果；
7. 将检索到的文本和图片图注组装进 Prompt；
8. 调用 DeepSeek 生成自然语言答案。

检索到的关键证据包括：

```text
【文本 | 第 2 页】
The Transformer follows this overall architecture using stacked self-attention and point-wise,
fully connected layers for both the encoder and decoder...

【图片 | 第 3 页 | fig_003_01】
图注：Figure 1: The Transformer - model architecture.
图片路径：data\processed\sample\figures\fig_003_01.png
```

系统生成的答案示例：

```text
Transformer 是一种基于注意力机制的新型网络架构，完全摒弃了循环和卷积结构。
它采用 encoder-decoder 结构，编码器和解码器都由 N=6 个相同层堆叠而成。
每层包含两个核心子层：多头自注意力机制和位置前馈网络。每个子层外部使用
残差连接，并接 layer normalization。所有子层和嵌入层的输出维度为 d_model=512。

来源：第 2 页，Figure 1。
confidence：high
```

功能说明：

- 文本检索找到了论文第 2 页的模型结构描述；
- 图片检索找到了 Figure 1 的 Transformer 架构图；
- LLM 将检索证据整理成简洁答案；
- 页码和 Figure 信息使答案可追溯。

### 7.4 示例问题二：Figure 2 展示了什么？

用户问题：

```text
What does Figure 2 show?
```

可运行命令：

```powershell
python -m src.pipeline ask 'What does Figure 2 show?' --index data\index\sample --dry-run
```

系统应检索到如下图片信息：

```text
【图片 | 第 4 页 | fig_004_01】
图注：Figure 2: (left) Scaled Dot-Product Attention. (right) Multi-Head Attention consists of several attention layers running in parallel.

【图片 | 第 4 页 | fig_004_02】
图注：Figure 2: (left) Scaled Dot-Product Attention. (right) Multi-Head Attention consists of several attention layers running in parallel.
```

该示例展示了系统的多模态能力：不仅能检索论文正文，还能检索图片和图注，并把图片路径返回给用户。

### 7.5 示例问题三：这篇论文的核心贡献是什么？

用户问题：

```text
What is the main contribution of this paper?
```

系统通常会检索到摘要部分：

```text
【文本 | 第 1 页】
We propose a new simple network architecture, the Transformer, based solely on attention mechanisms,
dispensing with recurrence and convolutions entirely.
```

可生成答案：

```text
这篇论文的核心贡献是提出 Transformer 架构。它完全基于 attention mechanism，
不再依赖传统的循环神经网络或卷积神经网络。论文还展示了该模型在机器翻译任务上
具有更好的并行性、更短的训练时间和较强的性能表现。

来源：第 1 页摘要。
confidence：high
```

## 8. 功能展示总结

通过《Attention Is All You Need》这篇论文，本项目展示了以下能力：

| 能力 | 展示结果 |
|---|---|
| PDF 解析 | 成功解析 15 页论文 |
| 文本抽取 | 提取 512 个文本块 |
| 图片抽取 | 提取 3 张 figure 图片 |
| 表格/公式候选 | 输出 `tables.json` 和 `formulas.json` |
| 文本索引 | 构建 33 个 chunk 的 BGE + FAISS 索引 |
| 图片索引 | 构建 3 张图片的 CLIP + FAISS 索引 |
| 关键词检索 | 构建 BM25 索引 |
| 混合检索 | 能同时返回文本证据与图片证据 |
| 问答生成 | 能基于检索上下文生成自然语言答案 |
| 离线回答 | 支持 `--local` 抽取式回答 |
| Web 前端 | 支持上传 PDF、构建索引、提问和查看图片证据 |
| 来源追溯 | 输出页码、figure 编号和图片路径 |

## 9. 项目价值

本项目的价值可以概括为三点：

1. 学习价值：完整覆盖 RAG 系统中的解析、切分、向量化、索引、检索、融合、生成等关键流程；
2. 应用价值：可以作为论文阅读助手原型，帮助用户快速理解论文结构、方法和实验；
3. 扩展价值：后续可以扩展为多论文知识库、课程资料问答系统、实验报告分析工具或科研文献助手。

## 10. 后续改进计划

后续可以继续补充：

- 增加 Web UI 或桌面端界面；
- 支持上传任意 PDF 并自动构建索引；
- 支持多篇论文跨文档检索；
- 增加表格结构化抽取；
- 增加公式识别；
- 输出带截图的可视化引用；
- 增加问答日志和评测集；
- 对检索结果加入 reranker 默认流程；
- 优化中文问题下的检索排序。

## 参考资料

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). *Attention Is All You Need*. arXiv:1706.03762. https://arxiv.org/abs/1706.03762
