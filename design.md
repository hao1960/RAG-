# 学术论文多模态 RAG 问答系统 — 项目设计框架

> 本文件描述项目的整体架构设计、模块拆分和实施路线图。
> 每一阶段都标注了对应的学习内容，建议在 learning.md 中学完相关知识后再动手。

---

## 一、项目概述

构建一个能够理解学术论文中的**文字、图片、表格、公式**等多模态内容，并支持自然语言问答的系统。

### 核心能力

| 能力 | 说明 |
|------|------|
| 多模态解析 | 识别论文中的图、表、公式，而不仅仅是纯文本 |
| 混合检索 | 文本 + 图片 + 关键词三路召回，融合排序 |
| 可追溯回答 | 答案附带原文截图、页码、置信度 |
| 置信度拒答 | 低置信度时不胡乱生成，避免"幻觉" |

---

## 二、系统架构

```
                        ┌─────────────────────────────┐
                        │        用户提问              │
                        │    "Figure 3 展示了什么？"    │
                        └──────────┬──────────────────┘
                                   │
        ┌──────────────────────────┼──────────────────────────┐
        │                          │                          │
        ▼                          ▼                          ▼
┌─────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  ① 文档预处理   │     │  ② 检索与融合    │     │  ③ 多模态生成    │
│                 │     │                  │     │                  │
│ PDF 按页解析    │     │ 文本向量召回      │     │ 多模态 LLM 推理  │
│ 图片+位置提取   │────▶│ 图片向量召回      │────▶│ Prompt 模板组装   │
│ 版面结构分析    │     │ BM25 关键词召回   │     │ 答案+截图+页码   │
│ 公式识别(LaTeX) │     │ RRF 融合排序      │     │ 置信度评估+拒答   │
│                 │     │ BGE-Reranker 重排 │     │                  │
└─────────────────┘     └──────────────────┘     └──────────────────┘
```

### 数据流

```
PDF 论文
  │
  ▼
┌─────────────────┐
│ PDF 按页解析    │───→ pages/page_001.png, page_002.png, ...
│ (pymupdf)       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ 版面结构分析     │───→ regions.json (类型 + 边界框)
│ (layoutparser)  │───→ figures/ (裁剪的图片)
└────────┬────────┘    ───→ tables/ (裁剪的表格)
         │              ───→ 文本 chunks (按段落切分)
         ▼
┌────────────────────────────────────────────┐
│  ② 向量化 + 索引                          │
│                                            │
│  文本 chunks ──→ 文本嵌入模型 ──→ FAISS 索引  │
│  图片 ─────────→ CLIP 模型 ────→ FAISS 索引  │
│  文本 ─────────→ BM25 索引                 │
└──────────────────┬─────────────────────────┘
                   │
                   ▼
┌────────────────────────────────────────────┐
│  ③ 混合检索                               │
│                                            │
│  用户问题 ──→ 文本向量召回 ──┐              │
│            ├── 图片向量召回 ──┼──→ RRF 融合  │
│            └── BM25 召回 ────┘       │      │
│                                       ▼      │
│                               BGE-Reranker    │
│                               (最终精排结果)   │
└──────────────────┬─────────────────────────┘
                   │
                   ▼
┌────────────────────────────────────────────┐
│  ④ 多模态生成                              │
│                                            │
│  检索结果 + 图片 ──→ Prompt 模板组装        │
│                    ──→ 多模态 LLM           │
│                    ──→ 答案 + 截图 + 页码   │
│                    ──→ 置信度评估 → 拒答或输出 │
└────────────────────────────────────────────┘
```

---

## 三、模块拆分与实施步骤

### 阶段 0：环境准备（1 天）

**目标：** 搭建开发环境，安装依赖。

```
项目根目录
├── data/
│   └── papers/        # 原始 PDF 论文
├── src/
│   ├── ingest/        # 文档预处理
│   │   ├── pdf_parser.py
│   │   ├── layout_analyzer.py
│   │   └── formula_recognizer.py
│   ├── retrieval/     # 检索模块
│   │   ├── text_retriever.py
│   │   ├── image_retriever.py
│   │   ├── bm25_retriever.py
│   │   ├── fusion.py          # RRF 融合
│   │   └── reranker.py
│   ├── generation/    # 生成模块
│   │   ├── prompt_builder.py
│   │   ├── llm_interface.py
│   │   └── confidence.py
│   └── utils/         # 工具函数
│       ├── file_utils.py
│       └── config.py
├── notebooks/         # Jupyter 实验
├── tests/
├── requirements.txt
├── design.md
└── learning.md
```

**检查清单：**
- [ ] Python 3.10+ 环境
- [ ] 安装 PyTorch（ CUDA 可选）
- [ ] `pip install pymupdf Pillow transformers faiss-cpu rank-bm25`
- [ ] 下载 3-5 篇开源 PDF 论文放入 `data/papers/`

---

### 阶段 1：文档预处理（预计 5-7 天）

> 对应 PPT 幻灯片 3 的 "① 文档预处理"

#### 1.1 PDF 按页提取

```python
# src/ingest/pdf_parser.py 核心逻辑
import fitz  # PyMuPDF

def pdf_to_images(pdf_path, output_dir):
    doc = fitz.open(pdf_path)
    for page_num in range(len(doc)):
        page = doc[page_num]
        # 将每页渲染为高分辨率图片
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        pix.save(f"{output_dir}/page_{page_num+1:03d}.png")
```

**产出：**
- `data/papers/paper1/pages/page_001.png`（每页截图）
- `data/papers/paper1/pages/meta.json`（页码、尺寸映射）

#### 1.2 版面结构分析

使用布局检测模型识别每页中的文本、图片、表格、公式区域。

```python
# 输入：page_001.png
# 输出：regions.json 格式
[
    {"type": "text",    "bbox": [x1, y1, x2, y2], "page": 1},
    {"type": "figure",  "bbox": [x1, y1, x2, y2], "page": 1},
    {"type": "table",   "bbox": [x1, y1, x2, y2], "page": 1},
    {"type": "formula", "bbox": [x1, y1, x2, y2], "page": 1},
]
```

根据识别的边界框，从原页面上裁剪出独立的图片/表格/公式文件。

#### 1.3 OCR 文字提取

- 对文本区域使用 OCR（`pytesseract` 或百度 OCR / 阿里云 OCR）
- 记录每段文本所在的页码和位置
- 中文论文推荐使用 PaddleOCR

#### 1.4 公式识别（可选增强）

- 使用 `pix2tex` 或对接 MathPix API
- 将公式图片转为 LaTeX 字符串

**初学者建议：** 阶段 1 可以先只做 PDF 按页提取 + 简单 OCR。版面分析和公式识别可以在后续迭代中逐步加入。

---

### 阶段 2：向量化与索引构建（预计 5-7 天）

#### 2.1 文本分块

将提取的文本按段落或固定长度切分：

| 策略 | 优点 | 缺点 |
|------|------|------|
| 固定长度分块 | 实现简单 | 可能切断语义 |
| 按段落分块 | 语义完整 | 长度不均 |
| 滑动窗口分块 | 覆盖全面 | 冗余度高 |

**推荐：** 先用固定长度（512 tokens），重叠 128 tokens。

#### 2.2 文本嵌入

```python
from sentence_transformers import SentenceTransformer

# 中文 + 英文学术场景推荐
model = SentenceTransformer('BAAI/bge-small-zh-v1.5')

chunks = ["...", "...", ...]  # 文本块列表
embeddings = model.encode(chunks, show_progress_bar=True)
# 形状: (文本块数量, 384)
```

#### 2.3 图片嵌入

```python
# 使用 CLIP 模型将图片转为向量
from transformers import CLIPProcessor, CLIPModel

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

images = [Image.open(img_path) for img_path in image_paths]
inputs = processor(images=images, return_tensors="pt")
image_embeddings = model.get_image_features(**inputs)
```

#### 2.4 构建索引

```python
import faiss
import numpy as np

# 文本向量索引
dim = 384  # bge-small 的输出维度
text_index = faiss.IndexFlatIP(dim)  # 内积（余弦相似度的替代）
text_index.add(text_embeddings)

# 图片向量索引
image_index = faiss.IndexFlatIP(dim)
image_index.add(image_embeddings)
```

#### 2.5 BM25 关键词索引

```python
from rank_bm25 import BM25Okapi

tokenized_corpus = [chunk.split() for chunk in text_chunks]
bm25 = BM25Okapi(tokenized_corpus)
scores = bm25.get_scores(query.split())
```

---

### 阶段 3：混合检索与重排序（预计 5-7 天）

> 对应 PPT 的 "② 检索与融合"

#### 3.1 三路召回

```
用户问题 → 同时执行三个检索：

① 文本向量召回: question → embed → FAISS search → Top-10 文本块
② 图片向量召回: question → embed → FAISS search → Top-10 图片
③ BM25 召回:   question → 分词 → BM25 score → Top-10 文本块
```

#### 3.2 RRF 融合

```python
# RRF: Reciprocal Rank Fusion
def rrf(results_list, k=60):
    """results_list: [ [(doc_id, score), ...], ... ] 多路检索结果"""
    scores = {}
    for results in results_list:
        for rank, (doc_id, _) in enumerate(results, start=1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)
    # 按融合分数降序排列
    return sorted(scores.items(), key=lambda x: -x[1])
```

#### 3.3 BGE-Reranker 重排序

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# 交叉编码器重排序模型
tokenizer = AutoTokenizer.from_pretrained('BAAI/bge-reranker-v2-m3')
model = AutoModelForSequenceClassification.from_pretrained('BAAI/bge-reranker-v2-m3')

pairs = [[query, candidate_text] for candidate_text in top_k_texts]
inputs = tokenizer(pairs, padding=True, truncation=True, return_tensors='pt')
scores = model(**inputs).logits.squeeze(-1).tolist()
```

**为什么需要三步？**
```
文本向量召回（语义广泛） ─┐
图片向量召回（多模态）   ─┼──→ RRF 融合（平衡各通路）──→ Reranker（精确排序）
BM25 召回（关键词精确）  ─┘
         速度: 快                         中                   慢
         范围: 广                         中                   精
```

---

### 阶段 4：多模态生成（预计 5-7 天）

> 对应 PPT 的 "③ 多模态生成"

#### 4.1 Prompt 模板

```python
system_prompt = """你是一个学术论文分析助手。根据提供的上下文信息回答用户问题。

规则：
1. 仅基于提供的上下文回答，不要使用你的预先知识
2. 在回答中标注信息来源的页码
3. 如果在上下文中找不到答案，请说"根据提供的材料，我无法回答这个问题"
4. 如果多个来源信息有冲突，指出冲突"""

user_prompt = f"""上下文信息：

【文本片段】
{retrieved_texts}

【相关图片】
（图片通过多模态模型的视觉输入传递）

用户问题：{question}

请回答：
1. 直接答案
2. 信息来源页码
3. 你的确信程度（高/中/低）"""
```

#### 4.2 多模态 LLM 接口

```python
# 以 OpenAI GPT-4o 为例
from openai import OpenAI

client = OpenAI()

def multimodal_ask(question, text_context, images, pages):
    content = [{"type": "text", "text": system_prompt}]
    content.append({"type": "text", "text": user_prompt})
    
    # 添加图片
    for img_path in images:
        import base64
        with open(img_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"}
        })
    
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": content}]
    )
    return response.choices[0].message.content
```

#### 4.3 置信度与拒答

实现两种拒答策略：

```python
def should_reject(confidence, threshold=0.6):
    """根据置信度决定是否拒答"""
    return confidence < threshold

# 策略 1: Prompt 中要求 LLM 输出置信度
# 在 Prompt 末尾加: "请用 0-1 的数字评估你的确信程度"

# 策略 2: 检查答案中是否引用了来源
# 没有引用来源页码的答案视为低置信度
```

---

## 四、MVP 定义（先做出这个）

如果时间有限，先做**最简单但完整**的版本：

```
输入：1 篇 PDF 论文

预处理（最少）：
  PDF 按页转图片 + OCR 提取文字 + 按页分 chunk

检索（最少）：
  只用文本向量召回（FAISS）

生成（最少）：
  将文本 chunk 送入文本 LLM，不要求多模态

输出：
  文字回答 + 引用页码

评估（最少）：
  人工看 10 个问答结果
```

**然后再逐步升级：**
1. 加图片/表格提取 → 2. 加图片向量召回 → 3. 加 BM25 → 4. 加 RRF + Reranker → 5. 换多模态 LLM

---

## 五、实施路线图

```
Week 1: 文档预处理
  环境搭建 → PDF 解析 → OCR → 结构化输出

Week 2: 检索系统
  文本嵌入 → FAISS 索引 → BM25 索引 → 验证单路召回

Week 3: 混合检索
  三路召回 → RRF 融合 → BGE-Reranker

Week 4: 生成 + 集成
  多模态 LLM 集成 → Prompt 设计 → 端到端联调

Week 5: 评测 + 优化
  构建评测集 → 评估 → 修复问题 → 整理
```

---

## 六、技术选型总结

| 模块 | 推荐工具 | 备选 |
|------|---------|------|
| PDF 解析 | pymupdf (fitz) | pdfplumber, PyPDF2 |
| OCR | PaddleOCR | pytesseract |
| 版面分析 | layoutparser + detectron2 | 手动规则 |
| 文本嵌入 | BAAI/bge-small-zh-v1.5 | text-embedding-3-small |
| 图片嵌入 | openai/clip-vit-base-patch32 | SigLIP |
| 向量数据库 | FAISS (学习用) | ChromaDB, Milvus |
| BM25 | rank-bm25 | Elasticsearch |
| 重排序 | BAAI/bge-reranker-v2-m3 | Cohere Rerank |
| 多模态 LLM | GPT-4o / Qwen-VL | Claude, CogVLM2 |
