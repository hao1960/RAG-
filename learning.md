# 学术论文多模态 RAG 问答系统 — 学习路线

> 这份学习路线是给**零基础或初学者**准备的。
> 目标是让你在做项目的过程中**有方向地学习**，而不是先学完所有理论再动手。
> 每个阶段都标注了 "理论" 和 "动手" 的配比建议。

---

## 学习路线总览

```
基础篇（2 周）
├── Python 基础
├── 机器学习基础概念
└── 深度学习入门
      │
      ▼
检索篇（2 周）
├── 文本表示与嵌入
├── 向量检索与 FAISS
├── BM25 与关键词检索
└── 检索评估指标
      │
      ▼
多模态篇（2 周）
├── 多模态学习基础
├── CLIP 模型
└── 版面分析与 OCR
      │
      ▼
RAG 系统篇（2 周）
├── RAG 架构详解
├── 大语言模型基础
├── Prompt Engineering
└── 系统评估
```

---

## 第一阶段：基础篇（建议 2 周）

> 目标：能读懂项目代码，能写简单的 Python 脚本。
> **理论 40% + 动手 60%**

### 1.1 Python 基础

**需要掌握到什么程度：**
- 变量、数据类型、条件判断、循环
- 函数定义与调用
- 列表、字典、集合的操作
- 文件读写（读/写 txt、json）
- pip 安装包 + import 导入

**推荐资源：**
- [Python 官方教程（中文）](https://docs.python.org/zh-cn/3/tutorial/) — 只需看完前 8 章
- [菜鸟教程 Python](https://www.runoob.com/python3/python3-tutorial.html) — 中文友好

**自查清单：**
- [ ] 能写函数读取一个 JSON 文件
- [ ] 能用 pip 安装第三方库
- [ ] 理解列表推导式 `[x for x in list]`
- [ ] 会用 `try/except` 做异常处理

### 1.2 机器学习基础概念

> 只学概念，不需要会算法推导。

| 概念 | 一句话理解 | 为什么本项目需要 |
|------|-----------|----------------|
| 特征（Feature） | 数据的数值化表示 | 文本/图片都要转成向量 |
| 向量（Vector） | 一串数字表示一个对象 | 文本嵌入的核心 |
| 相似度（Similarity） | 向量之间的距离 | 检索就是找最相似的 |
| 模型（Model） | 一个数学函数，输入→输出 | 嵌入模型、LLM 都是模型 |
| 训练 vs 推理 | 训练是学习，推理是用 | 本项目只用推理（现成模型） |

**推荐资源：**
- YouTube 搜索 "什么是机器学习" 看 3-5 个科普视频
- [3Blue1Brown 神经网络系列](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)（看前 3 集）
- 或者 [李宏毅 2024 机器学习课程前 2 讲](https://www.bilibili.com/video/BV1TD4y137mP/)

### 1.3 深度学习入门

本项目主要用到**预训练模型**（别人训练好的），你只需要了解基本概念：

- **神经网络**：输入 → 隐藏层 → 输出
- **Transformer**：现代 NLP 的基础架构（不要求深入）
- **PyTorch 基础**：张量（tensor）、加载模型、前向推理

```python
# 你只需要会写这个级别的 PyTorch 代码
import torch
from transformers import AutoModel

model = AutoModel.from_pretrained("bert-base-uncased")
inputs = torch.tensor([[1, 2, 3, 4, 5]])
outputs = model(inputs)
print(outputs.last_hidden_state.shape)
```

**推荐资源：**
- [PyTorch 60 分钟入门](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html)
- [HuggingFace 教程](https://huggingface.co/learn/nlp-course/chapter1/1?fw=pt)（只看 Chapter 1-2）

---

## 第二阶段：检索篇（建议 2 周）

> 目标：理解"怎么从一堆文档中找到最相关的内容"。
> **理论 50% + 动手 50%**

### 2.1 文本表示与嵌入

**核心问题：** 计算机怎么理解文字的意思？

**学习路径：**
1. One-hot 编码 → 词袋模型（简单但稀疏）
2. Word2Vec → 稠密向量（词义相近的向量也相近）
3. BERT 等预训练模型 → 考虑上下文的嵌入（本项目用的）

**关键概念：**
- **嵌入（Embedding）**：将文本转为固定长度的向量
- **余弦相似度**：衡量两个向量方向上的相似程度
- **sentence-transformers**：将句子转为向量的工具库

```python
# 你最终需要会写这个
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('BAAI/bge-small-zh-v1.5')
sentences = ["深度学习是一种机器学习方法", "RAG 系统用于信息检索"]
embeddings = model.encode(sentences)
print(embeddings.shape)  # (2, 384)
```

**推荐资源：**
- YouTube 搜索 "Word Embedding 直观理解"
- [HuggingFace 嵌入模型教程](https://huggingface.co/blog/getting-started-with-embeddings)
- 动手：用 sentence-transformers 嵌入 5 个句子，计算两两相似度

### 2.2 向量检索与 FAISS

**核心问题：** 给了 10 万个向量，怎么快速找到和查询最相似的？

**概念导论：**
- **暴力搜索**：和 10 万个逐一计算，O(n) 太慢
- **近似最近邻（ANN）**：牺牲一点点精度换百倍速度
- **FAISS**：Facebook 开源的向量检索库

**指标解释：**
- **Recall@K**：前 K 个结果中包含了多少正确答案
  - 举例：有 10 个正确答案，Retrieval 返回 Top-5 里包含了 3 个，Recall@5 = 3/10 = 30%
- **Precision@K**：前 K 个结果中有多少是相关的
  - 举例：返回的 Top-5 里有 2 个是相关的，Precision@5 = 2/5 = 40%
- 本项目主要关注 **Recall@5**

```python
import faiss
import numpy as np

# 索引 100 个 384 维向量
dim = 384
index = faiss.IndexFlatIP(dim)
index.add(np.random.rand(100, 384).astype('float32'))

# 查询
query = np.random.rand(1, 384).astype('float32')
scores, indices = index.search(query, k=5)
print(indices)  # 最相似的 5 个索引
```

**推荐资源：**
- [FAISS 官方文档](https://github.com/facebookresearch/faiss/wiki)（看 Getting Started 即可）
- [一文看懂 FAISS](https://zhuanlan.zhihu.com/p/357414033)（知乎）
- 动手：用 FAISS 构建一个小型检索系统（10 个文档）

### 2.3 BM25 与关键词检索

**核心思想：** 传统的信息检索方法，基于词频匹配。

- **TF-IDF**：词频 × 逆文档频率
- **BM25**：TF-IDF 的改进版（加上了长度归一化）
- 适合精确匹配关键词的场景（比如搜索 "Transformer"）

```python
from rank_bm25 import BM25Okapi

corpus = [
    "深度学习模型 Transformer",
    "注意力机制是 Transformer 的核心",
    "RAG 系统结合了检索和生成",
]
tokenized = [doc.split() for doc in corpus]
bm25 = BM25Okapi(tokenized)

query = "Transformer 注意力机制"
scores = bm25.get_scores(query.split())
# 返回每个文档的 BM25 分数
```

**推荐资源：**
- [BM25 算法详解](https://zhuanlan.zhihu.com/p/633244413)
- 动手：用 BM25 做一个小搜索 demo

### 2.4 RRF 与 Reranker

**RRF（Reciprocal Rank Fusion）**：
将多路检索结果合并排序的简单方法。核心公式：
```
score(d) = 求和 1/(k + rank_i(d))
```
直观理解：在越多路检索中排名靠前的文档，最终排名越高。

**Reranker（重排序）**：
- 先用向量检索快筛出 Top-50
- 再用交叉编码器逐对打分，选 Top-5
- 交叉编码器比向量检索更精确，但慢（所以只重排少量）

**推荐资源：**
- [RRF 论文解读](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)（看摘要即可）
- [BGE-Reranker 使用](https://huggingface.co/BAAI/bge-reranker-v2-m3)
- 动手：实现一个小型 RRF 融合函数

---

## 第三阶段：多模态篇（建议 2 周）

> 目标：理解怎么让模型"看"图片和文字。
> **理论 40% + 动手 60%**

### 3.1 多模态学习基础

> 本项目涉及的多模态：文本 + 图片 + 表格

**核心问题：** 怎么把图片和文字放到同一个向量空间？

**常见架构：**
- **双塔模型**：一个文本编码器 + 一个图片编码器，各自输出向量
- **对齐训练**：让"猫的图片"的向量和"猫的文字描述"的向量尽量靠近

### 3.2 CLIP 模型（本项目核心）

CLIP = Contrastive Language-Image Pre-training

```
"一只猫" → [文本编码器] → [0.2, 0.5, -0.1, ...]
[猫图]   → [图片编码器] → [0.3, 0.4, -0.2, ...]  ← 相近
[汽车图] → [图片编码器] → [0.8, -0.3, 0.6, ...]  ← 较远
```

**在本项目中的用途：**
- 将论文中的图片转为向量 → 存入 FAISS
- 用户提问时 → 将问题转为向量 → 在图片向量库中搜索

```python
from transformers import CLIPProcessor, CLIPModel
from PIL import Image

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# 图片嵌入
image = Image.open("figure.png")
inputs = processor(images=image, return_tensors="pt")
image_vec = model.get_image_features(**inputs)

# 文本嵌入（可选）
text_inputs = processor(text="a diagram", return_tensors="pt")
text_vec = model.get_text_features(**text_inputs)
```

**推荐资源：**
- [CLIP 论文精读（李沐）](https://www.bilibili.com/video/BV1SL4y1s76L/)（B 站）
- [OpenAI CLIP GitHub](https://github.com/openai/CLIP)（看 README 即可）
- 动手：用 CLIP 计算 3 张图和 5 个文字描述的相似度

### 3.3 OCR 与版面分析

**OCR（光学字符识别）**：从图片中提取文字。

| 工具 | 中文效果 | 上手难度 |
|------|---------|---------|
| PaddleOCR | ⭐⭐⭐ 最好 | 低 |
| Tesseract | ⭐⭐ 一般 | 低 |
| 百度 OCR API | ⭐⭐⭐ 好 | 低（需 API Key） |

**版面分析**：识别一页中有哪些区域（正文、标题、图、表、公式）。

**推荐资源：**
- [PaddleOCR 快速开始](https://github.com/PaddlePaddle/PaddleOCR/blob/release/2.7/doc/doc_ch/quickstart.md)
- [layoutparser 入门](https://layout-parser.readthedocs.io/)
- 动手：对一页论文 PDF 截图做 OCR，提取所有文字

---

## 第四阶段：RAG 系统篇（建议 2 周）

> 目标：理解完整的 RAG 工作原理，能跑通整个系统。
> **理论 30% + 动手 70%**

### 4.1 RAG 架构详解

RAG = Retrieval-Augmented Generation（检索增强生成）

```
传统 LLM：用户提问 → LLM 直接回答（可能胡编）
RAG：     用户提问 → 先从知识库检索 → LLM 基于检索结果回答（有据可查）
```

**为什么需要 RAG？**
- LLM 不知道你的私有数据（论文数据库）
- LLM 会"幻觉"（编造事实）
- RAG 让 LLM 基于给定材料回答，大大降低幻觉

**RAG 经典流程：**
```
文档 → 切分 → 嵌入 → 存入向量库
用户提问 → 嵌入 → 检索 → 获得相关文档 → 组装 Prompt → LLM → 回答
                      ↑                     ↑
                  召回阶段               生成阶段
```

**推荐资源：**
- [LangChain RAG 教程](https://python.langchain.com/docs/tutorials/rag/)
- [什么是 RAG（知乎）](https://zhuanlan.zhihu.com/p/687499180)
- 动手：用 LangChain 实现一个最简单的文本 RAG

### 4.2 大语言模型（LLM）基础

> 不需要理解细节，只需要会用。

**关键概念：**
- **API 调用**：调 OpenAI / 其他厂商的接口（最简单）
- **本地部署**：下载模型在自己机器上跑（需要 GPU）
- **系统提示（System Prompt）**：告诉 LLM 它的角色和行为规则
- **上下文窗口（Context Window）**：LLM 一次能处理的最大文本量

```python
# API 调用示例（最简单的方式）
from openai import OpenAI

client = OpenAI()
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "你是论文分析助手"},
        {"role": "user", "content": "请分析这篇论文的创新点"}
    ]
)
print(response.choices[0].message.content)
```

### 4.3 Prompt Engineering

> 学会写好的 Prompt 直接影响回答质量。

**基本原则：**
1. **角色设定**：告诉 LLM 它是什么角色
2. **提供上下文**：把检索到的内容放进去
3. **明确约束**：告诉 LLM 能做什么、不能做什么
4. **格式要求**：指定输出格式（结构化输出）

```
❌ 不好：回答这个问题
✅ 好：你是学术论文分析专家。根据以下论文片段回答用户问题。
    如果找不到答案，请说"不确定"。请注明每句话的引用页码。
```

**进阶技巧：**
- **Few-shot**：给 1-2 个例子再让 LLM 回答
- **Chain-of-Thought**：让 LLM 先思考再回答
- **结构化输出**：要求输出 JSON 格式便于解析

**推荐资源：**
- [OpenAI Prompt Engineering Guide](https://platform.openai.com/docs/guides/prompt-engineering)
- [吴恩达 Prompt Engineering 课程](https://www.deeplearning.ai/short-courses/chatgpt-prompt-engineering-for-developers/)
- 动手：写 5 个不同的 Prompt 对比效果

### 4.4 系统评估

**评估三阶段：**

```
① 检索评估（独立）
   问题 → 系统检索 → 看 Top-K 里有没有正确答案
   指标: Recall@K, Precision@K, MRR

② 生成评估（独立）
   给 LLM 正确答案的上下文 → 看生成质量
   指标: 答案准确率（人工标注）

③ 端到端评估（整体）
   原始问题 → 整个系统跑完 → 看最终答案
   指标: 综合评分
```

---

## 五、推荐的学习顺序（按周）

| 周次 | 学习内容 | 对应项目模块 |
|------|---------|-------------|
| 第 1 周 | Python + 基础 ML 概念 | 环境搭建 |
| 第 2 周 | PyTorch + HuggingFace 入门 | 理解模型加载 |
| 第 3 周 | 文本嵌入 + FAISS | Week 2 向量化 |
| 第 4 周 | BM25 + RRF + Reranker | Week 3 混合检索 |
| 第 5 周 | CLIP + 多模态基础 | Week 2 图片嵌入 |
| 第 6 周 | RAG 架构 + LLM 调用 | Week 4 生成 |
| 第 7 周 | Prompt Engineering + 评估 | Week 4-5 优化评估 |
| 第 8 周 | 查漏补缺 + 回顾 | 所有模块 |

> 这是一个比较宽松的 8 周计划。如果你时间更多，可以压缩到 4-6 周。
> 核心原则：**边做边学，不要先学完再做。**

---

## 六、常见问题

### Q: 我完全零基础，能做完这个项目吗？
能。对于零基础，建议花 2-3 周补 Python 基础 + 基本 ML 概念。然后从最简单的 MVP 版本开始，一步一步加功能。

### Q: 需要多少 GPU 算力？
- **纯文本 RAG**：不需要 GPU（可以用 CPU 跑嵌入）
- **多模态 RAG**：推荐 8GB+ VRAM（或直接用 API）
- 最低配置：一个有 8GB 显存的 GPU（如 RTX 3060 / 4060）

### Q: 预算大概多少？
- 如果用 API（OpenAI GPT-4o）：开发和测试约 $10-30
- 如果用开源模型（本地）：0 元（但需要 GPU）
- MVP 阶段建议用 API，理解了再换开源

### Q: 看不懂论文怎么办？
本项目**不需要**读原始论文。你只需要：
1. 看技术博客了解概念
2. 读库的官方文档学会用
3. 看别人写的教程跟着做

### Q: 遇到报错怎么办？
1. 复制错误信息到 Google/Stack Overflow 搜索
2. 看库的官方 GitHub Issues
3. 用 ChatGPT/Claude 解释错误
4. 断点调试（print 大法）
