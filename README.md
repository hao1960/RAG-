# 学术论文多模态 RAG 问答系统

> 一个能"看懂"学术论文（文字 / 图片 / 表格 / 公式）并回答自然语言问题的 RAG 系统。

本仓库目前已推进到 **Week 4 基础端到端阶段**：PDF 解析、figure 提取、表格/公式候选检测、文本/图片/BM25 索引、混合检索、Prompt 组装、本地抽取式回答和 DeepSeek 问答接口都已接入。实际 LLM 生成需要在 `.env` 中配置 `DEEPSEEK_API_KEY`。

## 项目目标

构建一个端到端的 RAG（Retrieval-Augmented Generation）系统，专门处理**学术论文**：

- 📄 多模态文档解析（文字 + 图片 + 表格 + 公式）
- 🔍 混合检索（文本向量 + 图片向量 + BM25 关键词）
- 🧠 多模态 LLM 回答生成
- ✅ 可追溯的答案（附带原文截图、页码、置信度）
- 🚫 置信度不足时拒答，避免"幻觉"

## 仓库结构

```
.
├── design.md                  # 系统设计框架（架构 / 模块 / 实施路线）
├── learning.md                # 零基础学习路线（8 周计划）
├── plan.md                    # 项目执行计划（决策记录）
├── PROGRESS.md                # 进度跟踪（按周更新）
├── README.md                  # 本文件
├── .gitignore                 # 忽略 rebuttal/、PPT/PDF、.venv 等本地文件
├── .env.example               # DeepSeek API Key 占位
├── requirements.txt           # 锁版本的依赖清单
├── src/
│   ├── pipeline.py            # CLI 入口（ingest/index/ask）
│   ├── ingest/                # 阶段 1：PDF 解析、版面分析、公式识别
│   ├── retrieval/             # 阶段 2-3：向量/BM25 检索
│   ├── generation/            # 阶段 4：LLM 生成与置信度
│   └── utils/                 # 配置、文件工具
├── data/                      # 数据（gitignore）
│   └── papers/sample.pdf      # 示例论文（Attention Is All You Need）
├── notebooks/                 # Jupyter 实验
├── tests/                     # 单元测试
├── scripts/                   # 工具脚本（下载示例、quickstart）
└── rebuttal/                  # CVPR 官方 LaTeX rebuttal 模板（已忽略）
```

## 文档导览

- **想了解整体设计** → 阅读 [`design.md`](./design.md)
  - 系统架构图与数据流
  - 五阶段实施路线（环境 → 预处理 → 向量化 → 检索 → 生成）
  - MVP 优先策略与技术选型
- **想从零开始学习** → 阅读 [`learning.md`](./learning.md)
  - 基础篇 → 检索篇 → 多模态篇 → RAG 系统篇
  - 每个阶段都标了理论 / 动手比例与资源链接

## 路线图

- [x] 项目设计 + 学习路线
- [x] Week 1：环境搭建 + 文档预处理（PDF 解析、版面分析、单元测试）
- [x] Week 2：向量化与索引（文本/图片嵌入、FAISS、BM25）
- [x] Week 3：混合检索与重排序（RRF、BGE-Reranker 可选）
- [x] Week 4：基础问答生成链路（DeepSeek 接入、Prompt、置信度；待用户配置 API Key 后实测生成）

## 快速开始

```bash
# 1. 创建虚拟环境（已存在 .venv/）
python -m venv .venv  # Windows 跳过此步，仓库自带 .venv

# 2. 激活 venv
source .venv/Scripts/activate  # Git Bash; PowerShell 用 .venv\Scripts\Activate.ps1

# 3. 安装依赖
pip install -r requirements.txt

# 4. 复制 .env.example 为 .env 并填入 DeepSeek API Key
cp .env.example .env
# 编辑 .env 填入 DEEPSEEK_API_KEY

# 5. 下载示例论文（首次运行）
python scripts/download_sample.py

# 6. 跑通 PDF 解析
python -m src.pipeline ingest data/papers/sample.pdf

# 7. 构建三路索引
python -m src.pipeline index data/papers/sample.pdf

# 8. 只看检索上下文（不调用 LLM）
python -m src.pipeline ask "What is the Transformer architecture?" --index data/index/sample --dry-run

# 9. 本地抽取式回答（不调用 LLM）
python -m src.pipeline ask "What is the Transformer architecture?" --index data/index/sample --local

# 10. 配置 .env 后调用 DeepSeek 生成答案
python -m src.pipeline ask "What is the Transformer architecture?" --index data/index/sample

# 11. 启动本地 Web 前端
python -m src.web_app
```

Web 前端默认地址：

```text
http://127.0.0.1:8000
```

页面支持上传 PDF、构建索引、选择已有索引文档，并使用 DeepSeek 或本地抽取模式进行问答。

上传文件上限为 25 MB。取消“构建图片索引”时会生成可正常加载的纯文本索引；上传文档使用内容摘要生成独立 ID，避免同名文件覆盖。Web 服务默认只监听 `127.0.0.1`。

详见 [`PROGRESS.md`](./PROGRESS.md) 和 [`plan.md`](./plan.md)。

## 技术栈预览

| 模块 | 工具 |
|------|------|
| PDF 解析 | PyMuPDF |
| OCR | PaddleOCR |
| 版面分析 | layoutparser |
| 文本嵌入 | BAAI / bge-small-zh-v1.5 |
| 图片嵌入 | OpenAI CLIP |
| 向量库 | FAISS |
| 关键词 | BM25 (rank-bm25) |
| 重排序 | BAAI / bge-reranker-v2-m3 |
| 多模态 LLM | GPT-4o / Qwen-VL |

## License

TBD
