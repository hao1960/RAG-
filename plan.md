# 项目执行计划（2026-07-05 对齐）

> 本文件记录了项目开始前的所有关键决策，作为后续开发时的参考。
> 不在每次进度更新时修改；只在新决策产生时追加"补充决策"章节。

## 项目目标

按 `design.md` 的 5 阶段路线图，**4 周内跑通编码任务**（数据集合评测由其他人负责）。

## 协作模式

**B 模式：AI 设计 + 人类落地** 已修订为 **"AI 直接写编码任务"**（用户明确要求）。

每写完一个函数立即 `git commit`，commit history 干净且可回滚。

## 关键决策一览

| # | 决策点 | 选择 | 备注 |
|---|---|---|---|
| D1 | 项目目录根 | `E:\多模态应用\projects\RAG问答系统\` | 已存在 |
| D2 | Git 仓库 | 已 init，main 分支 | commit `1bba461` 待 push |
| D3 | `rebuttal/` | gitignore 整个目录 | 本地保留 |
| D4 | 大型二进制（PDF/PPTX）| gitignore | 本地保留 |
| D5 | 数据集 | `data/papers/sample.pdf`（1 篇示例论文） | 仓库带一篇做 demo |
| D6 | Python | 3.12 venv，路径 `.venv/` | 项目内 |
| D7 | 包管理 | `requirements.txt` 锁版本 | 复现性强 |
| D8 | API Key | `.env` 文件 + `python-dotenv` | `.env` gitignore |
| D9 | LLM 服务 | DeepSeek（OpenAI 兼容协议） | 用户提供 API Key |
| D10 | 嵌入/重排 | 本地（BGE-small-zh、BGE-reranker-v2-m3、CLIP） | RTX 4060 Laptop 8GB |
| D11 | 版面分析 | 位置+密度规则（**不**装 detectron2） | 规避安装坑 |
| D12 | OCR | PaddleOCR（双轨：PyMuPDF 优先，扫描件走 OCR）| paddlepaddle + PaddleOCR |
| D13 | 模型加载 | 本地优先 → HF Hub fallback | 路径 `models/`（gitignore）|
| D14 | 单元测试 | 只给关键算法写（RRF、confidence、reranker 包装） | 其余靠 notebooks 验证 |
| D15 | 进度记录 | `PROGRESS.md`（根目录）+ `.workbuddy/memory/` | 每完成一部分追加 |
| D16 | 排期 | 4 周，每阶段 1 周 | Week 1：环境+解析 |
| D17 | 编码粒度 | 函数粒度 commit | 写一个函数 commit 一次 |
| D18 | 会话交接 | 每个周末做 handoff → 写 memory | 防失忆 |
| D19 | 远程仓库 | `https://github.com/hao1960/RAG-` | commit `1bba461` 待 push |

## 排期

| 周 | 阶段 | 里程碑 |
|---|---|---|
| Week 1 | 0+1 | 环境+解析：`pdf_parser.py` + `layout_analyzer.py` + quickstart |
| Week 2 | 2 | 向量化：BGE 文本向量、CLIP 图片向量、FAISS、BM25 |
| Week 3 | 3 | 混合检索：RRF 融合、BGE-Reranker 重排 |
| Week 4 | 4 | 生成：DeepSeek 接入、Prompt 模板、置信度拒答、端到端 |

## 风险与缓解

| 风险 | 缓解 |
|---|---|
| Python 3.13 ML 库兼容性 | 用 3.12 venv |
| detectron2 装不上 | 用纯规则版面分析 |
| PaddleOCR 装失败 | 双轨：PyMuPDF 优先 |
| HuggingFace 模型下载慢 | 本地优先 + Hub fallback |
| DeepSeek API 限流 | 重试 + 指数退避 |
| 显存不够（8GB 跑多模态 LLM）| 阶段 4 用 API，不本地部署多模态 LLM |

## 推送策略

本轮不立即 push，等 Week 1 跑出第一段可工作的代码后**与 `1bba461` 一起** push。
