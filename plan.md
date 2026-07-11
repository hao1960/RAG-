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

## 2026-07-11 补充计划：提交前实验与验收

### 交付范围

明日提交前完成以下三项核心交付物：

1. 可运行且测试通过的项目代码；
2. 三篇论文、12 个问题的可复现验收实验；
3. `docs/experiment_report.tex` 实验报告及必要结果文件。

`PROJECT_INTRO_AND_DEMO.md` 由另一位开发者维护，本轮不修改。根目录的
`homework assignment.pdf` 与本项目无关，不纳入数据集或实验报告。

### 验收论文

1. Attention Is All You Need（现有样本）；
2. Deep Residual Learning for Image Recognition（待下载）；
3. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding（待下载）。

论文统一放入 `data/papers/acceptance/`，下载后记录来源、访问日期和 SHA-256。

### 用例与模式

每篇论文设置四个问题：核心贡献、方法结构、Figure/Table、论文外负例，共
12 个用例。用例定义维护在 `docs/acceptance_cases.json`。

每个用例运行三种模式：

- dry-run：核对 Top-5 检索证据；
- local：验证无 API 的抽取式回答；
- llm：验证 DeepSeek 生成、来源引用与拒答。

### 验收指标

- 文本证据 Top-5 命中率；
- Figure/Table 证据命中率；
- 来源引用正确率；
- 负例拒答准确率；
- 三篇索引构建与重载成功率。

最低验收线：文本命中率不低于 75%，图表命中率不低于 66.7%，来源引用
正确率不低于 75%，三个负例至少正确拒答两个，三篇索引均可重新加载。

### 执行顺序

1. 下载 P2/P3，复核三篇 PDF 的页码、Figure 和 Table；
2. 构建并重载三篇索引，记录统计量和耗时；
3. 运行 12 个 dry-run，完成证据判定；
4. 运行 12 个 local 回答；
5. 用户填写 `.env` 后运行 12 个 DeepSeek 回答；
6. 汇总四项指标，保留失败案例并分析原因；
7. 回填 `docs/experiment_report.tex`，编译 PDF 并检查排版；
8. 重新运行全部测试，确认 Git 提交范围后完成最终提交。

### Web Demo 功能验收

Web Demo 只做一条完整浏览器链路，不重复运行全部 12 个算法用例。统一使用
Attention Is All You Need。保留算法验收生成的 `data/index/attention-is-all-you-need/`；
Web 上传会按“内容摘要 + multimodal”生成独立文档 ID，不需要删除旧索引。

#### 前提

- P1：`data/papers/acceptance/attention-is-all-you-need.pdf`；
- DeepSeek：`.env` 中 `DEEPSEEK_API_KEY` 已填写；
- 非法上传样本：`data/papers/acceptance/invalid-upload.pdf`，扩展名为 PDF，
  但内容不是 PDF，用于验证服务端文件头校验；
- 启动命令：`python -m src.web_app`；
- 浏览器访问：`http://127.0.0.1:8000`，同时打开开发者工具 Console。

#### 阶段一：启动、上传与索引

1. 启动服务，确认终端没有启动错误；
2. 打开首页，确认上传、文档选择和问答双栏完整显示；
3. 选择 P1，勾选“构建图片索引”，点击“上传并构建索引”；
4. 模型已缓存，不预设固定耗时；一直等待到页面显示索引成功，不要中途刷新；
5. 点击“刷新文档”，选择刚生成的 hash-multimodal 文档；
6. 确认页面显示页数、文本块、Figure、Table/Formula 等统计；
7. 保存截图 `web-01-upload-and-index.png`。

#### 阶段二：三种问答模式

使用问题 `What is the overall architecture of the Transformer?`：

1. dry-run：确认返回 Top-5 文本上下文、Figure 图注和图片路径；
2. local：确认返回抽取式回答、来源页码和 confidence；
3. llm：确认返回自然语言回答、confidence、来源页码和 Figure 图片；
4. 检查 Console 无红色脚本错误和 404；
5. 回答区与 Figure 无法清晰同屏时拆成两张：
   `web-02-answer-and-evidence_1.png` 保存回答、confidence 与来源，
   `web-02-answer-and-evidence_2.png` 保存 Figure 图片与图注。

#### 阶段三：持久化与非法输入

1. Ctrl+C 停止服务，再次运行 `python -m src.web_app`；
2. 刷新页面和文档列表，确认 Web 上传生成的索引仍存在；
3. 选择该文档并执行一次 local 或 dry-run，确认重启后问答可用；
4. 选择 `invalid-upload.pdf` 上传，确认页面显示“上传内容不是有效的 PDF 格式”；
5. 保存截图 `web-03-reload-or-validation.png`。优先截非法文件拒绝提示；
   若提示区域不够清楚，则截重启后的文档列表与成功问答。

截图保存到 `docs/experiment_results/screenshots/`，推荐文件名：

- `web-01-upload-and-index.png`：上传区与索引统计；
- `web-02-answer-and-evidence_1.png`：回答、来源和置信度；
- `web-02-answer-and-evidence_2.png`：Figure 图片与图注；
- `web-03-reload-or-validation.png`：重载成功或非法输入拒绝。

截图裁去无关桌面区域，但保留浏览器地址栏和关键结果区；不得出现 `.env`、
API Key、终端环境变量或其他个人敏感信息。完成截图后，在实验报告 W1--W9
表格中逐项将 `\todoresult` 改为 `\passmark` 或 `\failmark`，并用
`\includegraphics` 替换对应截图占位框。

### 结果目录

实验结果统一保存到：

```text
docs/experiment_results/
  index_build/
  dry_run/
  local/
  llm/
  screenshots/
```
