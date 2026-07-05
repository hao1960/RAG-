# RAG 问答系统 — 项目进度

> 本文件按时间倒序记录项目进展。每个 commit 关联到本文件相应章节。
> 详细设计见 `design.md`，学习路线见 `learning.md`。

---

## Week 1 — 环境搭建 + 文档预处理（阶段 0+1）

**目标**：跑通 PDF 按页提取 + 基础文本/版面切分

**计划交付**：
- [x] 项目初始化（git init, .gitignore, README）
- [x] 对齐完成的工作流（见 `plan.md`）
- [ ] Python 3.12 venv + 核心依赖
- [ ] `src/utils/config.py` 配置加载
- [ ] `src/ingest/pdf_parser.py` PDF 按页提取
- [ ] `src/ingest/layout_analyzer.py` 轻量版面切分
- [ ] 1 个示例论文 `data/papers/sample.pdf`
- [ ] `notebooks/00_quickstart.ipynb` 跑通

**当前状态**：对齐完成，开始写代码

---

## 后续周次

- Week 2：阶段 2 向量化与索引
- Week 3：阶段 3 混合检索与重排序
- Week 4：阶段 4 多模态生成 + 端到端联调
