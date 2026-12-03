# Looped Transformer 解码方法分析

本仓库整理 **LoopSpec、LoopAhead、LoopFill** 三种面向 Looped Transformer 的解码加速方法，并收录对应原始论文、中文分析报告和方法对比图。

报告重点回答三个问题：

1. 为什么 Looped Transformer 的自回归解码延迟较高？
2. 三种方法分别如何产生草稿、调度候选并复用计算？
3. 它们为什么能够保持完整深度模型的输出或输出分布？

## 阅读入口

**[中文分析报告：Looped Transformer 投机解码方法分析](reports/looped-transformer-decoding-analysis.md)**

**[GLM-5.4 理论加速比分析：LoopSpec、LoopAhead 与 LoopFill](reports/glm5.4-theoretical-speedup-analysis.md)**：结合 GLM-5.4 架构（Loop=2、Prelude 26 层 / Loop 28 层×2 / Coda 24 层及 744B MoE 特性）推导三种方法的理论加速比、Amdahl 上限与工程落地方案。

GLM-5.4 流水线加速比流程图（参考 LoopSpec 论文 Fig. 1–3 风格，按物理层数等比绘制）：

- **LoopSpec**：[高清图 PNG](assets/glm5.4-loopspec-pipeline.png) ｜ [矢量图 SVG](diagrams/glm5.4-loopspec-pipeline.svg) ｜ [交互式分析 HTML](assets/glm5.4-loopspec-interactive.html)
- **LoopAhead**：[高清图 PNG](assets/glm5.4-loopahead-pipeline.png) ｜ [矢量图 SVG](diagrams/glm5.4-loopahead-pipeline.svg) ｜ [交互式分析 HTML](assets/glm5.4-loopahead-interactive.html)
- **LoopFill**：[高清图 PNG](assets/glm5.4-loopfill-pipeline.png) ｜ [矢量图 SVG](diagrams/glm5.4-loopfill-pipeline.svg) ｜ [交互式分析 HTML](assets/glm5.4-loopfill-interactive.html)

**[LoopSpec 实验洞察：接受长度、投机步数与停止条件](reports/loopspec-code-insights.md)**：按固定版本源码解释 `accept_len` 公式、逐 cycle 提交、分支复用及 EOS/预算停止，并区分等效长度与实测加速。

**[单页洞察 PPT：LoopFill 投机推理流程](reports/loopfill-speculative-decoding.html)**

LoopFill 单篇导读：

- [Markdown 导读](reports/loopfill-reading-guide.md)：按问题、方法、理论、实验和局限逐层阅读。
- [交互式 HTML 导读](assets/loopfill-interactive-guide.html)：下载后用浏览器打开，支持流水线逐拍演示、双草稿树切换、理论计算和实验对比。

建议按以下顺序阅读：

1. 背景与统一问题框架；
2. LoopSpec：浅层原生预测、双提案与级联验证；
3. LoopAhead：学习型 LAD 多 Token 草稿与中层反馈调度；
4. LoopFill：后缀树与浅层预测组成的双草稿源；
5. 三种方法的流程实例、横向对比及代价分析。

## 仓库结构

```text
GLM5.4-Analysis/
├── README.md
├── reports/
│   ├── looped-transformer-decoding-analysis.md
│   ├── glm5.4-theoretical-speedup-analysis.md
│   ├── loopfill-reading-guide.md
│   └── loopfill-speculative-decoding.html
├── papers/
│   ├── 2609.17184v1_LoopSpec.pdf
│   ├── 2610.21594v1_LoopAhead.pdf
│   └── 2611.19649v1_LoopFill.pdf
├── assets/
│   ├── loop-decoding-comparison.png
│   ├── loop-decoding-comparison.html
│   ├── loopfill-interactive-guide.html
│   ├── loopfill-speculative-decoding.png
│   ├── glm5.4-loopspec-pipeline.png
│   ├── glm5.4-loopspec-interactive.html
│   ├── glm5.4-loopahead-pipeline.png
│   ├── glm5.4-loopahead-interactive.html
│   ├── glm5.4-loopfill-pipeline.png
│   └── glm5.4-loopfill-interactive.html
├── apps/
│   └── loopfill-guide/（交互导读源码）
└── diagrams/
    ├── loop-decoding-comparison.json
    ├── loopfill-speculative-decoding.json
    ├── loopfill-speculative-decoding.svg
    ├── loopfill-speculative-decoding.drawio
    ├── glm5.4-loopspec-pipeline.svg
    ├── glm5.4-loopahead-pipeline.svg
    └── glm5.4-loopfill-pipeline.svg
```

- `papers/`：原始论文，仅用于学习与研究，版权归原作者及出版方所有。
- `reports/`：中文分析报告与自包含 HTML 洞察页。
- `assets/`：方法对比图、页面预览图及交互式 HTML。
- `diagrams/`：对比图与 LoopFill 结构图的可编辑源文件、SVG 和 draw.io。

## 核心结论

| 方法 | 草稿机制 | 是否训练 | 候选控制 |
|---|---|---|---|
| LoopSpec | 目标模型自身的浅层原生预测 | 否 | 更深的第二提案、门控与级联验证 |
| LoopAhead | 学习型 LAD，根据浅层上下文和 Anchor 多 Token 起草 | 是 | 中层冲突反馈、暂停／恢复、执行预算 |
| LoopFill | 后缀树检索＋浅层预测 | 否 | 统一路径评分、Top-N 节点预算 |

三者的共同原则是：**草稿决定提前计算什么，完整深度模型决定最终输出什么。**
