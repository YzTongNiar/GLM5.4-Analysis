# LoopSpec、LoopAhead 与 LoopFill 在 GLM-5.4 架构下的理论加速比分析

> **分析日期**：2026-12-02  
> **目标模型**：GLM-5.4（Loop Transformer，物理 78 层：Prelude 26 层 + Loop 28 层 × 2 + Coda 24 层，等效 106 层；~744B 总参 / ~40B 激活 MoE，MLA + DSA）  
> **对比论文**：
> - **LoopSpec**：*Pipelined Self-Speculative Decoding for Looped Transformers* ([arXiv:2609.17184v1](https://arxiv.org/html/2609.17184v1))
> - **LoopAhead**：*Speculating Ahead for Faster Decoding in Looped Language Models* ([arXiv:2610.21594v2](https://arxiv.org/abs/2610.21594))
> - **LoopFill**：*Pipelined Multi-Token Speculative Decoding for Looped Transformers* ([arXiv:2611.19649v1](https://huggingface.co/papers/2611.19649))

---

## 1. 执行摘要与核心结论

三篇论文针对 Looped Transformer（循环深度 Transformer）在自回归解码中的高串行延迟，提出了将“循环深度串行性”转化为“多 token 位置并行性”的流水线推测解码方案，在 Ouro ($R=4$) 和 Raven/Huginn ($R=32$) 等小规模稠密模型上取得了 **$3\times\text{–}7.8\times$** 的显著加速。

然而，将这三种方法直接迁移到 **GLM-5.4** 上时，架构约束发生了根本变化——**循环次数仅为 $R = 2$**，且拥有极其沉重的非循环头尾层（**Prelude 26 层 + Coda 24 层 = 50 层，占 106 等效层的 47.2%**），同时底层为 **744B/40B-active MoE**。核心理论结论如下：

1. **纯 Loop 流水线的 Amdahl 天花板被锁死在 $1.359\times$**：由于 Prelude 与 Coda 权重不共享，每个稳态流水线步仍须完整加载并执行 $26 + 28 + 24 = 78$ 层权重，最多仅节省 1 遍 Loop（28 层）。单步最多提交 1 个 token 的纯循环流水线，其理想加速比硬上限仅为 $106 / 78 = \mathbf{1.359\times}$（若计入 Pass 2 的 DSA 索引复用节能，上限进一步微降至 $\mathbf{1.323\times}$）。
2. **$d_2$ 中间深度机制全部退化**：三篇论文中依赖 $1 \le d_1 < d_2 < R$ 的核心设计——LoopSpec 的门控残差二次提议、LoopAhead 的跨深度反馈调度、LoopFill 的双浅层预测——在 $R=2$ 下均无整数解，全部退化为唯一浅层 $d_1 = 1$。
3. **只有“单步多 Token 并行”才能突破 $1.359\times$**：
   - **LoopSpec**：理想区间 **$1.05\times\text{–}1.29\times$**（上限 $1.359\times$，盈亏平衡点高达 $\alpha_1 = 64.1\%$）；叠加 744B MoE 批处理专家访存膨胀后，低 batch 实际仅 **$0.89\times\text{–}1.06\times$**（接近零收益或负加速），**不推荐**。
   - **LoopAhead**：通过轻量级 Lookahead Drafter (LAD) 一次前瞻 $K$ 个 token 打破单 token 限制。理想加速比在常规贪心工况下为 **$1.89\times$**（标准版）至 **$2.36\times$**（激进冲突扩展版），代码/数学工况可达 **$2.31\times\text{–}2.94\times$**（MoE 修正后约 **$1.30\times\text{–}2.03\times$**）。但需额外训练 LAD，且在 $R=2$ 下对比 GLM-5 原生非流水线 **MTP**（约 $2.0\times\text{–}2.6\times$）性价比偏低。
   - **LoopFill**：**完全免训练**，通过零延迟多 token 后缀树（Suffix Tree）+ 浅层 top-2 分支（部分弥补 $d_2$ 缺失）填充流水线空泡。理想加速比在通用/代码/RAG 场景达 **$1.73\times\text{–}3.09\times$**；针对 MoE 将草稿树预算从 $N=16$ 收紧至 $N \in [6, 8]$ 后，实际可达 **$1.24\times\text{–}2.21\times$**，与 GLM-5.4 主打的 Generalized Coding、代码编辑和 1M 长上下文 Agent 场景最为契合。

---

## 2. GLM-5.4 架构参数与论文基准模型对比

### 2.1 GLM-5.4 核心架构细节

根据 Z.ai 官方发布信息，GLM-5.4 基于 ~744B 总参数 / ~40B 激活参数的 GLM-5 MoE 基座（前 3 层 Dense + 后 75 层 MoE，每层 256 个路由专家选 top-8 + 1 个共享专家，采用 MLA + DSA 稀疏注意力）经继续训练改造而来：

- **Prelude ($\mathcal{P}$)**：第 1–26 层（$L_P = 26$，含 3 层 Dense + 23 层 MoE），每 token 执行 1 次，建立基础表征与全局上下文。
- **Loop / Recurrent Core ($\mathcal{B}$)**：第 27–54 层（$L_B = 28$，全 MoE），共享同一套权重顺序执行 **$R = 2$** 次。
  - **门控渐进更新（Gated Progressive Updates）**：采用 per-token、per-pass 门控控制每遍循环写回残差流的比例。Pass 1 保守构建基准表征，Pass 2 仅对高难度推理 token 施加较大幅度修正，防止激活爆炸与分布偏移。
  - **混合 KV Cache 与稀疏注意力索引复用**：Pass 2 复用 Pass 1 计算出的 DSA 稀疏注意力索引与全局 KV Cache，仅额外维护局部滑动窗口 KV Cache，避免显存翻倍与重复索引开销。
- **Coda ($\mathcal{C}$)**：第 55–78 层（$L_C = 24$，全 MoE，含最终 LM Head），每 token 执行 1 次，输出词表概率分布。

标准自回归（AR）解码单个 token 的等效层数为：

$$L_{\text{AR}} = L_P + R \cdot L_B + L_C = 26 + 2 \times 28 + 24 = 106$$

各部分占比：
- Prelude：$\rho_P = 26 / 106 = 24.53\%$
- Loop（2 遍合计）：$2\rho_B = 56 / 106 = 52.83\%$（单遍 $\rho_B = 26.42\%$）
- Coda：$\rho_C = 24 / 106 = 22.64\%$
- **非循环层合计（Prelude + Coda）**：$\rho_{PC} = 50 / 106 = \mathbf{47.17\%}$

### 2.2 与三篇论文基准模型的横向对比

| 模型 | 架构类型 | Prelude ($L_P$) | Loop ($L_B$) | 循环数 ($R$) | Coda ($L_C$) | 物理层 | 等效层 ($L_{\text{AR}}$) | 非循环占比 $\rho_{PC}$ | 单步流水线层数 | 单步 Amdahl 增益 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ouro-1.4B** | Dense | 0（仅 Emb） | 24 | 4 | 0（仅 Head） | 24 | 96 | 0.0% | 24 | $4.00\times$ |
| **Ouro-2.6B** | Dense | 0（仅 Emb） | 48 | 4 | 0（仅 Head） | 48 | 192 | 0.0% | 48 | $4.00\times$ |
| **Raven-Llama-3.2** | Dense | 4 | 6 | 32 | 4 | 14 | 200 | 4.0% | 14 ($d_1=1$) / 20 ($d_1=2$) | $14.29\times$ / $10.00\times$ |
| **GLM-5.4** | **744B MoE** | **26** | **28** | **2** | **24** | **78** | **106** | **47.2%** | **78** | **$1.359\times$** |

> 即使在 Raven-Llama-3.2 这种 $\rho_{PC}$ 仅 4.0% 的模型上，LoopSpec 论文 Table 1 也观察到理论循环加速 $\gamma = 14.60$ 落地后因 Prelude/Coda 开销跌至真实墙钟加速 $5.82\times$（衰减超 $2.5\times$）。在 $\rho_{PC} = 47.2\%$ 且 $R=2$ 的 GLM-5.4 上，这一效应被极致放大。

---

## 3. 三篇论文核心机制与在 $R=2$ 下的退化分析

### 3.1 LoopSpec (`arXiv:2609.17184v1`)

- **基本范式**：免训练自推测解码流水线。将模型抽象为 $\mathcal{P}, \mathcal{B}, \mathcal{C}$，选取提议深度 $1 \le d_1 < d_2 < R$（要求 $d_2, R$ 为 $d_1$ 的整数倍以便 CUDA Graph 对齐合批）。
- **核心创新**：
  1. **单提议流水线（Section 4.2）**：当父分支到达 $d_1$ 时，执行完整 $\mathcal{C}$ 读出 $q_1 = p_{d_1}$，采样草稿 $\tilde{x}^{(1)}$ 并立即经 $\mathcal{P}$ 生成子分支（depth 0），下一步与父分支合批进入 $\mathcal{B}$。稳态下每 $d_1$ 步提交 1 个 token。
  2. **门控残差二次提议与级联验证（Section 4.3）**：当父分支到达 $d_2$ 时，仅当门控条件 $p_{d_2}(\tilde{x}^{(1)}) < q_1(\tilde{x}^{(1)})$ 触发时，从残差分布 $q_2 = p_{d_2} \ominus p_{d_1}$ 采样备选草稿 $\tilde{x}^{(2)}$；在 $r=R$ 进行两级级联无损拒绝采样。Theorem 1 证明总重启率仅由 $\varepsilon_2 = \mathrm{TV}(p_{d_2}, p_R)$ 上界控制（带门控 $\le 2\varepsilon_2$），与 $d_1$ 无关；Theorem 2 基于幂律误差 $\phi(r) = \beta r^{-\alpha}$ 给出闭式最优 $(d_1^\star, d_2^\star)$。
- **原论文实测**：Ouro-2.6B ($R=4$, $(1,2)$) 贪心加速 $2.98\times\text{–}3.36\times$；Raven-TinyLlama ($R=32$, $(2,10)$) 最高达 **$6.83\times$**。
- **在 GLM-5.4 ($R=2$) 下的退化**：不存在满足 $1 \le d_1 < d_2 < 2$ 的整数 $d_2$，**残差二次提议与门控级联验证完全失效**，强制退化为单提议（$d_1=1, R=2$）。

### 3.2 LoopAhead (`arXiv:2610.21594v2`)

- **基本范式**：针对 LoopSpec 每次仅提议 1 个 token（理论循环加速受限于 $R/d_1$）的缺陷，引入**轻量级前瞻草稿器（LAD）**与**深层反馈调度**。
- **核心创新**：
  1. **Lightweight Lookahead Drafter (LAD)**：2 层因果 Transformer（隐藏维 512，8 头，约 11.1M–19.5M 参数，冻结主干单独训练）。输入过去 $w=64$ 个 $d_1$ 层 Coda 后隐状态 $\mathbf{H}_t^{(d_1)}$ 及原生锚点嵌入 $E(a_t)$，单次前向并行预测后续 $K$ 个未来 token（默认 Ouro $K=3$、Raven-Llama $K=2$），并与 $a_t$ 一起构成长度 $K+1$ 的草稿链进入候选树。
  2. **反馈引导调度（Feedback-Guided Scheduling）**：利用更深循环层（如 Ouro $d_2=2$，Raven $d_2=8$）的预测检查 LAD 分支冲突，动态挂起（保留 KV 与深度）或恢复冲突路径，受执行预算 $B_{\text{exe}}$ 与保护区 $d_{\text{guard}}$ 约束；Theorem 1 证明避免的无效推进量满足 $\mathbb{E}[W_{\text{avoid}}] \ge g\gamma(L - A_L)$。
  3. **递归扩展与级联提交**：每步 `SelectAnchor` 最多选取 1 个刚达 $d_1$ 且无子节点的节点触发新一次 LAD 扩展；到达 $r=R$ 时执行无损验证并沿命中路径同步骤级联提交多个 token。
- **原论文实测**：Ouro-2.6B 贪心 $4.37\times\text{–}5.21\times$（超越 LoopSpec 37%–79%）；Raven-TinyLlama 最高达 **$7.82\times$**。
- **在 GLM-5.4 ($R=2$) 下的退化**：跨深度中间反馈 $d_2$ 消失，但 $d_1=1$ 的原生预测仍可在 LAD token 进入 Pass 2 前提供 **1 步提前冲突检测与原生回退分支生成**。

### 3.3 LoopFill (`arXiv:2611.19649v1`)

- **基本范式**：**完全免训练**，将**数据驱动的多 token 后缀树检索**与**模型驱动的浅层循环预测**融合成单一统一草稿树 $\mathcal{D}$，消除循环流水线在序列维度的空泡。
- **核心创新**：
  1. **双源统一草稿树**：维护本地（当前 prompt + 已生成）和全局（历史请求）双后缀树（最长匹配 64 token，单次贪心扩展至多 $Q=4$ token，边权 $w(v) = \min\{1, c\,q(v)\}$）；当树中节点到达浅层 $d_j$ 时，经 $\mathcal{C}$ 读出 top-$k$（默认 $k=2$）候选并更新子边权，不在 top-$k$ 的旧后缀分支权重置 0。
  2. **Requery（二次后缀检索）**：对保留下来的浅层草稿节点立即再次查询后缀树，把后缀多 token 延续拼接到浅层预测之下，实现“模型预测 + 后缀补全”联动。
  3. **路径得分剪枝**：按根到节点连乘得分 $s(v) = s(\text{parent}(v))w(v)$ 保留 Top-$N$（默认 $N=16$）节点，保证连通子树；所有活跃节点跨深度合批推进 $\mathcal{B}$，在 $T$ 深度执行无损验证与同步骤连续提交。
- **原论文实测**：7 个基准均值，Ouro-2.6B 贪心 **$5.85\times$**（$\gamma = 6.97$，超 LoopAhead 40%），Huginn-3.5B 贪心 **$5.13\times$**（$\gamma = 7.45$，超 LoopAhead 25%）；SpecBench 上后缀草稿贡献 38%–43% 输出 token（RAG/摘要高达 50%–61%）。
- **在 GLM-5.4 ($T=2$) 下的退化**：$d_2$ 消失，仅保留 $d_1=1$；但 **$k=2$ 的 top-2 分支**显著提升浅层覆盖率，且零延迟后缀树与 Requery 机制完全不受 $T=2$ 削弱。

### 3.4 三种方法核心特性汇总

| 对比维度 | LoopSpec | LoopAhead | LoopFill |
| :--- | :--- | :--- | :--- |
| **是否需要训练** | 否 | 是（需按目标模型训练 LAD） | 否 |
| **草稿并行度** | 单 token / 步 | $K+1$ token / 步（神经前瞻） | 多 token 树（后缀 $Q$ + 浅层 top-$k$） |
| **$R=2$ 下受损组件** | 失去核心 $d_2$ 残差提议 | 失去跨层 $d_2$ 反馈调度 | 失去 $d_2$ 浅层（top-2 部分补偿） |
| **每步活跃批大小 ($M_B$)** | 极小（$M_B = 2$） | 中等（$M_B \approx 6\text{–}10$） | 较大（默认 $N=16 \Rightarrow M_B \le 17$，需下调） |
| **Coda 执行要求** | $d_1=1$ 与 $R=2$ 均需完整 24 层 Coda | $d_1=1$ 与 $R=2$ 均需完整 24 层 Coda | $d_1=1$ 与 $T=2$ 均需完整 24 层 Coda |
| **最适配工作负载** | 无（GLM-5.4 下收益极微） | 通用推理/数学（高 LAD 命中） | 通用编码、代码编辑、长上下文 RAG/Agent |

---

## 4. GLM-5.4 架构下的流水线建模与严格理论推导

### 4.1 流水线执行结构与统一主方程

在标准 AR 解码与 Loop 流水线解码中，每个稳态步的层执行拓扑如下：

```mermaid
flowchart LR
    subgraph AR["标准 AR 解码（每 token = 106 层）"]
        A1["Prelude (26层)"] --> A2["Loop Pass 1 (28层)"] --> A3["Loop Pass 2 (28层)"] --> A4["Coda (24层)"]
    end

    subgraph PIPE["GLM-5.4 稳态流水线步（每步 = 78 层，合批复用 Loop 权重）"]
        P1["Prelude (26层)<br/>新草稿入队 (depth 0)"] --> P2["Batched Loop (28层)<br/>旧块 Pass 2 (1→2) + 新块 Pass 1 (0→1)"] --> P3["Batched Coda (24层)<br/>旧块验证 (@2) + 新块浅层草稿 (@1)"]
    end
```

**关键物理事实**：
- 在同一张量并行（TP）组内，Prelude（26 层）、Loop（28 层）、Coda（24 层）的权重物理独立，无法通过算子并行节省 HBM 带宽。
- 稳态每步必跑一次 $\mathcal{P}$、一次合批 $\mathcal{B}$、一次合批 $\mathcal{C}$，理想单步层成本恒为：

$$T_{\text{step}}^{\text{ideal}} = L_P + L_B + L_C = 26 + 28 + 24 = 78$$

记每步平均提交的已验证 token 数为 $\tau$，单步相对于纯 78 层理想单 token 延迟的膨胀系数为 $\kappa_{\text{step}} \ge 1$（反映 MoE 多 token 联合激活专家访存增加、异构注意力核及额外草稿开销），则三种方法在 GLM-5.4 下的理论加速比统一为：

$$S_{\text{GLM-5.4}} = \frac{L_{\text{AR}}}{T_{\text{step}}^{\text{ideal}}} \cdot \frac{\tau}{\kappa_{\text{step}}} = \frac{106}{78} \cdot \frac{\tau}{\kappa_{\text{step}}} \approx 1.359 \cdot \frac{\tau}{\kappa_{\text{step}}}$$

---

### 4.2 LoopSpec 严格推导（$d_1 = 1, R = 2$）

![LoopSpec 在 GLM-5.4 下的流水线流程与加速比分析](../assets/glm5.4-loopspec-pipeline.png)

> 矢量源文件：[glm5.4-loopspec-pipeline.svg](../diagrams/glm5.4-loopspec-pipeline.svg) ｜ 离线交互式加速比分析：[glm5.4-loopspec-interactive.html](../assets/glm5.4-loopspec-interactive.html)

追踪任意连续两步的状态转移（设深度 1 草稿的接受率为 $\alpha_1 = 1 - \mathrm{TV}(p_1, p_2)$）：
- **Step $t$（验证步，耗时 78 层）**：$\mathcal{P}(\hat{x}_{t+1}) + \mathcal{B}(x_t:1\to 2,\ \hat{x}_{t+1}:0\to 1) + \mathcal{C}(x_t@2,\ \hat{x}_{t+1}@1)$。提交 1 个 token（命中则交 $\hat{x}_{t+1}$，未命中则交残差重采样真值 $x_{t+1}^*$）。
  - **若接受（概率 $\alpha_1$）**：$\hat{x}_{t+1}$ 已位于 $r=1$，Step $t+1$ 直接是下一次验证步（间隔 **1 步**）。
  - **若拒绝（概率 $1-\alpha_1$）**：丢弃所有投机后代，Step $t+1$ 必须执行空泡步 $\mathcal{P}(x_{t+1}^*) + \mathcal{B}(x_{t+1}^*:0\to 1) + \mathcal{C}(x_{t+1}^*@1)$（同样耗时 **78 层**，提交 **0 token**），直到 Step $t+2$ 才完成下一次提交（间隔 **2 步**）。

因此，平均每提交 1 个 token 需 $\mathbb{E}[C] = \alpha_1 \cdot 1 + (1-\alpha_1)\cdot 2 = 2 - \alpha_1$ 步，即 $\tau_{\text{LS}} = \frac{1}{2-\alpha_1}$：

$$S_{\text{LoopSpec}}^{\text{ideal}}(\alpha_1) = \frac{106}{78\,(2 - \alpha_1)} = \frac{1.359}{2 - \alpha_1}$$

- **绝对上限**（$\alpha_1 = 1$）：$S_{\text{LoopSpec}}^{\max} = \mathbf{1.359\times}$。
- **盈亏平衡点**（$S = 1.0\times$）：$2 - \alpha_1 = 106/78 \implies \alpha_1^{\text{BE}} = 50/78 = \mathbf{64.1\%}$。
- **极端退化**（$\alpha_1 = 0$）：每 token 需 156 层，$S = 106/156 = \mathbf{0.68\times}$（慢 32%）。
- **Coda-Bypass 变体评估**：若额外训练一个挂载在层 54 的零开销草稿头跳过 24 层 Coda，稳态接受步仍需跑 24 层 Coda 验证深度 2 的 token（仍为 78 层），仅空泡步从 78 层降至 $26+28=54$ 层：
  $$S_{\text{LS-bypass}}(\alpha_1) = \frac{106}{78 + 54(1 - \alpha_1)}$$
  上限依然锁死 **$1.359\times$**，盈亏平衡点降至 $48.1\%$，$\alpha_1=0.85$ 时仅从 $1.18\times$ 提升至 $1.23\times$。

---

### 4.3 LoopAhead 严格推导（$d_1 = 1, R = 2$, 前瞻长度 $K$）

![LoopAhead 在 GLM-5.4 下的流水线流程与加速比分析](../assets/glm5.4-loopahead-pipeline.png)

> 矢量源文件：[glm5.4-loopahead-pipeline.svg](../diagrams/glm5.4-loopahead-pipeline.svg) ｜ 离线交互式加速比分析：[glm5.4-loopahead-interactive.html](../assets/glm5.4-loopahead-interactive.html)

#### 1. 因果依赖与逐步轨迹验证

记节点 $v_i$ 表示输入 token $x_i$ 以预测 $x_{i+1}$。从满块验证出发验证 GLM-5.4 下的每一步因果性：
- **Step 0（冷启动/空泡）**：$v_0$ 经 $\mathcal{P} \to \mathcal{B}(0\to 1) \to \mathcal{C}(@1)$ 产出原生锚点 $a_1$，LAD 产出 $z_2, \dots, z_{K+1}$；全部 $K+1$ 个节点 $(v_1, \dots, v_{K+1})$ 合批跑 $\mathcal{P}$ 至 $r=0$。提交 **0 token**。
- **Step 1（单节点恢复）**：合批 $\mathcal{B}$ 推进 $v_0(1\to 2)$ 与 $v_1 \dots v_{K+1}(0\to 1)$；合批 $\mathcal{C}$ 验证 $v_0@2$ 提交 $x_1$（**1 token**），同时 $v_1 \dots v_{K+1}$ 均达 $r=1$，叶节点 $v_{K+1}@1$ 触发 LAD 生成下一块 $(v_{K+2}, \dots, v_{2K+2})$ 并合批跑 $\mathcal{P}$ 至 $r=0$。
- **Step 2（满块稳态验证）**：
  - 合批 $\mathcal{B}$：$v_1 \dots v_{K+1}$ 因果掩码并行推进 Pass 2 ($1\to 2$)；$v_{K+2} \dots v_{2K+2}$ 并行推进 Pass 1 ($0\to 1$)。
  - **GLM-5.4 混合 KV 因果性检查**：$v_1 \dots v_{K+1}$ 的 Pass 1 KV 与 DSA 索引已在 Step 1 计算完成，本步 Pass 2 滑动窗口 KV 通过因果掩码同步计算；$v_{K+2} \dots v_{2K+2}$ 的 Pass 1 依赖 $v_1 \dots v_{K+1}$ 的 Pass 1 KV（已在 Step 1 就绪），**无任何因果依赖冲突**。
  - 合批 $\mathcal{C}$：沿命中前缀级联提交 $1 + M_{\text{LAD}} \in \{1, \dots, K+1\}$ 个 token。

#### 2. 三态马尔可夫链 $(F, S, B)$ 精确求解

设 $d_1=1$ 原生准确率为 $\alpha_1$，LAD 第 $j$ 步条件接受率为 $\beta_j$（均匀记为 $\beta$），则满块期望接受的 LAD token 数为 $A_K = \sum_{j=1}^K \prod_{i=1}^j \beta_i$（均匀时 $A_K = \frac{\beta(1-\beta^K)}{1-\beta}$），全块 $K$ 个 LAD 均命中的概率为 $P_{\text{all}} = \prod_{j=1}^K \beta_j = \beta^K$。

定义每步开始时的系统状态：
- **状态 $F$（Full block，$K+1$ 节点在 $r=1$）**：本步平均提交 $1 + A_K$ 个 token。
  - 若 $K$ 个 LAD 全命中且叶节点新锚点命中（概率 $p_{FF} = P_{\text{all}}\alpha_1$）$\to$ 留在 $F$。
  - 若某 LAD 位置 $m+2$ 失配，但上一步 $v_{m+1}@1$ 检测到冲突并生成的原生回退节点 $u_{m+2}$ 命中真值（概率 $p_{FS} \approx (1 - P_{\text{all}})\alpha_1$）：
    - **标准 LoopAhead**（`SelectAnchor` 上一步仅在叶节点调了 1 次 LAD，未在 $u_{m+2}$ 调 LAD）$\to$ 转入状态 $S$；
    - **激进冲突扩展 LoopAhead**（冲突检测当步即对 $u_{m+2}$ 调 LAD）$\to$ 直接留在 $F$（$p_{FS}=0, p_{FF}=\alpha_1$）。
  - 若原生 $d_1=1$ 也未命中真值（概率 $p_{FB} \approx 1 - \alpha_1$）$\to$ 转入空泡状态 $B$。
- **状态 $S$（Single recovery node，1 节点在 $r=1$，其 $K+1$ 子块在 $r=0$）**：本步提交 1 token；以概率 $\alpha_1 \to F$，以概率 $1-\alpha_1 \to B$。
- **状态 $B$（Bubble restart）**：本步提交 0 token；以概率 $1 \to S$。

由平稳方程 $\pi_F = p_{FF}\pi_F + \alpha_1\pi_S$ 与 $\pi_B = (1-\alpha_1)(\pi_F + \pi_S)$，可精确解得：

1. **标准 LoopAhead（单叶节点 LAD）**：
   $$\pi_F : \pi_S : \pi_B = \alpha_1 : (1 - P_{\text{all}}\alpha_1) : (1-\alpha_1)\bigl(1 + (1-P_{\text{all}})\alpha_1\bigr)$$
   $$\tau_{\text{LA}}^{\text{std}} = \pi_F(1 + A_K) + \pi_S = \frac{1 + \alpha_1\bigl(1 + A_K - P_{\text{all}}\bigr)}{(2 - \alpha_1)\bigl(1 + (1 - P_{\text{all}})\alpha_1\bigr)}, \qquad S_{\text{LA}}^{\text{std}} = 1.359 \cdot \tau_{\text{LA}}^{\text{std}}$$

2. **激进冲突扩展 LoopAhead（冲突当步触发 LAD）**：
   $$\pi_F = \frac{\alpha_1}{2-\alpha_1}, \quad \pi_S = \pi_B = \frac{1-\alpha_1}{2-\alpha_1}$$
   $$\tau_{\text{LA}}^{\text{eager}} = \frac{1 + \alpha_1 A_K}{2 - \alpha_1}, \qquad S_{\text{LA}}^{\text{eager}} = 1.359 \cdot \tau_{\text{LA}}^{\text{eager}}$$

**边界一致性检验**：
- $K=0$（无 LAD，$A_0=0, P_{\text{all}}=1$）或 $\beta=0$（LAD 恒错，$A_K=0, P_{\text{all}}=0$）：两式均精确退化为 $\tau = \frac{1}{2-\alpha_1}$（即 LoopSpec）。
- $\alpha_1 = \beta = 1$（完美预测）：两式均精确达到 $\tau = K+1$，理想上限为 $1.359(K+1)$（$K=2$ 时 **$4.08\times$**，$K=3$ 时 **$5.44\times$**）。

---

### 4.4 LoopFill 严格推导（$T = 2, d_1 = 1, k = 2$）

![LoopFill 在 GLM-5.4 下的流水线流程与加速比分析](../assets/glm5.4-loopfill-pipeline.png)

> 矢量源文件：[glm5.4-loopfill-pipeline.svg](../diagrams/glm5.4-loopfill-pipeline.svg) ｜ 离线交互式加速比分析：[glm5.4-loopfill-interactive.html](../assets/glm5.4-loopfill-interactive.html)

按 LoopFill Section 4 的启动间隔分析，任意正确输出 token $o_i$ 相对 $o_{i-1}$ 的流水线启动延迟 $\delta_i$ 仅有三种互斥情形：
1. **后缀树命中（含 Requery，概率 $p_s$）**：$\delta = 0$ 步（与父节点同批入队、同批完成 Pass 1/2 并同步骤提交）。
2. **后缀未命中，但 $d_1=1$ top-2 浅层命中（条件概率 $\alpha$，联合概率 $(1-p_s)\alpha$）**：$\delta = d_1 = 1$ 步。
3. **后缀与浅层均未命中（概率 $(1-p_s)(1-\alpha)$）**：$\delta = T = 2$ 步。

期望每 token 步数为 $\Delta_{\text{LF}} = (1-p_s)[\alpha \cdot 1 + (1-\alpha)\cdot 2] = (1-p_s)(2-\alpha)$，即 $\tau_{\text{LF}} = \frac{1}{(1-p_s)(2-\alpha)}$：

$$S_{\text{LoopFill}}^{\text{ideal}}(p_s, \alpha) = \frac{106}{78\,(1 - p_s)(2 - \alpha)} = \frac{1.359}{(1 - p_s)(2 - \alpha)}$$

- **超越单 token 天花板（$1.359\times$）的充分必要条件**：
  $$\tau_{\text{LF}} > 1 \iff (1 - p_s)(2 - \alpha) < 1 \iff p_s > \frac{1 - \alpha}{2 - \alpha}$$
  由于采用 $k=2$ 分支，条件命中率 $\alpha$ 通常在 $85\%\text{–}92\%$，因此只需极低的后缀命中率 **$p_s > 7.4\%\text{–}13.0\%$** 即可超越 LoopSpec 理论上限。
- **单步扩展上限**：受默认单次后缀扩展上限 $Q=4$（加 1 个浅层 token 构成 5 token/步，对应 $p_s \to Q/(Q+1) = 0.80$）限制，稳态上限为 $5 \times 1.359 = \mathbf{6.79\times}$。

---

### 4.5 Pass 2 注意力节能修正（$\eta_2$ 敏感性）

GLM-5.4 的 Pass 2 复用 Pass 1 的 DSA 稀疏索引与全局 KV Cache。在 MoE 层中 FFN 权重访存约占 75%–85%，注意力占 15%–25%，故 Pass 2 单层相对耗时约为 $\eta_2 \in [0.85, 0.95]$。由于流水线每步需同时容纳 Pass 1（必须计算完整 DSA 索引）与 Pass 2，单步成本无法按 $\eta_2$ 缩减，反而是 AR 基线略微变快：

$$\frac{T_{\text{AR}}(\eta_2)}{T_{\text{step}}} = \frac{26 + 28(1 + \eta_2) + 24}{78} = \begin{cases} 1.359\times & (\eta_2 = 1.00) \\ 1.323\times & (\eta_2 = 0.90) \\ 1.305\times & (\eta_2 = 0.85) \end{cases}$$

即 Pass 2 越省电，Loop 流水线相对 AR 的单步红利越窄（约额外折损 2.6%–4.0%）。

---

## 5. GLM-5.4 工程约束深度修正

### 5.1 744B MoE 激活专家带宽膨胀模型 $\kappa(M)$

GLM-5.4 单层 MoE 的单 token 激活参数约 0.51B，其中 8 个路由专家约占 $f_{\text{exp}} \approx 0.55\text{–}0.60$（~0.29B），MLA/DSA + 共享专家等固定权重占 $f_{\text{fix}} \approx 0.40\text{–}0.45$（长上下文 KV 读取会提高 $f_{\text{fix}}$）。

在低并发访存受限（$B=1$）场景下，若单层合批 $M$ 个处于不同位置/深度的 token，独立路由下联合激活专家数为 $E_{\text{active}}(M) = 256\bigl[1 - (1 - 8/256)^M\bigr]$；即使考虑连续 token 与树兄弟节点存在 ~30%–40% 的路由重叠，单层访存耗时仍按如下规律显著膨胀：

$$\kappa_{\text{layer}}(M) = f_{\text{fix}} + f_{\text{exp}} \cdot \frac{\mathbb{E}[E_{\text{active}}^{\text{corr}}(M)]}{8}$$

结合各方法在 $\mathcal{P}$（含 3 层 Dense）、$\mathcal{B}$、$\mathcal{C}$ 的典型批大小，估算 $B=1$ 下的综合单步膨胀因子 $\kappa_{\text{step}}$：

| 方法 | 典型批大小 $(M_P, M_B, M_C)$ | 估算单步膨胀 $\kappa_{\text{step}}$ ($B=1$) | 主要带宽瓶颈 |
| :--- | :---: | :---: | :--- |
| **LoopSpec** | $(1, 2, 2)$ | **1.15–1.20**（取 1.17） | $\mathcal{B}, \mathcal{C}$ 变为 2 token 路由专家并集（有效步长 78 $\to$ ~91 层） |
| **LoopAhead ($K=3$)** | $(4, 8, 8)$ | **1.40–1.50**（取 1.45） | Pass 1 与 Pass 2 两个 $K+1$ 块合批使 $M_B \approx 8$ |
| **LoopFill（默认 $N=16$）** | $(\le 8, \le 17, \le 17)$ | **1.80–2.00**（取 1.85） | 树节点过多触发严重 MoE 专家访存爆炸 |
| **LoopFill（MoE 紧缩 $N=6\text{–}8$）** | $(\le 4, \le 8, \le 8)$ | **1.35–1.45**（取 1.40） | 牺牲少量长尾分支，换取显著带宽回落 |
| *参照：非流水线原生 MTP ($K=3$)* | $(4, 4, 4)$ | **1.20–1.30**（取 1.25） | 无需 Pass 1/Pass 2 双块合批，批大小仅为 LoopAhead 一半 |

### 5.2 并发度切换：Low-Batch vs. High-Batch

- **低并发（$B = 1\text{–}4$，延迟优先，如 Agent/Coding 单会话长思考）**：受 MoE 路由专家带宽膨胀制约，必须严格控制活跃投机节点数（$M_B \le 8$）。此时 LoopFill 默认 $N=16$ 会出现明显性能退化。
- **中高并发（$B \ge 16\text{–}32$，吞吐优先）**：多请求已使 256 个专家接近饱和，$\kappa_{\text{step}}$ 趋近于 1，但推理转向 **Compute-bound**。所有被拒绝草稿都会线性浪费矩阵算力（GEMM FLOPs），因此**高接受率、低浪费率**变得比单步最大并行度更重要。

### 5.3 异构 Attention Kernel 与混合 KV Cache 实现成本

在 GLM-5.4 中合批执行 Pass 1 与 Pass 2 节点，虽然 MoE FFN 权重可共享一次读取，但注意力子层存在天然异构性：
- Pass 1 token 需要执行 **DSA 索引计算 + 全局稀疏注意力 + 全局 KV 写入**；
- Pass 2 token 需要执行 **复用 Pass 1 DSA 索引 + 局部滑动窗口注意力 + 滑窗 KV 写入**，且采用不同的 per-pass 门控参数；
- Coda 层还需为深度 1（草稿）与深度 2（验证）维护独立 KV Cache。

这意味着必须在底层推理引擎（SGLang / vLLM）中定制 Pass 1/Pass 2 混合 Attention Kernel 与分深度 PagedAttention 调度，系统工程复杂度显著高于标准非流水线 MTP。

---

## 6. 全场景理论加速比量化对比表

下表以 GLM-5.4 标准 AR 解码（106 层 = $1.00\times$）为基准，给出不同方法在各类典型工况下的**理想理论加速比（$\kappa=1$）**与 **$B=1$ MoE 修正加速比**：

| 方法与配置 | 工况与核心参数 | 每步提交 $\tau$ | 理想加速比 ($\kappa=1$) | $B=1$ MoE 修正加速比 | 关键特征 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **LoopSpec** ($d_1=1$) | 低命中（困难推理/采样）$\alpha_1=0.70$ | 0.769 | $1.05\times$ | **$0.89\times$**（变慢） | 低于 64.1% 即低于 AR |
| **LoopSpec** ($d_1=1$) | 常规贪心 $\alpha_1=0.85$ | 0.870 | $1.18\times$ | **$1.01\times$** | MoE 下几乎零收益 |
| **LoopSpec** ($d_1=1$) | 高命中 $\alpha_1=0.90$ | 0.909 | $1.24\times$ | **$1.06\times$** | 绝对上限 $1.359\times$ |
| **LoopAhead（标准）** ($K=3$) | 采样/困难 $\alpha_1=0.75, \beta=0.50$ | 1.117 | $1.52\times$ | **$1.05\times$** | $\kappa \approx 1.45$ |
| **LoopAhead（标准）** ($K=3$) | 常规贪心 $\alpha_1=0.85, \beta=0.60$ | 1.391 | $1.89\times$ | **$1.30\times$** | 受 $F \to S$ 降档拖累 |
| **LoopAhead（标准）** ($K=3$) | 代码/数学 $\alpha_1=0.90, \beta=0.70$ | 1.697 | $2.31\times$ | **$1.59\times$** | 需单独训练 LAD |
| **LoopAhead（激进）** ($K=3$) | 常规贪心 $\alpha_1=0.85, \beta=0.60$ | 1.739 | $2.36\times$ | **$1.63\times$** | 冲突当步即时触发 LAD |
| **LoopAhead（激进）** ($K=3$) | 代码/数学 $\alpha_1=0.90, \beta=0.70$ | 2.163 | $2.94\times$ | **$2.03\times$** | $K=3$ 理论上限 $5.44\times$ |
| **LoopFill** ($d_1=1, k=2$) | 翻译/低重复 $p_s=0.15, \alpha=0.85$ | 1.023 | $1.39\times$ | $0.75\times$ ($N=16$) / **$0.99\times$** ($N\le 8$) | 低重复场景无后缀优势 |
| **LoopFill** ($d_1=1, k=2$) | 通用/数学 $p_s=0.30, \alpha=0.88$ | 1.276 | $1.73\times$ | $0.94\times$ ($N=16$) / **$1.24\times$** ($N\le 8$) | 免训练 |
| **LoopFill** ($d_1=1, k=2$) | 代码/Agent $p_s=0.45, \alpha=0.90$ | 1.653 | $2.25\times$ | $1.22\times$ ($N=16$) / **$1.61\times$** ($N\le 8$) | GLM-5.4 主战场 |
| **LoopFill** ($d_1=1, k=2$) | 代码编辑/RAG $p_s=0.60, \alpha=0.90$ | 2.273 | $3.09\times$ | $1.67\times$ ($N=16$) / **$2.21\times$** ($N\le 8$) | $Q=4$ 理论上限 $6.79\times$ |
| *参照：原生 MTP（非流水线）* | $K_{\text{MTP}}=3, \alpha_{\text{MTP}}=0.70\text{–}0.75$ | 2.53–2.73 | **$2.46\times\text{–}2.66\times$** | **$1.97\times\text{–}2.13\times$** | 109 层/轮，$M=4$ ($\kappa\approx 1.25$) |

---

## 7. 综合排序与 GLM-5.4 工程落地建议

### 7.1 三种方法综合评估排序

1. **第一名：LoopFill（需将树预算紧缩至 $N \in [6, 8]$）**
   - **优势**：完全免训练；后缀树与神经网络预测正交；在 GLM-5.4 核心场景（Generalized Coding、多轮代码修改、1M 长上下文 RAG）下后缀命中率高（$45\%\text{–}60\%$），可稳定实现 **$2.25\times\text{–}3.09\times$ 理想加速（MoE 修正 $1.6\times\text{–}2.2\times$）**；$k=2$ 浅层分支天然缓解了 $R=2$ 失去 $d_2$ 的痛点。
   - **注意事项**：切忌照搬原论文 $N=16$ 默认配置，必须针对 MoE 收缩 $N$，并在低重复场景（如纯翻译/自由创作）设置动态退回阈值。
2. **第二名：LoopAhead（仅在改造为“激进冲突扩展 + 复用 MTP 头”后具备竞争力）**
   - **瓶颈**：原版标准调度在 $R=2$ 下受 $F\to S$ 降档与 $M_B \approx 8$ 的 MoE 带宽惩罚双重挤压，实际增益（$1.30\times\text{–}1.59\times$）甚至不及更简单的非流水线原生 MTP（$1.97\times\text{–}2.13\times$）。
   - **改进方向**：不额外训练独立 LAD，而是复用 GLM-5 原生共享参数 MTP 模块挂载至层 54（跳过 24 层 Coda 减半 Coda 批大小）并启用冲突当步即时扩展，方能稳定突破 $2.0\times$ 实际加速。
3. **第三名：LoopSpec（不推荐用于 GLM-5.4）**
   - **瓶颈**：$R=2$ 使其核心创新 $d_2$ 残差二次提议完全失效，重型 Prelude/Coda 将天花板压至 $1.359\times$，叠加 MoE 批膨胀与异构 Pass 1/2 算子工程代价，投入产出比极低。

### 7.2 GLM-5.4 的帕累托最优推测解码架构建议

在 **$R = 2$ 且非循环层占 47.2%** 的架构下，“多 token 投机并行”的加速杠杆远大于“跨 Loop 深度重叠”（最多 $1.359\times$）。推荐分两阶段演进：

- **阶段一（最高性价比，立即可落盘）**：**非流水线“GLM-5 原生 MTP + LoopFill 后缀树”混合草稿树**。跳过复杂的异构 Pass 1/Pass 2 合批算子与分深度 KV 管理，直接在全深度（106 层）以紧凑批大小（$M \in [4, 8]$）验证 MTP + Suffix 统一草稿树，即可在 Coding/Agent 场景稳定获得 **$2.2\times\text{–}3.2\times$ 实际端到端加速**。
- **阶段二（极限低延迟优化）**：当单请求“Marathon Thinking”极限延迟成为核心瓶颈、且已完成 Pass 1/Pass 2 融合 MoE/DSA 算子开发后，再将上述 MTP + Suffix 统一草稿树接入 Loop 流水线（并令浅层草稿挂载于层 54 跳过 Coda），额外榨取最后 $\sim 1.15\times\text{–}1.25\times$ 的循环权重复用红利。

---

## 8. 参考文献

1. SangLyul Cho, Langqing Cui, Sehoon Kim, Dongsu Han, and Insu Han. *LoopSpec: Pipelined Self-Speculative Decoding for Looped Transformers*. arXiv:2609.17184v1, September 2026. https://arxiv.org/html/2609.17184v1
2. Zixuan Liu, Nan Xue, Rui Bao, Yuhang Xu, Xiaofeng Cao, Jiangchao Yao, and Zhiyong Chen. *LoopAhead: Speculating Ahead for Faster Decoding in Looped Language Models*. arXiv:2610.21594v2, October–December 2026. https://arxiv.org/abs/2610.21594
3. Siqi Zhu, Suozhi Huang, Yi Zhao, and Jiaxuan You. *LoopFill: Pipelined Multi-Token Speculative Decoding for Looped Transformers*. arXiv:2611.19649v1, November 2026. https://huggingface.co/papers/2611.19649
4. Z.ai (Zhipu AI). *GLM-5.4 Technical Release & Loop Transformer Architecture Blog*, November 2026.
