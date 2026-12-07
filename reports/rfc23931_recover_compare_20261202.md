# RFC #23931 的 Recover 实现 vs 我们的 PR #5 —— 实现对比

> 对象：vllm-project/vllm-ascend **RFC #23931**（Hardware-Tile-Aligned Draft-Tree Speculative Decoding）及其中的 Recover 实现 **PR #23879**（`gdn_tree_verify` / `gdn_tree_commit` / `gdn_tree_conv1d`，PR 2/5，Draft，base=main，作者 aeytkn，2026-11-30）+ **PR #23877**（shapes/planner/accept，PR 1/5）。
>
> 对照物：我们的 **PR #5**（`tree261121-recover-ssm-record`，head `2a05bfc32` + 本日 direct-K/constexpr 工作区改动），跑在团队 `tree261121-rebase`（MegaTree #23324 staging）上。
>
> 日期：2026-12-02。证据来源：两份 PR 全量 diff（`/tmp/vllm_ascend_pr_23879.diff`、`/tmp/vllm_ascend_pr_23877.diff`）、RFC 正文、我们自己的 bench/e2e 记录。

---

## 0. 一句话总结

两边是**同一个核心思想的两条独立实现**——"GDN 树 verify 不物化每节点状态页，只写紧凑 record，accept 后按接受路径组合 commit"——但服务对象、树规模约束、walk 策略、图捕获纪律和证据口径完全不同。他们面向 **MTP Comb 树（≤16 token、深度 ≤6）+ A5 950DT**，operator 级提交、e2e 数字未出；我们面向 **DFlash2 MegaTree lattice（33 槽、平均深度 8.7）+ A2 910B**，已进生产 e2e 路径并有完整 served 数字。**他们有一个值得抄的点：walk 期间把 correction 留在片上 `corr_buf`（寄存器/UB 索引表），不读 replay GM。** 其余主要机制我们已各自走过更远的形态。

---

## 1. 总体定位

| 维度 | PR #23879（RFC 的 Recover） | 我们的 PR #5 |
| :--- | :--- | :--- |
| 目标分支 | `vllm-ascend` **main**（独立 operator suite，PR 4/5 才接线） | 团队 `tree261121-rebase`（MegaTree staging），已接生产 worker |
| 草稿来源 | 内置 MTP（K=5）Comb 树，`TreeCombMTPSpeculator`（PR 5/5 未发） | DFlash2 draft → MegaTree lattice（budget=32, candidate=64） |
| 树规模 | **T_MAX=16, D_MAX=6**（硬约束，写死在 `shapes.py`） | **S=33 槽/请求**（budget=32+1），平均深度 8.7、branch 节点 ~3.9/树（topodump 269 树实测） |
| 硬件 | A5 950DT 实测；声称共享 A2/A3/A5（`is_950()` 分支特化） | A2 910B（101/103 容器）实测；A5 未测 |
| 状态 | Draft、未接运行时（无 e2e） | 已含 FULL 图、e2e 矩阵、flag-off 逐位不变量 ×6 |
| 门控 | kernel 内重算 softplus/sigmoid（`_gate_decay`） | 直接消费宿主 `fused_gdn_gating` 的 g(FP32)/beta(BF16) |

## 2. 树表示与每步元数据

| | #23879 / #23877 | 我们 |
| :--- | :--- | :--- |
| parent | 每 token 请求相对父（扁平 `[T]`，`parent[i]<i`，DFS 序保证在**宿主 planner** 里） | `parent_slots [R,S]` 行局部槽位表（builder 每步刷新的图稳态 buffer） |
| 祖先链 | **宿主预计算** `anc [T,6]` + `depth [T]`（`ancestor_table` 纯 Python 循环），每步 H2D 拷贝 | **设备端** `_tree_visit_order_kernel` 单 launch 产 DFS 序 + branch 表（92µs，含动态 climb 上界） |
| 访问序 | 无重排：直接按 token 布局扫（靠 planner 保证链连续、`parent[i]==i-1` 快路径） | 主动 DFS 重排（slot 序迭代 159.6/步 → 44.3/步，−72%）+ last-walk 兄弟缓存 |
| 图稳定性 | `validate=False` + 预计算 anc/depth 传入，声称 ACL 图可捕获 | 四张树表 + order/branch 全部图稳态 buffer，seq 戳去重（10→1 launch/步），FULL 捕获实测 |

关键差异：**他们把拓扑工作放在宿主 planner（每步 CPU 算 anc/depth + H2D），我们把拓扑工作放在设备**（visit_order kernel + 共享 metadata 刷新）。他们的 T_MAX=16/D_MAX=6 让 anc 表只有 `[T,6]`，宿主算得动；我们的 33 槽深树如果走宿主 anc 表会更大且每步 H2D，走设备序是我们的选择。

## 3. Verify kernel：walk 策略逐项对比

两边数学同构：分支跳转 = 从 checkpoint 沿祖先链前向重组 `state = state·d + corr⊗k`。

| 机制         | #23879                                                                                                                                                  | 我们（最终形态）                                                                                                                              |
| :--------- | :------------------------------------------------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------ |
| 链连续快路径     | `parent[i]==i-1` → 寄存器 carry，零额外读                                                                                                                       | 同（`parent==prev_slot` continue）+ **last_walk 兄弟缓存**（连续兄弟共享父，付一次 walk）                                                                 |
| 分支重建       | **每次跳转都从 checkpoint 走全祖先链**：`for d in range(parent_depth+1)`，k_j 读原 K GM，decay_j **kernel 内 softplus+2×exp 重算**，corr_j 从 **`corr_buf [TMAX,BV]` 片上缓冲**取 | 三层：①FP32 分支点快照（cap 8）短路大部分 walk；②未命中走 forward walk（up-collect 链进 per-program scratch → down-apply，单活跃 tile）；③动态上界 `range(0,parent+1)` |
| record 读取  | walk 不读 replay GM——**correction 常驻 `[16,BV]` 片上表**，按 `tl.where(rows==j)` 行选                                                                             | walk 每祖先读 replay GM 的 correction/key/decay（key 已改直读原 BF16 K = direct-K）                                                               |
| key 来源     | 原始 K（GM）                                                                                                                                                | direct-K：同样直读原 BF16 K（本日合入，−2.2% real）                                                                                                |
| decay/beta | kernel 内 `_gate_decay`（softplus 阈值分支 + exp）+ `tl.sigmoid`                                                                                               | 宿主 fused 输出直传（我们 11-28 实测过 kernel 内重算 = 第二条舍入轨迹，acceptance 9.98 vs 10.02，已删）                                                          |
| record 写   | correction 每 tile 写，key/decay 只 `pid_v==0` 写                                                                                                            | 同款纪律（direct-K 后 key 也是单 tile 写）——**两边独立收敛到同一竞态解法**                                                                                    |
| 空行/null    | `state_idx <= null_block_id` → 写零输出返回                                                                                                                   | row_mask/tree_rows 表 + 死槽 masked                                                                                                      |
| 死尾槽        | `bos==eos` 早退；query_len 动态循环                                                                                                                            | 活跃前缀 `range(0, active)`（本日验证：部分行 −45.8%，满树中性）                                                                                         |
| tiling     | `RECOVERSSM_VALUE_TILE`（上游线性 kernel 的值），A5 大 tile 条件升级                                                                                                  | BV=64（fw64 单活跃 tile；BV=128 UB 墙已证死）                                                                                                   |

### 值得抄的点：`corr_buf`

他们的 branch 重建之所以敢"每次跳转全链走"，是因为祖先链上的 correction 在 `[TMAX=16, BV]` 的片上表里，行选用一次 `tl.where` 完成，**没有 replay GM 往返**。我们等价的信息在 replay GM 里，walk 每祖先付 3 次 GM load（corr/key/decay；direct-K 后剩 corr+decay 2 次）。

搬到我们这边的可行性：
- 尺寸：`[S=33, BV=64]` FP32 = 8.4KB/program，UB 192KB 预算内放得下（我们当前最大 tile 是 [64,128] state = 32KB）。
- 语义：DFS 序保证父先于子访问，`corr_buf[slot]` 在跳转读它之前已写——和我们的快照时序论证同构。
- 代价：每个节点一次 `[33,64]` 的 `tl.where` 行更新（~2K 元素选择）vs 省掉的 GM 读。
- 风险：我们快照已把 walk 大部分短路掉了，剩余 walk 短——**收益可能被快照机制吃剩无几**，且 `[S,BV]` 常驻会挤 UB（BV=64 下要重验编译墙）。值得一次微基准（bench_visit_order 形态，bs16 判定，记住 11-30 教训：bs=1 会高估）。

## 4. Commit kernel 对比

|            | #23879                                                                    | 我们                                                                                                        |
| :--------- | :------------------------------------------------------------------------ | :-------------------------------------------------------------------------------------------------------- |
| launch 组织  | **每 KV-cache group 一 launch**（Qwen3.8 48 GDN 层分 3 组 → 3 launch/步）         | **全 48 层单 launch**（int64 地址表选层：checkpoint/state-page/replay/root/row-mask），我们中间形态"每 group 一 launch"已走过并超越 |
| 接受路径索引     | `accepted_pos[b, step_idx]` 设备侧直接索引（配 PR1 的零宿主同步 accept）                  | `path_node_ids` + `accepted`（框架 accept 路径产出）+ accepted-cursor root 页 + ring dst 页                         |
| 边界状态       | `align_mode`：额外写一份 boundary checkpoint（对齐上游线性 RecoverSSM 的窗口语义）           | 不需要——ring 设计下 root=cursor-1 列每步自对齐（我们 dbg 日志 dst==expect 已取证）                                             |
| 循环上界       | `tl.minimum(commit_len, SPEC_QUERY_LEN)` 动态 + A5 `UNROLL_COMMIT` 静态展开可选   | 动态 `range(0, accepted)`（11-30 修复，>3× 收益那次）                                                                |
| A5 特化      | `BH=2` 分组头 tiling、`get_ub_size_bytes()` 驱动 BV 钳位、`enable_fp_fusion=False` | A2 目标；bitwise 对拍靠动态上界+访存纪律达成，未关 fp fusion                                                                 |
| bitwise 证据 | 与上游 `gdn_recoverssm_commit` 链上逐位                                          | 与旧逐层 kernel 48 层逐位（probe_commit_fused48）                                                                  |

方向一致、我们的 launch 粒度更激进；他们的 `align_mode`/A5 分组是上游线性语义和 A5 硬件的产物，对我们不适用。

## 5. 显存 / replay 布局

- **他们**：`replay_indices [B]` 把 replay 从**页索引**（随 paged KV 块数增长，48 层 ~8.4GB）解耦成**批索引**（~1.6GB，−81%）。这是 RFC 对 #19733（RecoverSSM 状态恢复）诉求的直接回应。
- **我们**：同样不是页索引——`gdn.py` 模块级 replay cache 按 `tree_recover_row_capacity`（请求数）一次开足、跨层共享、`[:rows]` 视图（bs30 OOM 修复时立的纪律）；bs16@HV24 几何全 48 层约 620MB，外加 FP32 快照池（跨层共享，按几何 keyed）。另外我们做了**状态页池收缩**（33 块 → 3 块环，KV 18,177→136,770 tokens，7.5×），他们 RFC 未涉及页池收缩。
- 结论：**"request-indexed record"这个核心显存主张两边等价**，我们的陈述应改为"与 #23879 同族的 request-indexed 布局 + 额外页池收缩"，避免上游讨论时被当成独有主张。

## 6. 证据与数字口径（不可直接横比）

|           | #23879                                                                                      | 我们                                                                                                                                               |
| :-------- | :------------------------------------------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------- |
| 正确性       | 与上游**线性** RecoverSSM 逐位（链上）、branch/Comb 用例对拍、ACL 图 parity `graph_diff=0`；CPU UT + 单卡 NPU 测试 | 与 **baseline 树 recurrent** 路径对拍；e2e acceptance 逐位不变量（`9.925717213114755` ×多次复现）、flag-off `10.340579710144928` ×6、精度带内                            |
| verify 开销 | 相对线性 RecoverSSM：48 层 delta **B=1 −0.05ms / B=8 +0.10 / B=16 +2.18ms**（A5、HV=48 几何）          | 相对 baseline 树 kernel：单 launch 1299µs vs 682µs（bs16、HV=24、生产拓扑，direct-K+constexpr 后）≈1.9×；e2e TPOT 44.66 vs 27.35ms（单请求），吞吐 +12.3%（bs16 长上下文并发红利） |
| e2e       | **无**（served 数字 "pending"，RFC 表格全是投影）                                                       | 完整矩阵：bs1 +1.1% / bs10 −4.5% / bs30 −0.6% / 长上下文 bs16 +12~15% 吞吐、16× 写流量缩减、页池 7.5×                                                                |

注意他们 B=16 树 verify 比线性 RecoverSSM 贵 +2.18ms/48L——**树开销在他们的几何上同样显著**，只是没有树 baseline 可比（main 上没有树路径）。两边数字跨芯片跨几何，**绝对值禁止横比**。

## 7. 上游共存 / 冲突风险

- #23879 base=main；我们的 PR #5 base=团队 `tree261121-rebase`（#23324 staging）。短期不冲突，但 #23324 合入 main 后**两套 GDN 树 verify/commit Triton kernel 会在 main 上相遇**：`ops/triton/gdn/gdn_tree_*.py` vs 我们的 `ops/triton/spec_decode/tree/recover_ssm.py`。
- RFC CC 列表里有 chenaoxuan（我们团队的 staging owner），说明对方知道团队路线。合并前大概率有一轮"哪套 kernel 成为 GDN 树路径基座"的讨论。
- 我们的手牌：生产 e2e 数字、FULL 图纪律、全层单 launch commit、快照/visit-order 设备化、页池收缩。他们的手牌：MTP Comb planner + tile 对齐预算、A5 特化、设备侧零同步 accept、conv1d 树 kernel（配 KV/attention 侧的 PR3）。互补性其实强于重叠。

## 8. 行动项

1. ~~**微基准 `corr_buf`**~~ **算术证死（2026-12-02 晚复核）**：生产拓扑快照命中 4.88/jump·树、jump ~5/树 → **~96% 分支跳转已被快照零迭代短路**（`collect_bound = where(snap_hit, 0, parent+1)`）。corr_buf 优化的是 walk 期 replay 读——walk 在我们生产里已基本不存在，只剩 cap=8 溢出的 <4% miss。他们需要 corr_buf 是因为**没有快照机制**、每次跳转全链走。不抄。
2. **预计算 decay 同样算术证死**：2 个 v-tile 冗余 `tl.exp` ≈ 6.3K 次/launch，量级 <5µs，不值得引入跨 launch 依赖。
3. PR body / RFC 措辞：replay 布局主张改为"request-indexed（与 #23879 同族）+ 状态页池收缩（独有）"。
4. 若团队后续上 A5：#23879 的 `is_950` 分组 commit tiling、`get_ub_size_bytes` 驱动的 BV 钳位是现成参考。
5. 不抄：kernel 内 softplus/sigmoid（我们证过舍入轨迹代价）、每-group commit（我们已单 launch）、align_mode（ring 不需要）。
6. 关注 #23877 的设备侧零同步 accept——若我们未来要消 accept 后的宿主往返，那是现成形态。
7. 我们剩余的真实差距（real 1295 vs chain 1246µs ≈ +50µs）= 快照 tile 读 + 分支 bookkeeping，是机制固有代价；更大的一层（chain 1246 vs baseline 682µs）只能靠"上游 DFS-packed Q/V 消间接 gather"这类结构性改动（后续独立 PR）。
