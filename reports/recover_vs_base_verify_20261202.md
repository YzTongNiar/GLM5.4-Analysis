# Verify 过程对比：RecoverSSM（我们）vs Baseline 树路径（2026-12-02）

> 对象：
> - **RecoverSSM**：`vllm_ascend/ops/triton/spec_decode/tree/recover_ssm.py`（PR #5 head `ed623d317`：record/replay + 分支点快照 + DFS 访问序 + direct-K + 活跃前缀 + 全层单 launch commit）
> - **Baseline**：`vllm_ascend/ops/gdn_tree_triton.py:92` `recurrent_gated_delta_rule_tree_kernel`（团队 MegaTree 树路径默认实现，全物化）
>
> 环境：Qwen3.8-27B，A2 910B（101 NPU8/9），bs16 = 50×5k 长上下文 / bs1/10/30 = GSM8K；TP2、FULL 图。所有 kernel 级数字同卡同设备。

---

## 0. 一句话

两个 kernel 做同一件事——对 33 槽 draft 树逐节点跑 GDN 递推、给每个节点产出 output——分歧在**每个节点留下什么**：baseline 每个节点写一整页 [V,K] state（全物化，跳转 = 读一次父页）；RecoverSSM 每个节点只写 257 个标量 record（省显存/省写带宽），跳转用分支点快照重建 state（多付计算与 bookkeeping）。**这是一次刻意的设计交换：HBM 写带宽 ↔ 计算与控制开销**，两边的胜负由运行 regime 决定。

## 1. Baseline verify 全流程（全物化）

```
每 program (请求, 头, v-tile), BV=64, 单活跃 [64,128] tile:
  root ← init state 页（每步 host 侧算 root_init）
  按槽位序扫 33 节点:
    ├─ 链延续: 寄存器 carry
    └─ 跳转（换父/换分支）: 直接读父节点的 state 页（一次 [64,128] BF16 load）
  递推: state = state·decay + corr⊗k;  output = state·q
  每节点: 把递推后的 state 整页写进自己的槽位页（33 页全写，含将被拒绝的分支）
无 commit：verify 写完页即"已提交"，下一步 root 直接从 (accepted-1) 列读。
无额外 kernel：没有 visit_order、没有 commit launch、没有 replay 缓存。
```

特征：**零重建、零 bookkeeping，但每节点一整页写**——被拒绝分支的页是纯浪费（baseline 白写：bs1 ~0.79GiB/步，bs30 ~23GiB/步，48 层合计）。

## 2. RecoverSSM verify 全流程（record + 快照）

```
每步前置（设备侧）:
  visit_order launch（~1 次/步）: parent 表 → DFS 访问序 + 分支表（child_count≥2 → rank, cap 8）

每 program (请求, 头, v-tile), BV=64 前向 walk 单活跃 tile:
  root ← checkpoint 环页（cursor-1 列）
  按活跃前缀 range(0, active) 扫:
    ├─ 链延续: 寄存器 carry（同 baseline）
    ├─ 兄弟: last-walk 缓存复用（baseline 无此优化，也无此需求）
    └─ 跳转: 查分支表
        ├─ 快照命中（~96%）: 零迭代，一次 [64,128] FP32 load 取回分支点 state
        └─ 溢出（<4%）: scratch 链前向重放 record（corr 来自 replay GM，K 直读原 BF16）
  递推（与 baseline 同式）+ output
  每节点写: correction[V] + key[K]（单 tile）+ decay[1] = 257 标量（FP32 record）
  分支点首访: 额外写一次 FP32 快照（均值 3.9/树，~99MB/launch ≈ 4.8GB/步@bs16）
accept 后: commit launch ×1（全 48 层）沿接受路径组合 record → 写 1 个 dst 环页/请求
```

## 3. 逐项对比

| 维度        | Baseline                              | RecoverSSM                                       |
| :-------- | :------------------------------------ | :----------------------------------------------- |
| 跳转取 state | 读父页（一次 BF16 load）                     | 快照零迭代（96%）/ walk 重建（<4%）                         |
| 每节点写      | **整页 [24,128,128] state（~1.5MiB）×33** | **257 标量 record（24.7KB）+ 3.9 快照**                |
| 每步写流量     | 全部节点页（含拒绝分支白写）                        | ~1/16；快照 4.8GB/步@bs16                            |
| commit    | 不需要（verify 即提交）                       | 1 launch/步（全层折叠，~114µs）                          |
| 额外 kernel | 无                                     | visit_order ~1 次/步（~0.2ms）                       |
| 每节点固定成本   | 低（无 record 编排）                        | 高（parent/order 查询、record 写、分支 bookkeeping）       |
| tile 形态   | BV=64 单活跃                             | BV=64 单活跃（fw64 后同构）                              |
| 门控        | 宿主 fused g/beta                       | 同（直传，无 in-kernel softplus）                       |
| 状态页池      | 33 块/请求                               | **3 块环/请求 → KV 预算 18,183→136,770 tokens（7.5×）**  |
| 数值轨迹      | 每跳转重读 BF16 页（舍入在页边界）                  | walk 边界显式 `to(BF16).to(FP32)` 对齐同款舍入；record FP32 |

## 4. 数值轨迹与 acceptance

两边刻意对齐了舍入边界（walk/快照边界 cast 到 checkpoint dtype 再回 FP32），所以节点 logits 走同一条 state-page 轨迹。残余差 = record FP32 组合 vs 每步整页 BF16 量化的固有差。实测 acceptance **不降反略升**：

| 场景 | baseline | RecoverSSM |
|---|---:|---:|
| bs1 GSM8K 100p | 10.0232 | **10.1068** |
| bs30 GSM8K 100p | 10.026 | **10.083** |
| bs16 长上下文 50p | 9.9170 | **9.9257**（所有优化臂逐位一致） |
| 精度 | 80/100, 38/50 | 81-83/100, 38/50（带内或更好） |

## 5. Kernel 级数字（同卡、健康 regime、bs16 生产拓扑）

|                 |  baseline |                                                         RecoverSSM（real 拓扑） |       比值 |
| --------------- | --------: | --------------------------------------------------------------------------: | -------: |
| verify 单 launch | **682µs** |                                                          1295µs（纯链底 1246µs） | **1.9×** |
| 差额构成            |         — | real−chain ≈ +50µs（快照读+bookkeeping）；chain−baseline ≈ 564µs = record 固定每节点成本 |          |

结构定性：baseline **带宽受限**（写一切、算最少），RecoverSSM **计算/控制受限**（写 1/16、每节点多付编排）。564µs 的纯链差距只能靠上游 DFS-packed Q/V（消间接 gather）这类结构性改动再收，verify kernel 侧已收完。

## 6. e2e 数字矩阵（胜负随 regime 翻转）

| 场景 | 指标 | baseline | RecoverSSM | 差 |
|---|---|---:|---:|---:|
| bs1 GSM8K（延迟 regime） | TPOT | 5.09ms | 5.14ms | **+1.1%**（多付的计算藏在延迟空隙） |
| bs1 长上下文 5k | TPOT | 5.41ms | 5.34ms | **−1.3%**（写带宽红利开始兑现） |
| bs10 GSM8K | 吞吐 | 451.6 | 431.5 | −4.5%（机制税饱和区） |
| bs30 GSM8K | 吞吐 | 522.3 | 519.2 | −0.6%（fw64 后近打平） |
| **bs16 长上下文（甜点区）** | 吞吐 | 254.4 | **285.9–289.5** | **+12.3~13.8%** |
| 同上 | wall | 75.9s | **66.7–67.6s** | −11~12% |
| 同上 | 单请求 TPOT | 27.3ms | 44.7ms | +63%（见下） |

bs16 长上下文的口径说明：单请求 TPOT 更贵（每步 verify 1.9× + commit/order），但 RecoverSSM 的 KV/页池余量把有效并发从 ~8 抬到 16（KV 占用 ≤30% vs baseline 93%），**总吞吐靠并发红利净赢 ~12%**。机制收益的兑现条件 = 写带宽压力 × KV 容量敏感度，两者都随上下文长度和并发上升。

## 7. 显存与容量对比

| | baseline | RecoverSSM |
|---|---|---|
| 状态页/请求 | 33 块（每槽一页，~4MB/槽含 padding） | 3 块环（root/dst/备用） |
| 每步写 | 33 页/请求/层 | 1 dst 页 + 3.9 快照/树 + records（1/16 总量） |
| KV 预算（bs1 配置） | 18,183 tokens/worker | **136,770（7.5×）** |
| 长上下文 bs16 KV 占用 | ~93%（并发被压到 ~8） | ≤30%（并发 16 全跑满） |
| 额外固定开销 | — | replay cache（~13MB/层）+ 快照池（12.6MB/行，跨层共享）+ scratch |

## 8. 结论

- **Baseline 赢在**：kernel 简单、零额外 launch、每节点最便宜——短上下文 + 低并发（bs≤10）下全面占优或打平。
- **RecoverSSM 赢在**：写流量 1/16、状态池 1/11（KV 7.5×）——长上下文 + 中并发（bs16 实测 +12% 吞吐）是甜点区；显存受限场景（baseline 起不来、RecoverSSM 跑通且 KV 富余）是独有卖点。
- 交叉点已在上下文轴实证：bs1 短上下文 +1.1% → bs1 长上下文 −1.3% → bs16 长上下文 +12%。
- 剩余的结构性差距（verify 1.9× 的纯链部分）不在这条路上收——留给上游 DFS-packed Q/V。
