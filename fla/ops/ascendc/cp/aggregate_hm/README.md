# AggregateHm

[设计文档](docs/design.md) | [API 文档](docs/api.md)

## 功能

`AggregateHm` 把 CP 路径上**同一条序列**的若干分区摘要 `(He | M)` 复合成卡级
`(h_card, M_card)`，是 Dual CP（跨卡 + 卡内同时开）两级聚合的卡级那一级，语义对齐 FlashQLA 的
`aggregate_card_state`。它消费 `pre_process_fwd_kernel_merged`（正向）或
`pre_process_bwd_kernel_merged`（反向）产出的摘要行，**不负责跨 rank 通信**。

稳定 Python 入口为：

```python
from fla_npu.ops.ascendc import npu_aggregate_hm

h_card, m_card = npu_aggregate_hm(ag_hm, forward=True)
```

该入口经 Stable-ABI 适配层调用 `aclnnAggregateHm`。两块输出由适配层新分配，算子不做原地写。

## 与 MergeFwdBwdKernel 的分工

| | MergeFwdBwdKernel | AggregateHm |
| --- | --- | --- |
| 用途 | 折算「某一段的入口状态」：按 `rank` / `N` 选一个行窗口 | 折算「整条序列的卡级 `(h, M)`」：吃全部 `S` 行 |
| 输出 | 一块 inplace `h` | 两块新张量 `h_card` / `m_card` |
| 典型调用 | 卡内逐分区入口状态、跨卡边界折算 | Dual CP 的 Stage B（卡级聚合） |

两者可以同时存在：Dual CP 的 Stage D/E 仍然用 `merge` 折算入口状态，Stage B 改用本算子。

## 支持的场景

- `S ∈ [1, 1024]`，`HV ∈ [1, 256]`，`K = V = 128`，`ag_hm` 为 FP32 或 BF16。
- `forward=True`（正向状态折叠）与 `forward=False`（反向 `(E, P)` 摘要逆序折叠）。
- `M_p` 全零的行按 decay-aware 截断行处理（丢弃此前状态），无需额外 mask。

## 不支持（本版显式拦截）

- **A2 / A3**：OpDef 只登记 `ascend950`；kernel 是 Mode-4 Mix + L0C→UB Fixpipe，本树没有 A2/A3
  对应实现。
- `K != 128` 或 `V+K != 256`；`S` 或 `HV` 越界；`ag_hm` 非 rank-4。
- 输出非 `[HV, 128, 128]`、不连续、dtype 与 `ag_hm` 不一致。
- 私有 format（NZ 等）。

## 已知限制

- 一次只处理**一条序列**的 `S` 行；多条序列需要多次调用（Dual CP 只需要末个/首个本地序列，
  因此一次调用足够）。
- 内部累加器固定 FP32，不提供链精度开关。
- 两趟各读一遍 `M_p`，`S` 很大时 GM→L1 流量翻倍（见设计文档 §5）。

## 验收记录

单卡 Ascend950PR / a5 档 wheel：

| 类别 | 手段 | 结果 |
| --- | --- | --- |
| 精度 | ATK `-scope=accuracy`（200 例：`S ∈ {1,2,3,4,8}` × `HV ∈ {1,2,3,4,8}` × FP32/BF16 × `forward`） | **200/200 Pass** |
| 确定性 | ATK `-scope=determinism`（6 例） | **6/6 Pass** |
| 性能 | ATK `-scope=performance`（4 例） | 完成，无失败 |
| 独立标杆 | 与 CPU FP64 递推逐元素比对（`S ∈ {1,2,4,8}` × `HV ∈ {1,4,8}` × 两个方向，FP32） | 最大相对误差 **7.86e-07**（FP32 机器精度量级） |
| 与组合实现一致性 | 同进程 A/B（`fused=True` vs `fused=False`） | **逐位一致**（max\|diff\| = 0） |

融合算子相对组合实现的加速（同进程 A/B，warmup 10 + 40 次取中位数）：

| `S` | `HV=4` | `HV=8` | `HV=32` |
| --- | --- | --- | --- |
| 2 | 1.53× | 1.52× | 1.37× |
| 4 | 1.06× | 1.14× | 1.33× |
| 8 | 0.97× | 1.05× | 1.24× |

收益集中在 CP 实际使用的 `S ≤ 4` 区间（`S=2` 时 1.5×）；`S=8` 时「两趟各读一遍 `M_p`」的代价与
组合实现的批量 matmul 打平（见设计文档 §5）。Dual CP 的卡内分区数通常为 2–4，因此默认走融合算子。

**mssanitizer 未执行**：内存检测需要 `--sanitizer` 重新编包，本轮编的是普通包，列为后续项。
