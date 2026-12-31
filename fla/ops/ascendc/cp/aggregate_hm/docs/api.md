# AggregateHm API

把**同一条序列**的若干分区摘要 `(He | M)` 复合成卡级 `(h_card, M_card)`。语义对齐 FlashQLA 的
`aggregate_card_state`，是 Dual CP（跨卡 + 卡内同时开）两级聚合的卡级那一级。

```text
forward :  h ← M_p @ h + He_p ,  M ← M_p @ M      p = 0 .. S-1
backward:  h ← P_p @ h + E_p  ,  M ← P_p @ M      p = S-1 .. 0
```

初值都是 `h = 0`、`M = I`。`ag_hm` 每个 head 的物理行是 `[128, 256]`：前 128 列是 `He`（反向
模式下是 `E`），后 128 列是 `M`（反向模式下是 `P`）。内部累加器固定 FP32。

与 `MergeFwdBwdKernel` 的区别：本算子**一次吃掉全部 `S` 行**（不靠 `rank` / `N` 选窗口）、
**同时产出 `h` 与 `M` 两块**，且两块输出都是新分配的张量（不做原地写）。

## 签名

```python
aggregate_hm(ag_hm, *, forward=True) -> (h_card, m_card)
```

```cpp
aclnnStatus aclnnAggregateHmGetWorkspaceSize(
    const aclTensor *agHm,
    bool forward,
    const aclTensor *hCardOut,
    const aclTensor *mCardOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);
```

## 输入

| 名称 | dtype | shape | 语义 |
| --- | --- | --- | --- |
| `ag_hm` | FP32 / BF16 | `[S, HV, 128, 256]` | 每行一个分区的 `(He | M)`；`S` 行必须属于**同一条序列** |

`ag_hm` 可以不连续，host 会先收成连续再读。storage/view format 必须是非私有格式（ND、NCHW、NCL、
NHWC 这类连续排布），NZ 等私有格式在入口直接拒绝。

## 属性

| 名称 | 类型 | 默认 | 含义 |
| --- | --- | --- | --- |
| `forward` | bool | true | true：按 `p = 0 .. S-1` 折叠（正向状态）；false：按 `p = S-1 .. 0` 逆序折叠（`pre_process_bwd` 的 `(E, P)` 摘要） |

## 输出

| 名称 | dtype | shape | 语义 |
| --- | --- | --- | --- |
| `h_card` | 与 `ag_hm` 相同 | `[HV, 128, 128]` | 折叠后的卡级状态（`h` / 反向的 `E_card`） |
| `m_card` | 与 `ag_hm` 相同 | `[HV, 128, 128]` | 折叠后的转移累加器（`M_card` / 反向的 `P_card`） |

两块输出由算子侧新分配，必须连续；kernel 直接写入，不读旧值。

## 数学语义

正向（初值 `h = 0`、`M = I`）：

```text
p = 0     : h = He_0            , M = M_0            # 首步是纯拷贝
p = 1..S-1: h = M_p @ h + He_p  , M = M_p @ M
```

反向把 `p` 的遍历方向反过来，`(He, M)` 换成 `pre_process_bwd` 的 `(E, P)`，数学形式不变。

`M_p` 全零的行等价于 FlashQLA 的 `fallback_mask=False`（decay-aware 截断行，丢弃此前累积的
状态），因此本算子**不需要额外的 mask 输入**：`h = 0 @ h + He_p = He_p`、`M = 0 @ M = 0`。

## 边界与错误行为

| 条件 | 行为 |
| --- | --- |
| `S < 1` 或 `S > 1024`、`HV < 1` 或 `HV > 256` | host 拒绝（`ACLNN_ERR_PARAM_INVALID`） |
| `K != 128` 或 `V+K != 256` | host 拒绝 |
| `ag_hm` 不是 rank-4 | host 拒绝 |
| 输出不是 `[HV, 128, 128]`、不连续、dtype 与 `ag_hm` 不一致 | host 拒绝 |
| `ag_hm` / 输出是私有 format（NZ 等） | 入口拒绝 |
| 任一必传指针为空 | `ACLNN_ERR_PARAM_NULLPTR` |

## 支持范围

`S ∈ [1, 1024]`，`HV ∈ [1, 256]`，`K = V = 128`。SoC：**仅 `ascend950`**（kernel 是 Mode-4
Mix 1 AIC : 2 AIV + L0C→UB Fixpipe，本树没有 A2/A3 对应实现；OpDef 只登记 `ascend950`）。

## 性能目标

目标是**替代编排层的组合实现**（`merge` 折叠 `S-1` 行 + 一次 matmul 收尾 + `S-1` 次链式
matmul，共 `S+1` 次 kernel 启动）。组合实现在 `S=4` 时约占 Dual CP 预处理耗时的 21%–23%，
本算子把 `S+1` 次启动压成 1 次。绝对耗时与最终收益以 `README.md` 的实测为准。
