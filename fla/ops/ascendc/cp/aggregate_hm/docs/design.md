# AggregateHm 设计

方案设计规则版本：V2

公开接口、shape、属性和支持范围以 [api.md](api.md) 为准。本文只记录计算怎么拆、数据放在哪、
两趟为什么能共用同一条链。

## 1. 目标与核心观察

一次调用把一条序列的 `S` 行 `(He | M)` 复合成卡级 `(h_card, M_card)`，两条递推同时成立：

```text
h ← M_p @ h + He_p        （仿射状态）
M ← M_p @ M               （转移累加器）
```

关键观察：**两条递推的 GEMM 完全相同**（都是 `M_p @ 累加器`），只有三处不同：

| | 累加器初值 | 每步是否加 `He_p` | 落哪个输出 |
| --- | --- | --- | --- |
| 第一趟（`h`） | 第 0 行的 `He`（前 128 列） | 是 | `h_card` |
| 第二趟（`M`） | 第 0 行的 `M`（后 128 列） | 否 | `m_card` |

`M_p` 序列两趟完全一致。因此本算子就是**同一条 merge 链跑两趟**，第二趟只是把种子换成 `M`、
去掉 `Add`、换一个输出地址——Cube 侧**完全不变**（它只做 `M_p @ 累加器`，不关心累加器是 `h`
还是 `M`），只有 Vector 侧按 `pass` 分支。

## 2. 计算图与 Stage 划分

按 R01（每个 Stage 类型单一）与 merge 的既有排布，本算子沿用 `1 AIC : 2 AIV` 的 Mode-4 Mix：

| Stage | 引擎 | 内容 | 入口 ready | 出口 ready |
| --- | --- | --- | --- | --- |
| `V0` | Vector | 读种子（`He` 或 `M`）到 `fp32Buf`，落 scratch bank0；读 `M_1` 落 scratch bank1 | `ag_hm` 在 GM | `VC`（per-head） |
| `C1` | Cube | `L0C = M_p @ 累加器`，K 归约按 64 分块，A0/A1 两个 M tile | `VC` + scratch bank0/1 | `M_FIX` |
| `C2` | Cube | L0C → 配对 AIV 的 `fp32Buf`（Fixpipe，ROW_MAJOR 到 UB） | `M_FIX` + `CUbFree` | `CV0` / `CV1` |
| `V3` | Vector | 等 `CV0`/`CV1`；第一趟 `Add(fp32Buf, fp32Buf, He_p)`，第二趟什么都不做 | `CV0` / `CV1` + `hmmBuf` | `V_MTE3` |
| `V4` | Vector | 落 scratch bank0（末步直接落 `h_card` / `m_card`）；预取 `M_{p+1}` 落另一个 M bank | `V_MTE3` | `VC`（下一步）、`CUbFree` |

约束：

1. 每个 Stage 只含一种计算引擎；Cube 不消费本 Stage 新输出（`V3` 的 `Add` 在 `C2` 之后）。
2. `M` 必须先于 `Fixpipe` 驻留 L1（等 `MTE2_MTE1` 再 Fixpipe），否则 MTE2 与 FIX 竞争。
3. `fp32Buf` 是每个 AIV 唯一的一块 C 槽：Vector 必须在自己的 `MTE3` 排空之后才置 `CUbFree`，
   Cube 在每次 Fixpipe 前等它。
4. 两趟之间靠 `Process(pass)` 各自收尾（`PipeBarrier<PIPE_ALL>` + 事件对配平）衔接，不引入
   跨趟的额外握手。

## 3. 资源与空间分配

| 空间 | 布局 | 容量（`HV` 头） |
| --- | --- | --- |
| GM scratch | `[3, HV, 128, 128]` FP32：bank0 = 累加器，bank1/2 = `M_p` ping-pong | `3 × HV × 64 KiB` |
| L1 | 每 stage 256 KiB：`B`（累加器）64 KiB @0、`A0` 32 KiB @128 KiB、`A1` 32 KiB @192 KiB | 2 stage = 512 KiB |
| L0A/L0B | `[64,64]` / `[64,128]` FP32，双槽 | 32 KiB / 64 KiB |
| L0C | 两块 `[64,128]` FP32 | 2 × 32 KiB（按 128 KiB 槽对齐） |
| AIV UB | `fp32Buf` 64 KiB + `hmmBuf` 64 KiB + `bf16Buf` 64 KiB | 192 KiB |

`fp32Buf` 同时承担「Cube 的 C 落点」和「Vector 的累加器」两个角色：第一趟它是 `h`、第二趟它是
`M`，因此两趟之间不需要额外清零或搬运——第二趟的 `V0` 直接把 `M_0` 写进同一块 bank0。

## 4. 分核

工作项是 `(序列, head)`：本算子一次只处理一条序列，所以 `Nbase = 1`、`Nwork = HV`。按 R20 取
`blockDim = min(AIC 数, ceil(HV / CG))`（`CG = 1`，因为 `h`/`M` 两条链都跨行串行、head 之间
完全独立），用 `CoreTaskRange` 做 grid-stride 分发；`usedAic` 同时保证每个 Mix core 管的 head 数
不超过 UB 的 C 槽约束（`minAicForUb = ceil(HV/4)`）。

`HV` 与 AIC/AIV 的映射：每个 AIC 带两个 AIV，head 按 `h & 1` 分给 AIV0/AIV1，`CV`/`VC`/`CUbFree`
三条 flag 链按 `(h & 1) * 16` 偏移，因此两个 AIV 的握手互不干扰。

## 5. 两趟的顺序为什么不能合并

把两趟合成一趟（一次 GEMM 算 `[h | M]` 的 256 列）会要求 L0C 放 `[128, 256]` FP32（128 KiB），
占满整个 L0C、失去双槽流水；而两趟方案复用 merge 已验证的 `[64, 128]` 双槽结构与同一套 flag
协议。代价是 `M_p` 被读两遍（每遍 `S-1` 次 64 KiB 的 GM→L1），换来的是**零新增同步语义**。
在 `S ≤ 8` 的 CP 场景下这个取舍是划算的；若将来 `S` 显著变大，可再评估配对列的合并 GEMM。

## 6. 与 merge 的差异清单

| 项 | MergeFwdBwdKernel | AggregateHm |
| --- | --- | --- |
| 行选择 | `rank` / `N` 选 `[rank-N, rank-1]` | 全部 `S` 行，`forward` 只决定方向 |
| 输出 | 一块 inplace `h` | 两块新张量 `h_card` / `m_card` |
| 累加器 | 只有 `h` | `h` 与 `M` 各一趟 |
| tiling | `S/Hv/K/V/rank/N/forward/usedAic/sysWs/stateVFirst` | `S/Hv/K/V/forward/usedAic/sysWs` |
| SoC | A2 / A3 / A5 | 仅 A5 |
