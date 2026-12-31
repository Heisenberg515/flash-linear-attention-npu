# CP 链路算子契约核对

本文记录「用现有 CP 三算子 + 二代前向子算子拼出 CP 前向链」所需的算子契约核对结论，作为编排层
（`fla_npu.ops.cp`）设计与实现的唯一依据。核对对象为各算子 `docs/api.md`、`README.md` 与
`torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py` 的公开入口。

## 1. 结论摘要

1. **全链路无需任何 layout 转置**：prepare / pre_process_fwd / chunk_fwd_h / chunk_fwd_o 的
   `q/k/v/w/u` 均为 BNSD `[B, H, T, D]`，gate 均为 `[B, HV, T]`。只有融合前向
   `chunk_gated_delta_rule_fwd` 的 `g/beta` 固定 BSN `[B, T, HV]`（ACLNN 内部转 BNS），
   因此仅在与融合前向做对照时才需要转置。
2. **`use_exp2=true` 是 CP 链的硬约束**：`pre_process_fwd` 的 `g` 语义固定为 base-2 的 chunk 内
   累积对数衰减，因此 prepare 必须 `use_exp2=True`；`chunk_fwd_o` 的 `useExp2=true` 与
   `stateVFirst=true` 只在 A5/A6 优化实现上支持，而优化实现要求 `outputLayout ∈ {BSND, TND}`。
3. **`state_v_first` 建议全程 false**：merge 写回的 `h`、chunk_fwd_h 的 `initial_state`、
   chunk_fwd_o 的 `h` 三处都受该 flag 影响，统一取 false（`[K, V]` 语义）可避免耦合。
4. **卡内多分区可行**：`pre_process_fwd` 的 `cu_seqlens` 是 host `list[int]`、允许子区间，
   `Nseq = len(cu_seqlens) - 1` 同时是并行度乘数，一次调用即可吃下 P 段。
5. **卡内各分区入口状态需要 P−1 次 merge**：`merge_fwd_bwd_kernel` 一次只写一块
   `h[HV, 128, 128]`，第 j 段用 `pre_or_post_num_ranks=j, rank=j`（`forward=true`）得到。
   **注意 `rank` 必须落在 `[0, S)` 内**（`S` 为 `ag_hm` 行数），因此 `ag_hm` 至少要有 `j + 1` 行
   （传 `hm[0:j+1]`），多出的行不会被读取。
6. **`chunk_fwd_o` 的 `v` 必须传 `chunk_fwd_h` 产出的 `v_new`，不能传原始 `v`**：实测传原始 `v`
   时与融合前向的相对误差接近 1.0，传 `v_new` 时逐元素完全一致（diff = 0）。
7. **基础反向合并可复用 merge**：`pre_process_bwd` 输出 `dhm[HV, K, V+K]`（`[..., 0:V] = E_r`、
   `[..., V:V+K] = P_r`），与 `merge` 的 `ag_hm`（前 128 列为 He、后 128 列为 M）布局一致，
   `forward=false` 即按逻辑时间逆序合并。**但 merge 的 GEMM 不转置 M**，因此反向必须使用
   `pre_process_bwd` 自产的 `P_r`，不能复用前向 `m`。
8. **固定规格**：CP 三算子要求 `K = V = 128`、`chunk_size = 64`、`B = 1`（varlen 打包）；
   prepare 与 chunk_fwd_o 允许 `V = 256`，但 CP 链只能取 `V = 128`。

## 2. 逐算子契约

| 环节 | 算子 | 关键输入 | 关键输出 | CP 链取值 |
| --- | --- | --- | --- | --- |
| 预处理 | `chunk_gated_delta_rule_fwd_prepare` | `q/k [B,HK,T,K]`、`v [B,HV,T,V]`、`g/beta [B,HV,T]`、`cu_seqlens` + `chunk_indices`（成对，`B=1`） | `g_cumsum [B,HV,T]` FP32、`w [B,HV,T,K]`、`u [B,HV,T,V]`、`A [B,HV,T,64]` | `use_exp2=True`（cumsum 乘 `RCP_LN2`） |
| 正向摘要 | `pre_process_fwd_kernel_merged` | `k [1,HK,T,K]`、`w [1,HV,T,K]`、`u [1,HV,T,V]`、`g [1,HV,T]`（base-2）、`cu_seqlens`（host list，允许子区间） | `hm [Nseq,HV,128,256]` FP32（`[:, 0:V] = h`、`[:, V:V+K] = m`，`m` 初值为 I） | `chunk_size=64`；`bg` / `v` 必须为 `None`（DPLR 不支持） |
| 合并 | `merge_fwd_bwd_kernel` | `ag_hm [S,HV,128,256]`、`h [HV,128,128]`（连续、inplace）；**`rank ∈ [0, S)`** | 写回 `h` | `forward=true`（前向）/ `false`（反向）；`state_v_first=False` |
| 状态递推 | `chunk_fwd_h` | `k/w/u` BNSD、`g [B,HV,T]`、`initial_state [N,HV,128,128]`、`cu_seqlens`（0 起、T 止、非递减）+ canonical `chunk_indices` | `h`（varlen `[1,total_chunks,HV,128,128]`）、`v_new`、`final_state [N,HV,128,128]` | `use_exp2=True`、`state_v_first=False` |
| 输出 | `chunk_fwd_o` | `q/k [B,HK,T,K]`、**`v_new [B,HV,T,V]`（来自 chunk_fwd_h）**、`h`、`g [B,HV,T]`、`cu_seqlens` + `chunk_indices`（成对） | `o`（由 `outputLayout` 决定） | `output_layout="BSND"`（A5 优化实现）、`use_exp2=True`、`state_v_first=False` |
| 反向摘要 | `pre_process_bwd_kernel_merged` | `q/k [B,Hk,T,K]`、`w [B,Hv,T,K]`（`w_wy`）、`d_o` / `dv [B,Hv,T,V]`（`dv_local`）、`g [B,Hv,T]`、`cu_seqlens`（单段） | `dhm [Hv,K,V+K]` FP32（`E_r` / `P_r`） | 单段一次调用；卡内 P 段需 P 次 |

## 3. CP 前向链调用序列（单卡、卡内 P 段）

```text
prepare(q, k, v, g, beta, cu_seqlens, chunk_indices, use_exp2=True)
    -> g_cumsum, w, u
pre_process_fwd(k, w, u, g=g_cumsum, cu_seqlens=[0, p1, ..., T])
    -> hm [P, HV, 128, 256]
for j in 1..P-1:
    merge(h_j, ag_hm=hm[0:j+1], pre_or_post_num_ranks=j, rank=j, forward=True)
    -> h_j            # 第 j 段的入口状态；ag_hm 需 >= j+1 行以满足 rank < S
h_0 = 外部 initial_state
chunk_fwd_h(k, w, u, g=g_cumsum, initial_state=[h_0 .. h_{P-1}],
            cu_seqlens, chunk_indices, use_exp2=True, state_v_first=False)
    -> h, v_new
chunk_fwd_o(q, k, v_new, h, g=g_cumsum, cu_seqlens, chunk_indices,
            output_layout="BSND", use_exp2=True, state_v_first=False)
    -> o
```

跨卡时把 `hm` all-gather 成 `ag_hm [S, HV, 128, 256]`，再按 rank 拓扑用 `merge` 折算边界状态。

## 4. 与既有假设的差异（修正项）

| 原假设 | 核对结论 |
| --- | --- |
| 需要 `g_cumsum` 的 BSN↔BNS 转置 | 不需要；只有融合前向吃 BSN |
| 需要为 `chunk_fwd_o` 准备 BSND 输入 | 不需要；输入恒为 BNSD，`outputLayout` 是属性 |
| `pre_process_bwd` 的 `cu_seqlens` 是 INT64 张量 | Python 入口用 `_host_ints` 转成 host int array，与正向一致 |
| 反向合并必须新增 `ChunkDeltaHBwdMerge` | 基础反向链可复用 `merge(forward=false)`；只有 Dual CP 的卡级 `(h, P)` 聚合需要新算子 |
| `chunk_fwd_o` 吃原始 `v` | 必须吃 `chunk_fwd_h` 的 `v_new`；传原始 `v` 时与融合前向相对误差接近 1.0 |
| `merge` 的 `rank` 可以等于 `S` | `rank` 必须 `< S`；卡内第 j 段需传 `ag_hm` 至少 `j + 1` 行 |

## 5. 已实测结论

数值与性能实测见 [`cp-m0-baseline.md`](cp-m0-baseline.md)。要点：

1. `merge` 前向/反向链式语义与参考实现**逐元素一致**（diff = 0）：`forward=true` 折叠行
   `[rank-N, rank-1]`，`forward=false` 从 `rank+N` 起逆序折叠 `[rank+1, rank+N]`，与
   `dH_start = P_r @ dH_end + E_r` 的反向链式一致。
2. 三段式（prepare + fwd_h + fwd_o）与融合单 mega-kernel **逐元素一致**（diff = 0），且
   端到端耗时基本相同（入场费约 −1%），即 CP 走三段式不损失融合红利。
3. CP 摘要开销随卡内分区数 P 增大而下降（并行度提升），见基线文档。

## 6. 已知限制

- CP 三算子固定 `K = V = 128`、`chunk_size = 64`、`B = 1`；`V = 256` 不支持 CP。
- DPLR（`bg` / `v`）不支持。
- `pre_process_bwd` 输出无 `Nseq` 维，一次只处理一段。
- `merge` 的 `h` 必须连续且为非私有 format；`ag_hm` 允许非连续。
