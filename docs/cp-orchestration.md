# CP 编排层接口契约与 M1 实测

本文是 `fla_npu.ops.cp` 编排层的接口契约（唯一事实来源）与当前阶段实测结论。
算子层契约见 [`cp-chain-contract.md`](cp-chain-contract.md)，M0 基线见
[`cp-m0-baseline.md`](cp-m0-baseline.md)。

## 1. 定位与边界

编排层只做**机制**，不做策略：

- 不创建进程组、不持有 group 生命周期（`process_group` 由调用方传入，跨卡阶段才需要）；
- 不做 padding、不重排 token、不持有跨 step 的 state；
- 不替调用方决定是否开 CP（后续里程碑提供 `decide` 建议，最终决定权在调用方）。

当前阶段（M1）只覆盖**卡内 CP**：把本地打包窗口切成 P 段当作 P 条 varlen 序列，
全程无跨卡通信。

## 2. 公开接口

### 2.1 细粒度机制层

| 接口 | 签名 | 语义 |
| --- | --- | --- |
| `prepare_hm` | `(k, w, u, g=None, *, gk=None, cu_seqlens, chunk_size=64)` | 调 `pre_process_fwd`，返回 `hm [Nseq, HV, K, V+K]` FP32（`h̃ = hm[..., :V]`、`M = hm[..., V:]`，`M` 初值为单位阵） |
| `merge_states` | `(ag_hm, num_ranks, rank, *, forward=True, state_v_first=False, out=None)` | 调 `merge_fwd_bwd_kernel`，返回写入后的 `h [HV, K, V]`；`rank` 必须 `< S`（`S` 为 `ag_hm` 行数） |
| `correct_intra` | `(hm, *, initial_state=None)` | 由各分区摘要折算 per-partition 入口状态 `[P, HV, K, V]` FP32 |
| `canonical_chunk_indices` | `(cu_seqlens, chunk_size=64)` | 生成 canonical sequence-major chunk 索引 `[seq_id, local_chunk_id]` |
| `chunk_end_decay` | `(g, bos, eos, chunk_size=64)` | 分区内每个 chunk 末 token 的 chunk-local 累积对数衰减 `[HV, n_chunks]` |
| `warmup_chunks` | `(g, cu_seqlens, *, chunk_size=64, threshold=-10.0, max_chunks=None)` | 每个分区需保留的 warmup chunk 数（取各 head 最大值，保守） |

### 2.2 高层便捷层

| 接口 | 签名 | 语义 |
| --- | --- | --- |
| `build_cp_context` | `(cu_seqlens, num_v_heads, *, num_partitions=1, chunk_size=64) -> CPContext` | 卡内切段（chunk 对齐），返回上下文；`num_partitions <= 1` 时不切段且 `used_cp=False` |
| `cp_preprocess_fwd` | `(cp_context, k, w, u, g=None, *, gk=None, initial_state=None, decay_threshold=None, max_warmup_chunks=None, warmup_chunks=None) -> (initial_states, cache, used_cp)` | 一次产出 per-partition 入口状态；`cache["hm"]` 供反向复用，`cache["warmup_chunks"]` 记录实际保留的 chunk 数 |

### 2.3 `CPContext` 字段

| 字段 | 语义 |
| --- | --- |
| `cu_seqlens` | 本地打包窗口的原始分段 `[0, ..., T]` |
| `intra_cu_seqlens` | 卡内切段后的分段，供 `pre_process_fwd` 与主算子共用 |
| `num_v_heads` | value head 数 `HV` |
| `num_partitions` | 切段后的分区总数 |
| `seq_map_r2c` | 每个原始序列对应的分区区间 `[start, end)` |
| `ht_mask` | 该分区是否为其所属序列的最后一个分区（正向不需要它的摘要） |
| `chunk_size` | chunk 长度，CP 三算子固定 64 |
| `used_cp` | 是否实际切段 |

## 3. 数学语义

分区 `j` 的入口状态满足 `S_j = M_{j-1} @ S_{j-1} + h̃_{j-1}`，`S_0` 为外部初始状态。

`merge` 的链式折叠是 `h ← He_0; h ← M_i @ h + He_i`，无法直接吃外部 `S_0`。编排层的做法是
**把 `S_0` 吸收进第 0 行的 `h̃`**（`h̃_0 += M_0 @ S_0`），此后 `merge` 折叠第 `0..j-1` 行即得
`S_j`，不需要新算子。该就地修改会消耗 `hm`（需要原始摘要时先 clone）。

切段边界按 chunk 对齐，因此 `fwd_prepare` 产出的 `w / u / g_cumsum` 对 P 段视图仍然有效，
无需按分区重算。

## 4. 边界与错误行为

- `cu_seqlens` 必须从 0 开始、单调不减；`num_v_heads` 必须为正；`chunk_size` 必须为 64，
  否则 `build_cp_context` 抛 `ValueError`。
- 实际分区数不超过该序列的 chunk 数；空序列仍占一个分区位以保持索引对齐。
- `merge_states` 的 `out` 必须连续且为非私有 format（由算子校验）。
- CP 三算子固定 `K = V = 128`、`B = 1` varlen 打包，不支持 DPLR。

## 5. M1 实测（单卡 Ascend950PR，warmup 5 + 20 次取中位数）

对照「不切段」三段式链路与「卡内 P 段」CP 链路（整链含 CP 摘要）：

| shape | 外部初始状态 | baseline (P=1) | P=2 | P=4 | max diff / rel |
| --- | --- | --- | --- | --- | --- |
| T=4096, HV=8 | 无 | 0.302 ms | 0.391 ms (+29.2%) | 0.354 ms (+17.2%) | 0.000122 / 0.0011 |
| T=4096, HV=8 | 有 | 0.315 ms | 0.422 ms (+34.0%) | 0.382 ms (+21.3%) | 0.000122 / 0.0011 |
| T=8192, HV=8 | 无 | 0.531 ms | 0.716 ms (+34.9%) | 0.598 ms (+12.6%) | 0.000122 / 0.0010 |
| T=8192, HV=8 | 有 | 0.536 ms | 0.748 ms (+39.6%) | 0.629 ms (+17.4%) | 0.000122 / 0.0010 |

结论：

1. **正确性通过**：CP 链路与不切段链路在 BF16 容差内一致（rel ≈ 0.1%），含非零外部
   `initial_state`（验证了 `h̃_0 += M_0 @ S_0` 的吸收做法）。
2. **净性能当前为负**：切段让主链（`fwd_h` + `fwd_o`）显著变快（结合 M0 摘要耗时反推，
   T=8192/P=4 主链约 0.18 ms vs 不切段 0.53 ms），但 CP 摘要开销（`pre_process_fwd` +
   `merge`，约 0.25–0.41 ms）吃掉了收益。
3. 因此 CP 必须由决策层按预测净收益开启（Auto CP 的 `margin`），且**降低摘要开销是后续
   里程碑的主要价值来源**（decay-aware 截断、Dual CP 分层校正）。

## 6. decay-aware 截断（M2）

### 6.1 做法

分区只保留最后 `K` 个 chunk 的窗口，截断行 `M` 置 0（丢弃窗口起点之前的状态贡献）；
段尾分区（`ht_mask`）不计算摘要。`K` 由 `warmup_chunks` 按衰减阈值给出：取最小的 `K`，
使「最后 K 个 chunk 的 chunk 末累积对数衰减之和」低于阈值（base-2），并对所有 head 取最大值。

`pre_process_fwd` 的 `cu_seqlens` 必须**连续铺满**窗口——实测带空隙的分段会算错（第二段与
独立调用相比 rel ≈ 1.26），而截断窗口之间必然有空隙。因此截断模式把各分区保留的尾部窗口
**拼接成连续张量后一次调用**，只复制保留部分；逐分区单独调用会因每次约 0.15–0.2 ms 的固定
开销而更慢。

截断窗口起点必须 chunk 对齐（`eos − K·chunk`），否则与主链的 chunk 划分不一致。

### 6.2 实测（单卡 Ascend950PR，P=4，warmup 5 + 20 次取中位数）

分阶段耗时（T=8192, HV=8, 快衰减）：

| 阶段 | 耗时 |
| --- | --- |
| `prepare_hm` 全历史 | 0.376 ms |
| `prepare_hm` 截断（压缩窗口） | 0.179 ms |
| `warmup_chunks`（host 侧算 K） | 0.195 ms |
| `correct_intra`（merge 链） | 0.116 ms |

端到端（整链含 CP 摘要，相对不切段基线）：

| shape / 衰减 | full | static K=2 | static K=3 | static K=8 | adaptive −10 |
| --- | --- | --- | --- | --- | --- |
| T=8192 快衰减 | +11.4% (rel 0.0010) | +3.3% (0.0040) | **+2.7% (0.0020)** | +3.4% (0.0010) | +56.4% (0.0020) |
| T=8192 慢衰减 | +10.6% (rel 0.0046) | +2.7% (0.2691) | +3.8% (0.1609) | +3.1% (0.0155) | +57.9% (0.0046) |
| T=4096 快衰减 | +14.9% (rel 0.0011) | +54.5% (0.0043) | +54.0% (0.0022) | +62.6% (0.0011) | +150.5% (0.0022) |
| T=4096 慢衰减 | +17.2% (rel 0.0052) | +51.7% (0.3038) | +49.7% (0.3093) | +50.4% (0.0181) | +98.2% (0.0052) |

### 6.3 结论

1. **截断本身有效**：摘要算子从 0.376 ms 降到 0.179 ms（2.1×），端到端在 T=8192 快衰减下
   从 +11.4% 降到 +2.7%。
2. **host 侧自适应不可用**：`warmup_chunks` 需要一次 D2H 同步（0.195 ms），正好吃掉截断收益
   （端到端 +56%）。因此 `cp_preprocess_fwd` 提供显式 `warmup_chunks` 入参，调用方可传静态 K
   或自行在 CPU 侧给出，零同步。
3. **收益窗口窄**：只在「大 T + 快衰减」为正；T=4096 下压缩与拼接开销超过截断收益
   （+50%），慢衰减下截断会显著破坏精度（rel 0.11–0.30），必须退回全历史。
4. **要拿到自适应收益必须把 K 计算下沉到 kernel**（`pre_process_fwd` 增加 per-head
   `num_warmup_chunks`），既消除同步又能按 head 取 K（比现在的保守 max-over-heads 更省）。
5. 决策层（M4）必须同时考虑 T、分区数、衰减区间与是否具备静态 K，不能只看并行度。

## 7. 未决问题

- 跨卡（inter-card）拓扑、`all_gather` 与边界校正（M3）。
- 卡边界强制全历史规则（`force_inter_boundaries`）随 M3 一起落地。
- 是否开 CP 的决策器与标定系数（M4），需纳入 M2 的收益窗口约束。
- Dual CP 的卡级 `(h, M)` 聚合算子（M5）。
- 反向链路与前向缓存复用（M6）；截断模式下段尾分区摘要缺失，反向需要另行处理。
- `pre_process_fwd` 的 per-head `num_warmup_chunks`（D2）：消除 host 同步并按 head 取 K。
- 契约要求：`build_cp_context` 必须在 aclgraph capture 之外调用（决策结果缓存在 context）。
