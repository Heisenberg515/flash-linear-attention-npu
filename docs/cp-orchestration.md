# CP 编排层接口契约与实测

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
| `correct_intra` | `(hm, *, initial_state=None, seq_map_r2c=None)` | 由各分区摘要折算 per-partition 入口状态 `[P, HV, K, V]` FP32；`seq_map_r2c` 给定时按原始序列分段折算（`initial_state` 为 per-序列 `[R, HV, K, V]`） |
| `aggregate_hm` | `(hm_rows [P, HV, K, V+K], *, reverse=False) -> (h_card, M_card)` | 把同一条序列的各分区摘要复合成卡级 `(h_card [HV,K,V], M_card [HV,K,K])`；`reverse=True` 用于反向 `(E, P)` 摘要，见 §15.2 / §16.1 |
| `prepare_dhm` | `(q, k, w, d_o, dv, g, intra, *, gk=None, scale=1.0, chunk_size=64)` | 对每个卡内分区各调一次 `pre_process_bwd`，堆出 `dhm [P, HV, K, V+K]` FP32 |
| `correct_terminal` | `(dhm, *, raw_dht=None, seq_map_r2c=None)` | 由各分区反向摘要逆序折算 per-partition 末状态梯度 `[P, HV, K, V]` FP32 |
| `canonical_chunk_indices` | `(cu_seqlens, chunk_size=64)` | 生成 canonical sequence-major chunk 索引 `[seq_id, local_chunk_id]` |
| `chunk_end_decay` | `(g, bos, eos, chunk_size=64)` | 分区内每个 chunk 末 token 的 chunk-local 累积对数衰减 `[HV, n_chunks]` |
| `warmup_chunks` | `(g, cu_seqlens, *, chunk_size=64, threshold=-10.0, max_chunks=None)` | 每个分区需保留的 warmup chunk 数（取各 head 最大值，保守） |

### 2.2 高层便捷层

| 接口 | 签名 | 语义 |
| --- | --- | --- |
| `build_cp_context` | `(cu_seqlens, num_v_heads, *, num_partitions=1, chunk_size=64) -> CPContext` | 卡内切段（chunk 对齐），返回上下文；`num_partitions <= 1` 时不切段且 `used_cp=False` |
| `build_inter_context` | `(global_cu_seqlens, rank, world_size, *, group=None, num_v_heads=1, chunk_size=64) -> CPContext` | 跨卡（纯 inter）拓扑：contiguous partition 下的本卡分段与 `pre/post_num_ranks` |
| `build_dual_context` | `(global_cu_seqlens, rank, world_size, *, group=None, num_v_heads=1, num_partitions=2, chunk_size=64) -> CPContext` | Dual CP：先按 rank 均分，再把本卡每条本地序列按 chunk 对齐切成至多 `num_partitions` 段 |
| `cp_preprocess_fwd` | `(cp_context, k, w, u, g=None, *, gk=None, initial_state=None, decay_threshold=None, max_warmup_chunks=None, warmup_chunks=None) -> (initial_states, cache, used_cp)` | 一次产出 per-partition 入口状态；`cache["hm"]` 供反向复用，`cache["warmup_chunks"]` 记录实际保留的 chunk 数 |
| `cp_preprocess_inter_fwd` | `(cp_context, k, w, u, g=None, *, gk=None, initial_state=None, comm=None, async_op=False)` | 纯跨卡三阶段；`is_intra=True` 时转交 `cp_preprocess_dual_fwd` |
| `cp_preprocess_dual_fwd` | `(cp_context, k, w, u, g=None, *, gk=None, initial_state=None, comm=None, async_op=False)` | Dual CP 分层校正（Stage A–E），见 §15 |
| `cp_preprocess_bwd` | `(cp_context, q, k, w, d_o, dv, g=None, *, gk=None, scale=1.0, dht=None, comm=None, async_op=False)` | 反向 CP 分层校正（Stage A–E），产出 per-partition `dht`，见 §16 |

### 2.3 `CPContext` 字段

| 字段 | 语义 |
| --- | --- |
| `cu_seqlens` | 本地打包窗口的原始分段 `[0, ..., T]` |
| `intra_cu_seqlens` | 卡内切段后的分段，供 `pre_process_fwd` 与主算子共用 |
| `num_v_heads` | value head 数 `HV` |
| `num_partitions` | 切段后的分区总数 |
| `seq_map_r2c` | 每个原始序列对应的分区区间 `[start, end)` |
| `ht_mask` | 该分区是否为其所属序列的最后一个分区（纯卡内正向不需要它的摘要） |
| `chunk_size` | chunk 长度，CP 三算子固定 64 |
| `used_cp` | 是否实际切段 |
| `is_inter` / `is_intra` | 跨卡 / 卡内是否开启；两者皆 True 即 Dual CP |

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

---

## 8. 跨卡 CP（M3，纯 inter）

§7 列出的「跨卡拓扑 / all_gather / 边界校正」已落地为 `build_inter_context` +
`cp_preprocess_inter_fwd`；`pre_process_fwd` 的 per-head `num_warmup_chunks`（D2）也已落地，
因此 §6.3 第 4 条的「把 K 计算下沉到 kernel」已经满足——截断现在在 kernel 内完成，host 侧
零拼接、零 D2H 同步。

### 8.1 新增接口

| 接口 | 签名 | 语义 |
| --- | --- | --- |
| `gather_hm` | `(hm, *, group=None, comm=None, async_op=False)` | all-gather 成 `ag_hm [world, HV, K, V+K]`；返回 `(ag_hm, handle)` |
| `all_gather_into_tensor` | `(tensor, *, group=None, comm=None, async_op=False)` | 可注入的 all-gather；`comm` 给定时完全接管 |
| `pack_hm` / `unpack_hm` | `(h, m)` / `(ag_hm, v_dim)` | `merge` 的 `ag_hm` 行布局打包 / 拆包 |
| `build_inter_context` | `(global_cu_seqlens, rank, world_size, *, group=None, num_v_heads=1, chunk_size=64)` | contiguous partition 下本卡分段 + `pre/post_num_ranks` 拓扑 |
| `cp_preprocess_inter_fwd` | `(cp_context, k, w, u, g=None, *, gk=None, initial_state=None, comm=None, async_op=False)` | 跨卡三阶段，返回 `(states, cache, used_cp)` |

### 8.2 拓扑定义

全局窗口按 token 均分（`part_len = total // world_size`，**要求整除，padding 是框架侧职责**），
本卡持有 `[rank * part_len, (rank + 1) * part_len)`。本卡分段是把全局边界裁剪到本卡区间后
去重得到的，因此本卡窗口可以横跨多个文档。

| 字段 | 含义 |
| --- | --- |
| `pre_num_ranks` | 与本卡**首个本地序列**同属一个文档、且排在本卡之前的卡数 |
| `post_num_ranks` | 与本卡**末个本地序列**同属一个文档、且排在本卡之后的卡数 |
| `is_first_rank` / `is_last_rank` | 本卡是否为其首/末个本地序列所属文档的首/末卡 |

### 8.3 三阶段

1. **Stage 1**：本卡按 `cp_context.cu_seqlens` 算零状态摘要。只有**末个本地序列**需要完整 `M`
   （它会被 all-gather 出去参与折叠），其余本地序列给 `K = 0`，算子整行跳过。
2. **Stage 2**：all-gather 各卡末段 `(h̃, M)`。把本卡首段的外部 `initial_state` 吸收进
   「该文档首卡」那一行（`h̃ += M @ initial_state`），再用 `merge`（`pre_or_post_num_ranks =
   rank = pre_num_ranks`）折算 `pre_num_ranks` 行，得到本卡首段的入口状态。
3. **Stage 3**：本卡各本地序列的入口状态 = `[折算结果] + initial_state[1:]`（本地序列 `i > 0`
   是本文档在本卡上开始，不需要跨卡折叠）。

数学关系与卡内一致，只是链跨越多张卡：`S_r = M_{r-1} @ S_{r-1} + h̃_{r-1}`。

### 8.4 硬约束

- `group` **必给**，库内不 `init`、不持有、不销毁（F1）；
- `torch.distributed` **只在真正发起通信时** lazy import，不进 `import fla_npu` 的依赖面；
- 通信实现可注入（`comm`），框架可整体替换；
- **inter+intra（跨卡 + 卡内同时开）当前未实现**：需要卡级 `(h, M)` 聚合算子（M5），
  调用会抛 `NotImplementedError`，不做静默降级。

## 9. Auto CP 决策器（M4）

`decide(num_chunks, num_v_heads, *, aic_num=28, chunk_size=64, is_train=False,
margin=0.05, soc="ascend950", chunk_us=1.0) -> AutoCPAdvice`

| 模式 | 条件 | 行为 |
| --- | --- | --- |
| 标定 | 存在 `autocp/coefs/<soc>.csv` | 枚举 wave 边界候选 `max_local_chunks`（启发式值 ∪ 覆盖 `[4, 最长序列]` 的 2 的幂，见 [`autocp/utils.py`](../torch_custom/fla_npu/fla_npu/ops/cp/autocp/utils.py)），用 `t̂ = a·d + b·R + c` 逐个预测「不切段」与「切段」耗时，取收益最大的候选，要求相对收益 > `margin`（默认 5%）才建议开 CP；950 已标定，见 §9.1 |
| 启发式 | 未标定 | 按 `L_cp* ∝ √(B·H·Lc / P)`（`P` = AIC 数）给每分区 chunk 上限，用「最长序列是否够长」做门槛；**不给收益数字**（`predicted_gain=None`），避免用未标定的数字做决策 |

深度定义按 NPU 重写：工作项 `(seq, head)` 分配到 AIC，`d = ceil(Nwork / AIC_NUM) × 单链时长`
作代理，`R = Nwork`；单链时长 ∝ 该链 chunk 数（切段后最长分区只有 `max_local_chunks` 个 chunk，
这是 CP 的并行度收益来源；工作项数变多则是它的代价）。

标定模式的两条路径都算 `fwd_h` + `fwd_o`；切段路径额外付 `pre_process_fwd`（一次，
`work = 分区数 × HV`）与卡内折叠的 `(P-1)` 次 `merge`（每次 `work = HV`、链长 = 折叠行数）。

### 9.1 950 标定结果（M4）

`examples/cp_autocp_calib.py` 在 Ascend950 上采四个算子的耗时并最小二乘拟合，写出
`autocp/coefs/ascend950.csv`。**计时口径是 wall clock**（`torch.npu.synchronize()` 包裹单次
调用，warmup 5 + 20 次取中位数），包含 kernel 启动开销——决策器要回答「端到端是否更划算」，
小 shape 下启动开销就是主要成本，纯 device 时间会低估。计划里写的 `msprof op` 口径给出的是
device 时间，两者对大 shape 接近。

| 算子 | a | b | c | 样本 | 拟合相对误差（中位 / 最差） |
| --- | --- | --- | --- | --- | --- |
| `pre_process_fwd` | +5.384895 | +0.461717 | +49.175833 | 64 | 4.44% / 16.03% |
| `merge` | +6.329810 | −0.531392 | +42.321354 | 12 | 7.36% / 22.49% |
| `fwd_h` | +2.066489 | −0.228574 | +71.643246 | 64 | 8.17% / 27.15% |
| `fwd_o` | +1.513753 | +0.047465 | +48.236388 | 64 | 9.62% / 40.95% |

标定后的决策（`margin=0.05`）与实测对照：

| shape | 决策 | 预测收益 | 实测（`cp_intra_verify`） |
| --- | --- | --- | --- |
| T=4096, HV=8, 单序列 | 不开 CP | −45.2%（最优 local=32, parts=2） | P=4 **+17.4%**（CP 更慢） |
| T=8192, HV=8, 单序列 | 不开 CP | −37.3%（最优 local=64, parts=2） | P=4 **+12.5%**（CP 更慢） |
| T=65536, HV=8, 单序列 | 不开 CP | −7.6%（最优 local=128, parts=8） | 未实测 |

在 `nseq ∈ {1,2,4,8} × HV ∈ {4,8,16,32,64} × chunks ∈ {16…1024}` 共 140 组 shape 上扫描，
**枚举候选后决策器对 3 组建议开 CP**：单序列、HV=4、`T >= 16384`（`chunks=256/512/1024`，
最优 `local=64/128/256`、`parts=4`，预测 **+12.5% / +24.2% / +30.6%**）——这正是「工作项
`nseq×HV=4` 喂不满 28 个 AIC、主链又长」的区间，切段把主链缩到 1/4 换工作项 ×4，是 CP 的
经典收益区。其余 137 组仍建议不开 CP。作为对照，旧版单点启发式候选在 T=4096/HV=8 只给
−77.6%（local=16、4 次 merge），枚举后同一 shape 为 −45.2%（local=32、1 次 merge）——
枚举的价值是少付 merge 启动、保留主链并行。方向与实测一致（全历史 CP 在当前 SoC 上
净负），但幅度偏保守，原因与局限：

1. **`d = ceil(Nwork/AIC) × 链长` 低估了主链切段后的并行收益**：T=8192/HV=8 从 P=1 到 P=4，
   主链实测快约 5×，模型只给 1.55×。因此预测收益的绝对值偏悲观。
2. **`merge` 的 `(P-1)` 次启动开销是模型里 CP 的主要代价**（每次常数项 ≈ 42 µs），
   这与实测一致（`correct_intra` 在 P=4 时 3 次 merge ≈ 116 µs），也是 CP 在当前 SoC 上
   净负的主因。
3. **模型不覆盖 decay-aware 截断**：而 CP 的实测正收益恰恰来自截断
   （T=8192 快衰减静态 K=2 → **−8.0%**、K=8 → **−10.4%**，见 §14.1）。因此标定模式在
   「截断能让 CP 转正」的区间也不会建议开 CP——这是已知缺口，需要把 `warmup_chunks`
   纳入 `pre_process_fwd` 的链长才能补上，列为后续项。

`AutoCPAdvice` 字段：`use_cp` / `num_partitions` / `max_local_chunks` / `predicted_gain` /
`model` / `reason`。**最终决定权在框架（F6）**，`decide` 只给建议。

## 10. 框架责任边界（F1–F7）

| # | 职责 | 归属 | 库内提供 | 框架 / 适配层做 |
| --- | --- | --- | --- | --- |
| F1 | CP 进程组的建立与生命周期 | 框架 | 只接收 `group` | 从 `parallel_state` / mcore groups 取 |
| F2 | 全局 token 切分 + padding | 框架 | 校验 `total % world_size == 0`，不满足则报错 | 切分与 padding |
| F3 | 本地 token 的 layout 顺序 | 框架 | 声明契约（contiguous），**不重排** | 按契约喂入 |
| F4 | state 跨 step 持有与复用 | 框架 | 当次调用读写 `initial_state` / `final_state` / `dht` | paged state pool / prefix cache / checkpoint |
| F5 | stream 与图捕获 | 框架约定 + 库内开关 | 默认同步 all-gather + 当前 stream；提供 `async_op` / `comm` 注入 | 约定 CP 路径是否允许捕获；保证决策在捕获之外完成 |
| F6 | 是否开 CP 的策略 | **共享** | `decide(...)` 给出建议与门槛 | 提供 batch 组成、序列长度、并行组合；**最终决定权在框架** |
| F7 | 训练侧梯度分组与 `dht` | 框架 | 只消费 `dht` | CP 组与 reduce 分组 |

仓内适配层见 [`integrations/`](../integrations/README.md)（不进 wheel、框架包 lazy import）。

## 11. 图捕获（aclgraph）约束

- `build_cp_context` / `build_inter_context` / `decide` **必须在捕获之外**完成（切段决策是 host
  侧 Python 逻辑，捕获内会失败）。
- 捕获内只允许走**已定型**的 CP 路径：切段结果缓存在 `CPContext` 里，`cp_preprocess_*` 本身只做
  张量运算与一次 all-gather。
- `num_warmup_chunks` 由 host 侧构造（`torch.tensor(...)` + H2D），同样应在捕获外完成；若框架需要
  捕获内运行，请复用同一个张量而不是每步新建。

## 12. 明确不承诺

不建组、不管 group 生命周期；不做 padding、不重排 token；不持有跨 step 的 state；
不做 stream 管理（只用当前 stream，`async_op` 由调用方决定何时 wait）；不替框架决定是否开 CP。

## 13. 已知限制

- CP 三算子固定 `K = V = 128`、`chunk_size = 64`、`B = 1`；DPLR 不支持。
- `num_warmup_chunks` 的截断路径**只在 Ascend950（dav-3510）实现**；A2/A3 上 host tiling 显式
  拒绝非空值。因此 `cp_preprocess_inter_fwd`（Stage 1 用 `K = 0` 跳过非末段）与
  `cp_preprocess_fwd` 的截断模式目前都要求 Ascend950。
- Dual CP 的卡级 `(h, M)` 聚合有两条等价路径（见 §15.2）：融合算子 `aggregate_hm`
  （**仅 Ascend950**）与组合实现（`merge` + 链式 matmul，`fused=False`）。非 950 平台必须显式
  传 `fused=False`，否则会因缺 aclnn 符号而报错。
- 反向 CP 链（§16）用**融合反向算子** `chunk_gated_delta_rule_bwd` 吃 per-partition
  `initial_state` / `dht`；因此 wheel 必须包含 `chunk_gated_delta_rule_bwd` 与
  `chunk_gdn_bwd_intra`（`pre_process_bwd` 已随 CP 三算子在包内）。分解链
  （`bwd_dhu` → `bwd_dqkwg` → `bwd_finalize`）可省掉一次 `dv_local` 重算，列为后续优化项。
- `chunk_gdn_bwd_intra` 只吃**连续 BNSD**，切片后的 view 必须先 `contiguous()`。
- Dual CP 不做 decay-aware 截断：卡级 `(h, M)` 会跨卡传播，截断误差沿卡链累积。

## 14. 实测（Ascend950 / a5 档 wheel）

### 14.1 编排层改用 D2（`_prepare_truncated` 单次调用）

`examples/cp_decay_verify.py`（P=4，warmup 5 + 20 次取中位数，端到端 = prepare + CP 摘要 +
fwd_h + fwd_o，对照「不切段」基线）：

| 配置 | T=4096 快衰减 | T=8192 快衰减 | T=8192 慢衰减 |
| --- | --- | --- | --- |
| 全历史（`full`） | +15.8% | +12.9% | +13.6% |
| 静态 K=2 | +31.5% | **−9.1%** | −9.3%（rel 0.269，精度不可接受） |
| 静态 K=4 | +31.0% | **−9.8%** | −8.7%（rel 0.112） |
| 静态 K=8 | +30.2% | **−10.4%** | −8.4%（rel 0.015） |
| 自适应阈值 −6 | +115.2% | +41.3% | +41.9% |

要点：

1. **D2 把截断路径从净负转成净正**：M2 时代（压缩窗口 + host 置零 m）在 T=8192 快衰减下是
   **+2.7%**，现在同一配置是 **−9.1%**（约 12 个百分点的改善）。收益来自三处：host 侧不再拼接
   窗口、摘要算子只在 kernel 内跑保留的 chunk、没有算 `K` 的 D2H 同步。
2. **收益窗口仍然是「大 T + 快衰减」**：T=4096 下 CP 固定开销（切段 + 折叠）超过截断收益。
3. **慢衰减下截断会破坏精度**（rel 0.11–0.27），必须退回全历史——与 M2 结论一致。
4. **自适应阈值仍不可用**（+41~117%）：`compute_warmup_chunks` 需要一次 D2H 同步（0.195 ms），
   调用方应传静态 `warmup_chunks` 或自行在 CPU 侧给 `K`。

### 14.2 跨卡 CP 数学正确性（单进程多 rank 模拟）

真实多卡验收需要 ≥2 张空闲卡（本轮只有 1 张），因此用**单进程模拟拓扑**：各 rank 的 Stage 1
依次算完，all-gather 用注入的 `comm` 直接返回拼好的 `ag_hm`，在不通信的前提下验证 Stage 2/3 的
折叠数学与 rank 拓扑。判据是 CP 路径的主算子输出与「单卡 + 同一 `initial_state`」逐元素对齐。

| 配置 | 拓扑 `pre` / `post` | max_abs | rel |
| --- | --- | --- | --- |
| T=1024, HV=8, world=2 | `[0,1]` / `[1,0]` | 4.883e-04 | 4.000e-03 |
| T=1024, HV=8, world=4 | `[0,1,2,3]` / `[3,2,1,0]` | 4.883e-04 | 4.000e-03 |
| T=2048, HV=8, world=2 | `[0,1]` / `[1,0]` | 4.883e-04 | 3.922e-03 |
| T=1024, HV=4, world=8 | `[0..7]` / `[7..0]` | 4.883e-04 | 4.032e-03 |

误差与 world 无关且与单卡同量级（bf16 链式舍入），说明折叠数学精确、只有链的舍入点不同。
同时逐 rank 断言「库内 Stage 1 的 `hm[-1]`」与独立调用细粒度 `prepare_hm` 的结果**逐位一致**，
确保注入的 `ag_hm` 与各 rank 的真实贡献相符。

**未覆盖**：真实 2 卡 / 4 卡 / 8 卡的通信路径（`torch.distributed.all_gather_into_tensor`）与
zigzag 布局。前者需要申请第二张空闲卡；后者需要额外的重索引表，列为后续工作。

## 15. Dual CP（M5，跨卡 + 卡内同时开）

### 15.1 分层校正（Stage A–F）

`build_dual_context` + `cp_preprocess_dual_fwd` 把跨卡与卡内两条链合成**一遍**摘要：

| Stage | 内容 | 落点 |
| --- | --- | --- |
| A | 本卡按 `intra_cu_seqlens` 一次算出**所有**分区的零状态摘要（全历史，不截断） | `prepare_hm` |
| B | 把**末个本地序列**的各分区摘要聚合成卡级 `(h_card, M_card)` | `aggregate_hm` |
| C | all-gather 各卡的卡级 `(h̃, M)`（单行 `[HV, K, V+K]`） | `gather_hm` |
| D | 把本卡首个本地序列的外部 `initial_state` 吸收进「该文档首卡」那一行，按 `pre_num_ranks` 折算 | `merge_states` |
| E | 卡内校正：由各序列入口状态 + 该序列各分区摘要折算 per-partition 入口状态 | `correct_intra(seq_map_r2c=...)` |
| F | `chunk_fwd_h` / `chunk_fwd_o` 用 `intra_cu_seqlens` + per-partition 入口状态做主计算 | 调用方 |

只有**末个本地序列**需要卡级聚合：contiguous partition 下，能跨到后面卡片的只可能是本卡最后
一条本地序列，因此也只有它的卡级 `(h, M)` 会被 all-gather 出去（与 FlashQLA
`_inter_correct_fwd` 收集 `h_seq[-1:]` 同口径）。

### 15.2 卡级 `(h, M)` 聚合：融合算子 + 组合兜底

数学与 FlashQLA `aggregate_card_state` 同口径（初值 `h = 0`、`M = I`）：

```text
h ← M_p @ h + h̃_p
M ← M_p @ M            for p = 0 .. P-1
```

`M_p` 全零的行即 decay-aware 截断行（丢弃此前累积状态），因此**不需要额外的 fallback mask**。

两条等价的实现路径（`aggregate_hm(hm_rows, *, reverse=False, fused=True/False)`）：

- **融合算子**（默认，仅 Ascend950）：`fla/ops/ascendc/cp/aggregate_hm/`。一次 launch 内跑**两趟
  同一条 merge 链**——第一趟累加 `h`（每步加 `h̃_p`），第二趟累加 `M`（不加），两趟共用同一串
  `M_p`；Cube 侧完全相同，只有 Vector 侧按 `pass` 分支。算子契约见
  [README](../fla/ops/ascendc/cp/aggregate_hm/README.md)、`docs/api.md` 与 `docs/design.md`。
- **组合实现**（`fused=False`，非 950 平台）：`merge_fwd_bwd_kernel` 折叠除首行外的 `P-1` 行 +
  一次 matmul 收尾（`h` 侧），加 `P-1` 次 `[HV, 128, 128]` 链式 matmul（`M` 侧）。全程 FP32，
  不引入近似。

两条路径**逐位一致**（同进程 A/B，`max|diff| = 0`），精度同级；融合算子把 `P+1` 次 kernel
启动压成 1 次。实测加速见 §18。

### 15.3 实测（单卡 Ascend950PR，单进程多 rank 模拟，warmup 5 + 20 次取中位数）

正确性（`examples/cp_dual_verify.py`，对照「不分卡、不切段」三段式基线，BF16）：

| 配置 | 卡内分区/卡 | max_abs | rel |
| --- | --- | --- | --- |
| T=4096, HV=4, world=2, P=1 | 1 | 0.000000 | 0.000000 |
| T=4096, HV=4, world=2, P=2 | 2 | 6.1e-05 | 5.8e-04 |
| T=4096, HV=4, world=2, P=4 | 4 | 1.22e-04 | 1.16e-03 |
| T=4096, HV=4, world=4, P=1 | 1 | 6.1e-05 | 5.8e-04 |
| T=4096, HV=4, world=4, P=2 | 2 | 1.22e-04 | 1.16e-03 |
| T=4096, HV=4, world=4, P=4 | 4 | 2.44e-04 | 2.33e-03 |
| T=4096, HV=4, world=2, P=2, 双文档（第二文档跨卡） | 4 | 1.22e-04 | 1.16e-03 |
| T=4096, HV=4, world=4, P=2, 双文档（第二文档跨卡） | 2 | 1.22e-04 | 1.16e-03 |

16 组配置（含 `initial_state` 有/无）全部通过；误差与单卡、纯跨卡同量级（BF16 链式舍入），
`world=2, P=1` 逐元素为 0（此时 Dual CP 退化成纯跨卡）。

预处理耗时对照（末卡，`pre_num_ranks > 0`，跨卡折算真实发生）：

| 配置 | Dual CP | 朴素两级（inter 一遍 + intra 一遍） | 比值 | 其中 `aggregate_hm`（融合） |
| --- | --- | --- | --- | --- |
| T=4096, HV=4, world=2, P=2 | 0.217 ms | 0.363 ms | 1.67× | 0.040 ms（18%） |
| T=4096, HV=4, world=2, P=4 | 0.257 ms | 0.368 ms | 1.43× | 0.072 ms（28%） |
| T=4096, HV=4, world=4, P=4 | 0.253 ms | 0.304 ms | 1.20× | 0.071 ms（28%） |
| T=16384, HV=8, world=2, P=2 | 0.526 ms | 1.091 ms | 2.07× | 0.040 ms（8%） |
| T=16384, HV=8, world=2, P=4 | 0.549 ms | 1.126 ms | 2.05× | 0.074 ms（14%） |
| T=16384, HV=8, world=4, P=4 | 0.398 ms | 0.701 ms | 1.76× | 0.072 ms（18%） |

（本表是融合算子落地后的实测；组合实现下的同一张表是 0.324–0.563 ms / 1.08×–2.01×，
见 §18 的同进程 A/B。）

要点：

1. **Dual CP 始终快于朴素两级组合**（1.20×–2.07×），因为它只算**一遍** `pre_process_fwd`；
   朴素两级要先按整段算卡级摘要、再按分区算一遍。收益随 T 增大而变大（序列越长，
   两遍摘要的固定开销越被摊薄）。
2. **没有达到论文的 4.52×**（8.617 ms → 1.907 ms）：论文口径与硬件、shape 都不同，
   本表只对照「单遍 vs 两遍」的相对关系，不对标绝对值；小 shape（T=4096）下两遍摘要的
   差距被 kernel 启动开销淹没，比值接近 1.1×。
3. **小 shape 下 CP 仍是净负**：T=4096/HV=4 时单卡跑全窗口只要 0.36–0.41 ms，而单 rank 的
   Dual CP 路径要 0.66–0.90 ms（CP 预处理约 0.33–0.43 ms 全是额外开销）。CP 的价值域仍然是
   「大 T + 多卡」，是否开启交给 Auto CP 决策器（§9）。
4. **真实多卡通信仍未验收**（只有 1 张空闲卡），跨卡部分依旧是注入 `comm` 的单进程模拟。

## 16. 反向 CP（M6）

### 16.1 分层校正（Stage A–F）

`cp_preprocess_bwd` 产出**各卡内分区的末状态梯度** `dht [P, HV, K, V]`（FP32），主反向计算
吃 per-partition `initial_state`（前向缓存）与 per-partition `dht`：

| Stage | 内容 | 落点 |
| --- | --- | --- |
| A | 本卡各分区各调一次 `pre_process_bwd`，得到 `(E_p, P_p)`；该算子无 `Nseq` 维，因此是 P 次调用 | `prepare_dhm` |
| B | 把**首个本地序列**的各分区反向摘要聚合成卡级 `(E_card, P_card)` | `aggregate_hm(reverse=True)` |
| C | all-gather 各卡的卡级 `(E, P)`（单行 `[HV, K, V+K]`） | `gather_hm` |
| D | 按 `post_num_ranks` 拓扑**逆序**折算本卡末个本地序列的末状态梯度；调用方的 `dht` 吸收进窗口末卡那一行 | `merge_states(forward=False)` |
| E | 卡内校正：按 `seq_map_r2c` 逐序列逆序折算 per-partition 末状态梯度 | `correct_terminal` |
| F | 融合反向 `chunk_gated_delta_rule_bwd` 吃 per-partition `initial_state` + `dht` | 调用方 |

反向链式为 `dH_start(p) = P_p @ dH_end(p) + E_p`、`dH_end(p) = dH_start(p+1)`，与
`merge(forward=False)` 的折叠口径一致（`rank=0, N=e-1-p` 折叠第 `p+1..e-1` 行）。

**反向不复用前向 `M`**：`merge` 的 GEMM 不转置 `M`，而 `pre_process_bwd` 自产的 `P_r` 已经是
`dH_start = P_r @ dH_end + E_r` 口径，因此整条反向链不需要 `Mᵀ`——这正是计划里「规避 `Mᵀ`」
的落点。

与正向对称，只有**首个本地序列**需要卡级聚合：contiguous partition 下，能从前面卡片延续
过来的只可能是本卡第一条本地序列，它的卡级反向摘要会被后面的卡 all-gather 走。

### 16.2 实测（单卡 Ascend950PR，单进程多 rank 模拟）

`examples/cp_bwd_verify.py`：对照「不分卡、不切段」的融合反向与「Dual CP 逐分区 `dht` 校正 +
融合反向」，12 组配置（world 2/4 × P 1/2/4 × `initial_state`/`dht` 有无）全部通过：

| 梯度 | max_abs | rel |
| --- | --- | --- |
| `dq` | 4.88e-04 ~ 6.10e-04 | 4.26e-03 ~ 5.32e-03 |
| `dk` | 9.77e-04 | 8.56e-04 ~ 6.21e-03 |
| `dv` | 6.10e-05 | 1.07e-03 ~ 4.98e-03 |
| `d_beta` | 3.05e-04 ~ 4.65e-04 | 8.67e-04 ~ 3.26e-03 |
| `d_g` | 6.14e-04 ~ 9.62e-04 | 9.24e-04 ~ 4.56e-03 |
| `dh0` | 0 ~ 3.05e-05 | 0 ~ 2.60e-03 |

要点：

1. **误差与正向同量级**（BF16 链式舍入）：CP 路径把 per-partition 入口状态与 `dht` 在 FP32
   下折算后转 BF16 喂融合反向，这一步的舍入是主要误差来源；`world=2, P=1, state+dht` 的
   `dh0` 逐元素为 0。
2. **wheel 依赖**：反向链需要 `chunk_gated_delta_rule_bwd` 与 `chunk_gdn_bwd_intra` 两个算子
   工程进包（`--ops=...` 需显式列出）。
3. **未覆盖**：真实多卡通信；分解反向链（省一次 `dv_local` 重算）；训练 step 端到端。

## 17. M5/M6 之后的全量回归（Ascend950 / a5 档 wheel）

| 项 | 结果 |
| --- | --- |
| ATK `pre_process_fwd_kernel_merged` accuracy | 144/144，通过率 100%，精度达标 Pass |
| ATK `pre_process_fwd_kernel_merged` determinism | 6/6，确定性 Pass |
| ATK `pre_process_fwd_kernel_merged` performance | 4 例，无失败 |
| ATK `pre_process_bwd_kernel_merged` accuracy | **正向 12/12 Pass**；13 个反向拦截用例在 ATK **CPU 侧**报 `run opp task failed!`（见下） |
| ATK `pre_process_bwd_kernel_merged` determinism | 5/5，确定性 Pass |
| ATK `pre_process_bwd_kernel_merged` performance | 4 例，无失败 |
| ATK `merge_fwd_bwd_kernel` accuracy | 1/1 Pass（该算子没有确定性 / 性能用例文件） |
| `stable_coverage.py` | 全绿 |
| `examples/cp_intra_verify.py` | 8 组全通过，rel ≤ 1.08e-03 |
| `examples/cp_decay_verify.py` | T=8192 快衰减静态 K=2 −8.0%、K=8 −10.4%，与 §14.1 一致 |
| `examples/cp_dual_verify.py` | 16 组全通过；预处理比值 1.08×–2.01× |
| `examples/cp_bwd_verify.py` | 12 组全通过 |
| ATK `aggregate_hm` accuracy | **200/200 Pass**（值域按链长标定，见 `tests/atk/aggregate_hm/README.md`） |
| ATK `aggregate_hm` determinism | 6/6 Pass |
| ATK `aggregate_hm` performance | 4 例，无失败 |
| `aggregate_hm` vs CPU FP64 标杆 | 最大相对误差 7.86e-07 |
| `aggregate_hm` 融合 vs 组合 | 逐位一致（`max|diff| = 0`） |

**关于 `pre_process_bwd_kernel_merged` 的 13 个反向拦截用例**：这 13 条都是「期望算子拦截」的负例
（`g` 与 `gk` 同时非空、`K` 越界、`Hv % Hk != 0`、`B > 1` 等），失败发生在 **ATK 的 CPU 标杆节点**
（`127.0.0.1_9090_cpu_run task failed`），不是 DUT 精度不通过；`错误信息匹配用例个数 = 0`。
实测 DUT 侧拦截本身是生效的（`g` 与 `gk` 同时非空时
`aclnnPreProcessBwdKernelMergedGetWorkspaceSize` 返回 `561103`），而用例 json 里写的
`expected_error_msg` 是 `ACLNN_ERR_PARAM_INVALID (161002)`——错误码口径不一致，属于 ATK 期望错误
匹配链路的既有问题。**本轮没有改动该算子及其 ATK 用例**（M5/M6 两个提交只动了
`docs/`、`torch_custom/fla_npu/fla_npu/ops/cp/` 与 `examples/`），因此这不是本次引入的回归；
修它需要单独对齐 ATK 的期望错误口径，列为后续项。

**mssanitizer 未在本轮重跑**：内存检测需要用 `--sanitizer` 重新编包，本轮为纳入反向算子重编的是
普通包；D2 阶段的 6/6 mssanitizer 结论仍然有效（算子源码未变）。

## 18. 融合聚合算子 `aggregate_hm`（M5-b）

### 18.1 交付内容

按 `docs/agents/` 五阶段（01 接口确认 → 02 标杆 → 03 设计 → 04 开发 → 05 测试）新增算子
`fla/ops/ascendc/cp/aggregate_hm/`，补齐计划 §6「扩展（算子层）」清单里 M5 的最后一项：

- **01**：[docs/api.md](../fla/ops/ascendc/cp/aggregate_hm/docs/api.md)——签名、输入/属性/输出、
  数学语义、边界与错误行为、支持范围（**仅 Ascend950**）、性能目标；
- **02**：[scripts/aggregate_hm_cpu.py](../tests/atk/aggregate_hm/scripts/aggregate_hm_cpu.py)
  独立 FP64 CPU 标杆 + 值域校准（见 §18.3）；
- **03**：[docs/design.md](../fla/ops/ascendc/cp/aggregate_hm/docs/design.md)（规则版本 V2）——
  「同一条 merge 链跑两趟」的核心观察、Stage 划分、资源账本、分核与两趟取舍；
- **04**：`op_host`（def / infershape / tiling / L0 / aclnn）+ `op_kernel`（struct / common /
  arch35 Cube / arch35 Vector / 入口）+ Stable-ABI 适配器 `stable_aggregate_hm.cpp` +
  `_stable.py` 入口 `npu_aggregate_hm`；
- **05**：ATK 三套用例（精度 200 / 确定性 6 / 性能 4）+ [ATK README](../tests/atk/aggregate_hm/README.md)
  + 算子 [README](../fla/ops/ascendc/cp/aggregate_hm/README.md) 验收记录。

编排层 `aggregate_hm(hm_rows, *, reverse=False, fused=True)` 默认走融合算子，`fused=False` 保留
组合实现供非 950 平台使用；两条路径逐位一致。

### 18.2 验收（单卡 Ascend950PR）

| 项 | 结果 |
| --- | --- |
| ATK accuracy | **200/200 Pass** |
| ATK determinism | **6/6 Pass** |
| ATK performance | 4 例，无失败 |
| vs CPU FP64 标杆 | 最大相对误差 **7.86e-07**（FP32 机器精度） |
| 融合 vs 组合 | **逐位一致**（`max|diff| = 0`） |
| `stable_coverage.py` | `npu_aggregate_hm` 四项全 True |

融合 vs 组合的同进程 A/B（warmup 10 + 40 次取中位数）：

| `S` | `HV=4` | `HV=8` | `HV=32` |
| --- | --- | --- | --- |
| 2 | 1.53× | 1.52× | 1.37× |
| 4 | 1.06× | 1.14× | 1.33× |
| 8 | 0.97× | 1.05× | 1.24× |

收益集中在 CP 实际使用的 `S ≤ 4`（`S=2` 时 1.5×）；`S=8` 时「两趟各读一遍 `M_p`」的代价与组合
实现的批量 matmul 打平。端到端上，Dual CP 预处理从 0.324–0.563 ms 降到 0.217–0.549 ms，
相对朴素两级的比值从 1.08×–2.01× 提升到 **1.20×–2.07×**（§15.3）。

### 18.3 值域校准（首轮 11 例失败的根因）

首轮 ATK 精度 200 例中有 **11 例失败，全部是 `S=8`**。定位结论是**值域问题、不是 kernel 缺陷**：

- `ag_hm` 的 `M` 是**衰减转移矩阵**，真实 CP 路径下谱半径 `<= 1`，折叠 `S` 行不放大；
- 随机矩阵（iid，均值 `mu`、标准差 `sigma`）的谱半径约 `max(|128·mu|, sigma·√128)`，名义
  `[-5, 5]` 域下 `S=8` 的结果量级达到 **5.4e+11**；
- 此时 FP32 链的**相对**误差仍只有 ~5e-07（CPU 上 FP32 vs FP64 实测，`S ∈ {2,4,8}` × 三档值域
  全部如此），但**绝对**误差在近零元素上超过 ATK 的 `0.01` 限值，失败形态正是
  「abs_error 同时大于 max_abs_error_limit 和 32 倍 ULP」。

因此 generator 按链长把值域标定到期望谱半径 `10 ** (1/(S-1))`（结果量级保持 O(10)）。这是
**值域校准而不是放宽容差**：算子在整个值域上的相对精度都保持在 FP32 机器精度量级，标定只是让
用例落在算子的真实输入域内。标定表与逐档数值见
[ATK README](../tests/atk/aggregate_hm/README.md#值域校准为什么不能直接用--5-5)。

### 18.4 未覆盖

- **mssanitizer**：需要 `--sanitizer` 重新编包，本轮编的是普通包。
- **A2/A3**：OpDef 只登记 `ascend950`，A2/A3 上必须用 `fused=False` 的组合实现。

## 19. 宿主机重启后的全量复跑（收口）

M5-b 验收完成后宿主机发生一次重启，容器 `fla_npu_cp_dev` 退出（Exited 255）。仓库与 venv
都在持久盘（`/home1`）上未受影响，`docker start` 恢复后确认 wheel 内 `aclnnAggregateHm`
符号与 `npu_aggregate_hm` 冒烟均正常，随后**在恢复后的环境上复跑全量回归**，结论与 §17/§18
完全一致：

| 项 | 结果 |
| --- | --- |
| ATK `pre_process_fwd_kernel_merged` accuracy | 144/144 Pass |
| ATK `pre_process_fwd_kernel_merged` determinism | 6/6 Pass |
| ATK `pre_process_fwd_kernel_merged` performance | 4 例，无失败 |
| ATK `pre_process_bwd_kernel_merged` accuracy | 正向 12/12 Pass；13 个负例仍是 §17 记录的 CPU 标杆口径既有问题（失败形态与次数不变） |
| ATK `pre_process_bwd_kernel_merged` determinism | 5/5 Pass |
| ATK `pre_process_bwd_kernel_merged` performance | 4 例，无失败 |
| ATK `merge_fwd_bwd_kernel` accuracy | 1/1 Pass |
| ATK `aggregate_hm` accuracy | **200/200 Pass** |
| ATK `aggregate_hm` determinism | 6/6 Pass |
| ATK `aggregate_hm` performance | 4 例，无失败 |
| `stable_coverage.py --strict` | 全绿（40 算子 × 5 项全 True，含 `npu_aggregate_hm`） |
| `examples/cp_intra_verify.py` | 8 组全过（rel ≤ 1.08e-03）；单序列全历史 P=4 比 P=1 慢 12.5%–20.7%，与决策器结论一致 |
| `examples/cp_decay_verify.py` | static K=2/3/4/8 截断收益 −9.2% / −10.8% / −9.7% / −10.8%，与 §14.1 同向 |
| `examples/cp_dual_verify.py` | 16 组全过；prep 比值 1.21×–2.03×（融合 `aggregate_hm` 占 dual 的 9%–23%） |
| `examples/cp_bwd_verify.py` | 12 组全过（rel ~1e-03 量级） |

本节同时收口两件事：

- **Auto CP 决策器升级为「枚举 wave 边界候选」**（计划 §6 编排层清单最后一项）：候选生成、
  切段计数与系数表读取移入 [`autocp/utils.py`](../torch_custom/fla_npu/fla_npu/ops/cp/autocp/utils.py)，
  `decide` 在标定模式下枚举候选取收益最大者。§9.1 的 3 组正收益即来自枚举——旧版只评估
  启发式单点值（T=4096/HV=8 给 −77.6%），枚举后同一 shape 为 −45.2%，价值在于少付 merge
  启动、保留主链并行。
- **环境注意事项**：在 `nohup` 等非交互 shell 里后台跑 ATK 时必须显式导出
  `ATK_ENV` / `CANN_ENV` / `FLA_NPU_ENV`（登录 shell 的 PATH 不生效），否则
  `run_test_cpu.sh` 在 `atk` 检查处直接退出。
