"""卡内 CP 的前向预处理编排。

三步：
1. `prepare_hm`：一次 `pre_process_fwd` 算出各分区的零状态摘要 `hm[P, HV, K, V+K]`
   （`h̃ = hm[..., :V]`、`M = hm[..., V:]`，`M` 初值为单位阵）；
2. `correct_intra`：把外部 `initial_state` 吸收进第 0 行的 `h̃`，再用 `merge` 折算出
   第 `1..P-1` 段的入口状态；
3. 把 per-partition 入口状态交给主算子（`chunk_fwd_h` 的 `initial_state`）。

数学关系：分区 `j` 的入口状态 `S_j = M_{j-1} @ S_{j-1} + h̃_{j-1}`，`S_0` 为外部初始状态。
把 `S_0` 吸收进第 0 行的 `h̃`（`h̃_0 += M_0 @ S_0`）后，`merge` 的链式折叠
（`h ← He_0; h ← M_i @ h + He_i`）即可直接给出 `S_j`，无需新算子。

decay-aware 截断（可选）：分区只保留最后 `K` 个 chunk 的窗口，并把该行 `M` 置 0，
表示丢弃窗口起点之前的状态贡献；`K` 由 `warmup_chunks` 按衰减阈值给出。截断在
`pre_process_fwd` 的 kernel 内完成（per-(段, value head) 的 `num_warmup_chunks`），
host 侧不再拼接窗口，也没有算 `K` 的 D2H 同步。
"""

from __future__ import annotations

import torch

from ..ascendc import npu_merge_fwd_bwd_kernel, npu_pre_process_fwd_kernel_merged
from .comm import all_gather_into_tensor
from .context import CHUNK_SIZE, HEAD_DIM, CPContext
from .decay import warmup_chunks as compute_warmup_chunks


def prepare_hm(k, w, u, g=None, *, gk=None, cu_seqlens, num_warmup_chunks=None,
               chunk_size: int = CHUNK_SIZE):
    """调用 `pre_process_fwd` 生成各分区摘要。

    Args:
        k: raw key `[1, HK, T, K]`。
        w: WY 表示的 `w` `[1, HV, T, K]`。
        u: WY 表示的 `u` `[1, HV, T, V]`。
        g: base-2 的 chunk 内累积对数衰减 `[1, HV, T]`；与 `gk` 二选一。
        gk: KDA 的 gate `[1, HV, T, K]`；与 `g` 二选一。
        cu_seqlens: 分段边界（host list），必须连续铺满或为单个子区间。
        num_warmup_chunks: 可选 device 张量 `[Nseq, HV]` INT64，per-(段, value head) 保留的
            chunk 数 `K`：`K >= NT` 全历史；`0 < K < NT` 从第 `NT-K` 个 chunk 起零状态 rollout
            且 `m` 写 0；`K == 0` 该 (段, head) 整行写 0。None = 全历史。
        chunk_size: chunk 长度，固定 64。

    Returns:
        `hm [Nseq, HV, K, V+K]` FP32。
    """
    return npu_pre_process_fwd_kernel_merged(
        k, w, u, g, gk=gk, cu_seqlens=[int(x) for x in cu_seqlens],
        num_warmup_chunks=num_warmup_chunks, chunk_size=chunk_size)


def merge_states(ag_hm, num_ranks: int, rank: int, *, forward: bool = True,
                 state_v_first: bool = False, out=None):
    """调用 `merge_fwd_bwd_kernel` 折叠若干行摘要，返回写入后的 `h [HV, K, V]`。

    `rank` 必须落在 `[0, S)` 内（`S` 为 `ag_hm` 行数），因此折叠到第 `rank` 段时
    `ag_hm` 至少要有 `rank + 1` 行；多出的行不会被读取。
    """
    if out is None:
        out = ag_hm.new_zeros((ag_hm.shape[1], HEAD_DIM, HEAD_DIM))
    npu_merge_fwd_bwd_kernel(out, ag_hm, int(num_ranks), int(rank),
                             forward=forward, state_v_first=state_v_first)
    return out


def correct_intra(hm, *, initial_state=None):
    """由各分区摘要折算出 per-partition 入口状态 `[P, HV, K, V]`（FP32）。

    `hm` 会被就地修改：当 `initial_state` 非 None 时，第 0 行的 `h̃` 会被吸收
    `M_0 @ initial_state`。若后续还要复用原始摘要，请先自行 clone。
    """
    num_partitions = hm.shape[0]
    num_v_heads = hm.shape[1]
    states = hm.new_zeros((num_partitions, num_v_heads, HEAD_DIM, HEAD_DIM))
    if initial_state is not None:
        states[0].copy_(initial_state)
        hm[0, :, :, :HEAD_DIM] += hm[0, :, :, HEAD_DIM:] @ states[0]
    for j in range(1, num_partitions):
        merge_states(hm[0:j + 1], j, j, out=states[j])
    return states


def _partition_chunks(intra, index: int, chunk_size: int) -> int:
    length = int(intra[index + 1]) - int(intra[index])
    return (length + chunk_size - 1) // chunk_size


def _prepare_truncated(k, w, u, g, gk, intra, warmup, ht_mask, chunk_size: int):
    """截断模式：一次连续调用，由算子按 per-(段, value head) 的 `K` 在 kernel 内截断。

    D2 之前这里要把各分区保留的尾部窗口**拼接**成连续张量再调用（`pre_process_fwd` 的
    `cu_seqlens` 必须连续铺满），且窗口起点按 token 算（`eos - keep * chunk_size`）——
    分区长度不是 chunk 整数倍时与算子的 chunk 索引口径不一致。现在把 per-分区 `K` 展开成
    `[Nseq, HV]` 的 device INT64 张量交给算子：截断、`m` 置零、整段跳过都在 kernel 内完成，
    host 侧零拼接、零 D2H 同步。

    段尾分区（`ht_mask`）给 `K = 0`：算子整行写 0，正向用不到（`merge` 不会读它）。
    """
    num_partitions = len(intra) - 1
    num_v_heads = w.shape[1]
    keep = [0 if ht_mask[j] else int(warmup[j]) for j in range(num_partitions)]
    num_warmup_chunks = (torch.tensor(keep, dtype=torch.int64, device=w.device)
                         .unsqueeze(1)
                         .expand(num_partitions, num_v_heads)
                         .contiguous())
    return prepare_hm(k, w, u, g, gk=gk, cu_seqlens=intra,
                      num_warmup_chunks=num_warmup_chunks, chunk_size=chunk_size)


def cp_preprocess_fwd(cp_context: CPContext, k, w, u, g=None, *, gk=None,
                      initial_state=None, decay_threshold=None,
                      max_warmup_chunks=None, warmup_chunks=None):
    """卡内 CP 前向预处理的高层入口。

    Args:
        cp_context: `build_cp_context` 的返回值。
        k / w / u / g / gk: 见 `prepare_hm`。
        initial_state: 外部初始状态 `[HV, K, V]` 或 `[1, HV, K, V]`；None 表示零状态。
        decay_threshold: decay-aware 截断阈值（base-2 对数）。None 且未给 `warmup_chunks`
            时走全历史摘要。
        max_warmup_chunks: 单分区 warmup chunk 上限。
        warmup_chunks: 显式给定每个分区保留的 chunk 数（host list），跳过设备侧衰减计算。
            设备侧计算 `compute_warmup_chunks` 需要一次 D2H 同步（实测约 0.2 ms），在
            小 shape 下会吃掉截断收益；调用方可传静态 K 或自行在 CPU 侧给出。

    Returns:
        `(initial_states, cache, used_cp)`：
        - `initial_states [P, HV, K, V]` FP32，直接喂 `chunk_fwd_h`；
        - `cache` 含 `hm` 与实际使用的 `warmup_chunks`（未截断时为 None）；
        - `used_cp` 表示是否实际切段（`P > 1`）。
    """
    if initial_state is not None and initial_state.dim() == 4:
        initial_state = initial_state[0]

    intra = cp_context.intra_cu_seqlens
    chunk = cp_context.chunk_size
    truncated = False
    if cp_context.used_cp:
        if warmup_chunks is None and decay_threshold is not None and g is not None:
            warmup_chunks = compute_warmup_chunks(
                g, intra, chunk_size=chunk, threshold=decay_threshold,
                max_chunks=max_warmup_chunks)
        if warmup_chunks is not None:
            warmup_chunks = [int(x) for x in warmup_chunks]
            truncated = any(
                warmup_chunks[j] < _partition_chunks(intra, j, chunk)
                for j in range(cp_context.num_partitions) if not cp_context.ht_mask[j])

    if truncated:
        hm = _prepare_truncated(k, w, u, g, gk, intra, warmup_chunks,
                                cp_context.ht_mask, chunk)
    else:
        hm = prepare_hm(k, w, u, g, gk=gk, cu_seqlens=intra, chunk_size=chunk)

    states = correct_intra(hm, initial_state=initial_state)
    return states, {"hm": hm, "warmup_chunks": warmup_chunks}, cp_context.used_cp


# ---------------------------------------------------------------------------
# 跨卡（纯 inter）CP
# ---------------------------------------------------------------------------
def gather_hm(hm, *, group=None, comm=None, async_op=False):
    """把本卡的 `hm` all-gather 成 `ag_hm [world, HV, K, V+K]`。

    `comm` 可注入（见 `comm.all_gather_into_tensor`）；缺省走 `torch.distributed`，
    且只在这里 lazy import。返回 `(ag_hm, handle)`，同步时 `handle is None`。
    """
    return all_gather_into_tensor(hm, group=group, comm=comm, async_op=async_op)


def cp_preprocess_inter_fwd(cp_context: CPContext, k, w, u, g=None, *, gk=None,
                            initial_state=None, comm=None, async_op=False):
    """跨卡（纯 inter）CP 前向预处理：产出本卡各本地序列的入口状态。

    数学关系与卡内一致，只是链跨越多张卡：卡 `r` 的入口状态
    `S_r = M_{r-1} @ S_{r-1} + h̃_{r-1}`，其中 `(h̃_i, M_i)` 是卡 `i` **末个本地序列**的
    零状态摘要，`S` 的起点是该文档的外部 `initial_state`。

    三步：

    1. **Stage 1**：本卡按 `cp_context.cu_seqlens` 算零状态摘要。只有**末个本地序列**需要
       完整 `M`（它会被 all-gather 出去参与折叠），其余本地序列给 `K = 0`，算子整行跳过。
    2. **Stage 2**：all-gather 各卡末段 `(h̃, M)`。把本卡首段的外部 `initial_state` 吸收进
       「该文档首卡」那一行（`h̃ += M @ initial_state`），再用 `merge` 折算 `pre_num_ranks`
       行，得到本卡首段的入口状态。
    3. **Stage 3**：本卡各本地序列的入口状态 = `[折算结果] + initial_state[1:]`
       （本地序列 `i > 0` 是本文档在本卡上开始，不需要跨卡折叠）。

    Args:
        cp_context: `build_inter_context` 的返回值（`is_inter=True`）。
        k / w / u / g / gk: 见 `prepare_hm`。
        initial_state: 外部初始状态 `[N_local, HV, K, V]` 或 `[HV, K, V]`；None 表示零状态。
        comm: 可注入的通信实现 `(tensor, group) -> (gathered, handle)`。
        async_op: all-gather 是否异步（异步时本函数内部会 wait）。

    Returns:
        `(states, cache, used_cp)`：`states [N_local, HV, K, V]` FP32，直接喂 `chunk_fwd_h`；
        `cache` 含本卡 `hm` 与 gather 后的 `ag_hm`。

    Raises:
        NotImplementedError: `cp_context` 同时开了卡内切段（inter+intra 需要卡级 `(h, M)`
            聚合算子，当前未实现）。
    """
    if not cp_context.is_inter:
        raise ValueError("cp_preprocess_inter_fwd 需要 is_inter=True 的 context；"
                         "卡内 CP 请用 cp_preprocess_fwd。")
    if cp_context.num_partitions != len(cp_context.cu_seqlens) - 1 or cp_context.seq_map_r2c:
        raise NotImplementedError(
            "inter+intra CP 需要卡级 (h, M) 聚合算子（aggregate_hm），当前未实现；"
            "请只用纯跨卡（build_inter_context）或纯卡内（build_cp_context）。")

    cu = cp_context.cu_seqlens
    n_local = len(cu) - 1
    chunk = cp_context.chunk_size
    num_v_heads = w.shape[1]

    # ---- Stage 1：本卡零状态摘要，只有末个本地序列需要完整 M ----
    nt_last = -(-(cu[-1] - cu[-2]) // chunk)
    warm = torch.zeros((n_local, num_v_heads), dtype=torch.int64, device=w.device)
    warm[-1, :] = nt_last
    hm = prepare_hm(k, w, u, g, gk=gk, cu_seqlens=cu, num_warmup_chunks=warm,
                    chunk_size=chunk)

    # ---- Stage 2：all-gather 末段 (h̃, M) 并折算本卡首段入口状态 ----
    # 贡献是**单个** `[HV, K, V+K]` 行（不是 `[1, ...]`），gather 后才是
    # `[world, HV, K, V+K]`，与 merge 的 `ag_hm` 布局一致。
    ag_hm, handle = gather_hm(hm[-1], group=cp_context.group, comm=comm,
                              async_op=async_op)
    if handle is not None:
        handle.wait()

    if initial_state is not None and initial_state.dim() == 3:
        initial_state = initial_state.unsqueeze(0)
    states = (initial_state.to(torch.float32).clone()
              if initial_state is not None
              else hm.new_zeros((n_local, num_v_heads, HEAD_DIM, HEAD_DIM)))
    if states.shape[0] != n_local:
        raise ValueError(
            f"initial_state 的序列数 ({states.shape[0]}) 与本卡本地序列数 ({n_local}) 不一致。")

    pre = cp_context.pre_num_ranks
    if pre > 0:
        # 折算窗口：本卡之前、同属一个文档的 pre 张卡 + 本卡自己（merge 要求 rank < 行数，
        # 末行不会被读取）。
        rows = ag_hm[cp_context.rank - pre:cp_context.rank + 1].clone()
        # 把该文档的外部初始状态吸收进首卡那一行，后续折叠即从它出发。
        rows[0, :, :, :HEAD_DIM] += rows[0, :, :, HEAD_DIM:] @ states[0]
        merge_states(rows, pre, pre, out=states[0])

    # ---- Stage 3：其余本地序列保持外部初始状态（它们在本卡上开始） ----
    return states, {"hm": hm, "ag_hm": ag_hm}, True
