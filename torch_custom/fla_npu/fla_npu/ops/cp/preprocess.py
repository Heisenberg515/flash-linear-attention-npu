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

from ..ascendc import (
    npu_aggregate_hm,
    npu_merge_fwd_bwd_kernel,
    npu_pre_process_bwd_kernel_merged,
    npu_pre_process_fwd_kernel_merged,
)
from .comm import all_gather_into_tensor, pack_hm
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


def correct_intra(hm, *, initial_state=None, seq_map_r2c=None):
    """由各分区摘要折算出 per-partition 入口状态 `[P, HV, K, V]`（FP32）。

    Args:
        hm: 各分区零状态摘要 `[P, HV, K, V+K]`；**会被就地修改**（见下）。
        initial_state: 外部初始状态。`seq_map_r2c` 缺省时为 `[HV, K, V]`（或
            `[1, HV, K, V]`）；给定时为 per-原始序列 `[R, HV, K, V]`，只有一行时广播到
            每条序列。
        seq_map_r2c: 每个原始序列的分区区间 `[start, end)`（成对展平）。None 表示整块
            `hm` 属于同一条序列。

    `hm` 会被就地修改：每条序列**首个分区**的 `h̃` 会被吸收 `M @ initial_state`。
    若后续还要复用原始摘要，请先自行 clone。
    """
    num_partitions = hm.shape[0]
    num_v_heads = hm.shape[1]
    if seq_map_r2c is None:
        ranges = [(0, num_partitions)]
    else:
        ranges = [(int(seq_map_r2c[2 * i]), int(seq_map_r2c[2 * i + 1]))
                  for i in range(len(seq_map_r2c) // 2)]
    if initial_state is not None and initial_state.dim() == 3:
        initial_state = initial_state.unsqueeze(0)

    states = hm.new_zeros((num_partitions, num_v_heads, HEAD_DIM, HEAD_DIM))
    for i, (start, end) in enumerate(ranges):
        if initial_state is not None:
            states[start].copy_(initial_state[i if initial_state.shape[0] > 1 else 0])
            hm[start, :, :, :HEAD_DIM] += hm[start, :, :, HEAD_DIM:] @ states[start]
        for j in range(start + 1, end):
            merge_states(hm[start:j + 1], j - start, j - start, out=states[j])
    return states


def aggregate_hm(hm_rows, *, reverse: bool = False, fused: bool = True):
    """把同一条序列的若干分区摘要 `[P, HV, K, V+K]` 复合成卡级 `(h_card, M_card)`。

    正向（`reverse=False`，初值 `h = 0`、`M = I`）与 FlashQLA 的 `aggregate_card_state`
    同口径::

        h ← M_p @ h + h̃_p
        M ← M_p @ M            for p = 0 .. P-1

    反向（`reverse=True`）按逻辑时间逆序复合，用于 `pre_process_bwd` 的 `(E, P)` 摘要::

        h ← P_p @ h + E_p
        M ← P_p @ M            for p = P-1 .. 0

    两者都是「左乘 `M_p`」的仿射复合，`M_p` 全零的行表示该分区被 decay-aware 截断
    （丢弃此前累积的状态），因此不需要额外的 fallback mask。

    Args:
        hm_rows: 同一序列的各分区摘要 `[P, HV, K, V+K]`（FP32）。
        reverse: 是否按逻辑时间逆序复合。
        fused: True 走融合算子 `aggregate_hm`（**仅 Ascend950**）；False 走组合实现
            （`merge` 折叠除首行外的 `P-1` 行 + 一次 matmul 收尾 + `P-1` 次链式 matmul），
            两条路径数学等价、精度同级，组合实现用于非 950 平台。

    Returns:
        `(h_card [HV, K, V], M_card [HV, K, K])`，FP32。
    """
    if fused:
        return npu_aggregate_hm(hm_rows, forward=not reverse)

    rows = hm_rows.shape[0]
    if rows == 1:
        return hm_rows[0, :, :, :HEAD_DIM].clone(), hm_rows[0, :, :, HEAD_DIM:].clone()

    if not reverse:
        # 折叠第 0..P-2 行得到末分区入口状态，再补最后一步。
        entering = merge_states(hm_rows, rows - 1, rows - 1)
        h_card = hm_rows[-1, :, :, HEAD_DIM:] @ entering + hm_rows[-1, :, :, :HEAD_DIM]
        m_card = hm_rows[0, :, :, HEAD_DIM:]
        for p in range(1, rows):
            m_card = hm_rows[p, :, :, HEAD_DIM:] @ m_card
        return h_card, m_card

    # 反向：折叠第 1..P-1 行（`forward=False` 逆序折叠 `[rank+1, rank+N]`），再补第 0 行那一步。
    entering = merge_states(hm_rows, rows - 1, 0, forward=False)
    h_card = hm_rows[0, :, :, HEAD_DIM:] @ entering + hm_rows[0, :, :, :HEAD_DIM]
    m_card = hm_rows[-1, :, :, HEAD_DIM:]
    for p in range(rows - 2, -1, -1):
        m_card = hm_rows[p, :, :, HEAD_DIM:] @ m_card
    return h_card, m_card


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
        cp_context: `build_inter_context` 的返回值（`is_inter=True`）；`is_intra=True` 时
            直接转交 `cp_preprocess_dual_fwd`。
        k / w / u / g / gk: 见 `prepare_hm`。
        initial_state: 外部初始状态 `[N_local, HV, K, V]` 或 `[HV, K, V]`；None 表示零状态。
        comm: 可注入的通信实现 `(tensor, group) -> (gathered, handle)`。
        async_op: all-gather 是否异步（异步时本函数内部会 wait）。

    Returns:
        `(states, cache, used_cp)`：`states [N_local, HV, K, V]` FP32，直接喂 `chunk_fwd_h`；
        `cache` 含本卡 `hm` 与 gather 后的 `ag_hm`。
    """
    if not cp_context.is_inter:
        raise ValueError("cp_preprocess_inter_fwd 需要 is_inter=True 的 context；"
                         "卡内 CP 请用 cp_preprocess_fwd。")
    if cp_context.is_intra:
        return cp_preprocess_dual_fwd(
            cp_context, k, w, u, g, gk=gk, initial_state=initial_state,
            comm=comm, async_op=async_op)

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


# ---------------------------------------------------------------------------
# Dual CP（跨卡 + 卡内同时开）
# ---------------------------------------------------------------------------
def cp_preprocess_dual_fwd(cp_context: CPContext, k, w, u, g=None, *, gk=None,
                           initial_state=None, comm=None, async_op=False):
    """Dual CP 前向预处理：产出本卡**各卡内分区**的入口状态。

    分层校正（Stage A–F，前五步在本函数内，Stage F 是调用方的主计算）：

    - **Stage A**：本卡按 `intra_cu_seqlens` 一次算出**所有**分区的零状态摘要。
      Dual CP 不做 decay-aware 截断：卡级 `(h, M)` 会跨卡传播，截断误差会沿卡链累积，
      因此全历史摘要。
    - **Stage B**：把**末个本地序列**的各分区摘要聚合成卡级 `(h_card, M_card)`
      （`aggregate_hm`）。只有末个本地序列可能跨到后面的卡，也只有它的卡级摘要会被
      all-gather 出去。
    - **Stage C**：all-gather 各卡的卡级 `(h̃, M)`。
    - **Stage D**：把本卡首个本地序列的外部 `initial_state` 吸收进「该文档首卡」那一行，
      再按 `pre_num_ranks` 拓扑折算出本卡首个本地序列的入口状态。
    - **Stage E**：卡内校正——由各序列的入口状态 + 该序列各分区摘要，折算出 per-partition
      入口状态。
    - **Stage F**：`chunk_fwd_h` / `chunk_fwd_o` 用 `intra_cu_seqlens` 与 per-partition
      入口状态完成主计算（调用方负责）。

    Args:
        cp_context: `build_dual_context` 的返回值（`is_inter=True` 且 `is_intra=True`）。
        k / w / u / g / gk: 见 `prepare_hm`。
        initial_state: 外部初始状态 `[N_local, HV, K, V]` 或 `[HV, K, V]`；None 表示零状态。
        comm: 可注入的通信实现 `(tensor, group) -> (gathered, handle)`。
        async_op: all-gather 是否异步（异步时本函数内部会 wait）。

    Returns:
        `(states, cache, used_cp)`：`states [P_total, HV, K, V]` FP32，直接喂 `chunk_fwd_h`；
        `cache` 含本卡 `hm`、gather 后的 `ag_hm` 与卡级 `(h_card, M_card)`。
    """
    if not (cp_context.is_inter and cp_context.is_intra):
        raise ValueError("cp_preprocess_dual_fwd 需要 is_inter=True 且 is_intra=True 的 context；"
                         "纯跨卡用 cp_preprocess_inter_fwd，纯卡内用 cp_preprocess_fwd。")

    intra = cp_context.intra_cu_seqlens
    chunk = cp_context.chunk_size
    num_v_heads = w.shape[1]

    # ---- Stage A：本卡所有分区的零状态摘要（全历史） ----
    hm = prepare_hm(k, w, u, g, gk=gk, cu_seqlens=intra, chunk_size=chunk)

    # ---- Stage B：末个本地序列的卡级 (h, M) ----
    last_start = int(cp_context.seq_map_r2c[-2])
    last_end = int(cp_context.seq_map_r2c[-1])
    h_card, m_card = aggregate_hm(hm[last_start:last_end])

    # ---- Stage C：all-gather 卡级 (h̃, M) ----
    ag_hm, handle = gather_hm(pack_hm(h_card, m_card), group=cp_context.group,
                              comm=comm, async_op=async_op)
    if handle is not None:
        handle.wait()

    # ---- Stage D：跨卡串行校正本卡首个本地序列的入口状态 ----
    n_local = len(cp_context.cu_seqlens) - 1
    if initial_state is not None and initial_state.dim() == 3:
        initial_state = initial_state.unsqueeze(0)
    card_h0 = (initial_state.to(torch.float32).clone()
               if initial_state is not None
               else hm.new_zeros((n_local, num_v_heads, HEAD_DIM, HEAD_DIM)))
    if card_h0.shape[0] != n_local:
        raise ValueError(
            f"initial_state 的序列数 ({card_h0.shape[0]}) 与本卡本地序列数 ({n_local}) 不一致。")

    pre = cp_context.pre_num_ranks
    if pre > 0:
        # 折算窗口：本卡之前、同属一个文档的 pre 张卡 + 本卡自己（merge 要求 rank < 行数，
        # 末行不会被读取）。
        rows = ag_hm[cp_context.rank - pre:cp_context.rank + 1].clone()
        rows[0, :, :, :HEAD_DIM] += rows[0, :, :, HEAD_DIM:] @ card_h0[0]
        merge_states(rows, pre, pre, out=card_h0[0])

    # ---- Stage E：卡内校正，产出 per-partition 入口状态 ----
    states = correct_intra(hm, initial_state=card_h0, seq_map_r2c=cp_context.seq_map_r2c)
    return states, {"hm": hm, "ag_hm": ag_hm, "h_card": h_card, "m_card": m_card}, True


# ---------------------------------------------------------------------------
# 反向 CP（M6）
# ---------------------------------------------------------------------------
def prepare_dhm(q, k, w, d_o, dv, g, intra, *, gk=None, scale: float = 1.0,
                chunk_size: int = CHUNK_SIZE):
    """对每个卡内分区各调一次 `pre_process_bwd`，堆出 `dhm [P, HV, K, V+K]`（FP32）。

    `pre_process_bwd` 一次只处理一个 `[bos, eos)`，输出 `dhm[HV, K, V+K]`
    （`[..., :V] = E_r`、`[..., V:] = P_r`），因此卡内 P 段需要 P 次调用。
    空分区填 `(E = 0, P = I)`——它对折叠没有贡献。

    Args:
        q / k: `[1, HK, T, K]`；`w`: WY 的 `w [1, HV, T, K]`；
        d_o / dv: `[1, HV, T, V]`，`dv` 是 `chunk_gdn_bwd_intra` 的 `dv_local`；
        g / gk: 门控，二选一；`intra`: 卡内分区边界（host list）。
        scale: 只乘 `Q̄ᵀ dO` 项，通常取 `K^-0.5`。

    Returns:
        `dhm [P, HV, K, V+K]` FP32。
    """
    num_partitions = len(intra) - 1
    rows = []
    for p in range(num_partitions):
        bos, eos = int(intra[p]), int(intra[p + 1])
        rows.append(None if eos <= bos else npu_pre_process_bwd_kernel_merged(
            q, k, w, d_o, dv, scale, chunk_size, g=g, gk=gk, cu_seqlens=[bos, eos]))
    ref = next((r for r in rows if r is not None), None)
    if ref is None:
        raise ValueError("prepare_dhm: 所有分区都是空的，无法确定输出 shape。")

    dhm = ref.new_zeros((num_partitions, ref.shape[0], HEAD_DIM, 2 * HEAD_DIM))
    eye = torch.eye(HEAD_DIM, dtype=dhm.dtype, device=dhm.device)
    for p, row in enumerate(rows):
        if row is None:
            dhm[p, :, :, HEAD_DIM:] = eye
        else:
            dhm[p].copy_(row)
    return dhm


def correct_terminal(dhm, *, raw_dht=None, seq_map_r2c=None):
    """由各分区反向摘要折算出 per-partition 末状态梯度 `[P, HV, K, V]`（FP32）。

    反向链式为 `dH_start(p) = P_p @ dH_end(p) + E_p`，`dH_end(p) = dH_start(p+1)`；
    每条序列最后一个分区的 `dH_end` 就是该序列的 `raw_dht`。折叠用
    `merge(forward=False)`（`rank=0, N=e-1-p` 折叠第 `p+1..e-1` 行）。

    Args:
        dhm: 各分区反向摘要 `[P, HV, K, V+K]`；**会被就地修改**（末分区的 `E` 吸收 `raw_dht`）。
        raw_dht: 每条序列的末状态梯度 `[R, HV, K, V]`（或 `[HV, K, V]`，广播到每条序列）；
            None 表示零。
        seq_map_r2c: 每个原始序列的分区区间 `[start, end)`（成对展平）。None 表示整块
            `dhm` 属于同一条序列。

    Returns:
        `dht [P, HV, K, V]` FP32，第 `p` 个分区喂给主反向算子的末状态梯度。
    """
    num_partitions = dhm.shape[0]
    num_v_heads = dhm.shape[1]
    if seq_map_r2c is None:
        ranges = [(0, num_partitions)]
    else:
        ranges = [(int(seq_map_r2c[2 * i]), int(seq_map_r2c[2 * i + 1]))
                  for i in range(len(seq_map_r2c) // 2)]
    if raw_dht is not None and raw_dht.dim() == 3:
        raw_dht = raw_dht.unsqueeze(0)

    dht = dhm.new_zeros((num_partitions, num_v_heads, HEAD_DIM, HEAD_DIM))
    for i, (start, end) in enumerate(ranges):
        tail = (raw_dht[i if raw_dht.shape[0] > 1 else 0]
                if raw_dht is not None else None)
        if end <= start:
            continue
        if tail is not None:
            dht[end - 1].copy_(tail)
        if end - start == 1:
            continue
        # 末分区的 `E` 吸收该序列的末状态梯度，之后的折叠以「末状态梯度 = 0」为起点。
        if tail is not None:
            dhm[end - 1, :, :, :HEAD_DIM] += dhm[end - 1, :, :, HEAD_DIM:] @ tail
        for p in range(start, end - 1):
            # `dhm[p:end]` 的第 0 行（= 分区 p）不参与折叠，`rank=0` 满足 `rank < 行数`。
            merge_states(dhm[p:end], end - 1 - p, 0, forward=False, out=dht[p])
    return dht


def cp_preprocess_bwd(cp_context: CPContext, q, k, w, d_o, dv, g=None, *, gk=None,
                      scale: float = 1.0, dht=None, comm=None, async_op=False):
    """CP 反向预处理：产出本卡**各卡内分区**的末状态梯度 `dht [P, HV, K, V]`（FP32）。

    分层校正（Stage A–E，Stage F 是调用方的主反向计算）：

    - **Stage A**：本卡按 `intra_cu_seqlens` 各分区调一次 `pre_process_bwd`，得到
      `(E_p, P_p)`。`pre_process_bwd` 无 `Nseq` 维，因此是 P 次调用。
    - **Stage B**：把**首个本地序列**的各分区反向摘要聚合成卡级 `(E_card, P_card)`
      （`aggregate_hm(reverse=True)`）。只有首个本地序列可能来自前一张卡，也只有它的卡级
      反向摘要会被 all-gather 出去。
    - **Stage C**：all-gather 各卡的卡级 `(E, P)`。
    - **Stage D**：按 `post_num_ranks` 拓扑**逆序**折算本卡末个本地序列的末状态梯度
      （末状态梯度来自调用方的 `dht`，吸收进窗口最后一张卡那一行）。
    - **Stage E**：卡内校正，由各序列的末状态梯度 + 该序列各分区反向摘要，逆序折算出
      per-partition 末状态梯度。
    - **Stage F**：主反向计算吃 per-partition `dht` 与 per-partition `initial_state`
      （调用方负责）。

    反向**不复用前向 `M`**：`merge` 的 GEMM 不转置 `M`，而 `pre_process_bwd` 自产的 `P_r`
    已经是 `dH_start = P_r @ dH_end + E_r` 口径，因此整条反向链不需要 `Mᵀ`。

    Args:
        cp_context: `build_dual_context` / `build_inter_context` / `build_cp_context` 的返回值。
        q / k / w / d_o / dv / g / gk: 见 `prepare_dhm`。
        scale: 见 `prepare_dhm`。
        dht: 每条本地序列的末状态梯度 `[N_local, HV, K, V]` 或 `[HV, K, V]`；None 表示零。
            `post_num_ranks > 0` 时它作为跨卡折叠的末态条件（该文档在窗口末卡结束）。
        comm: 可注入的通信实现 `(tensor, group) -> (gathered, handle)`。
        async_op: all-gather 是否异步（异步时本函数内部会 wait）。

    Returns:
        `(dht, cache, used_cp)`：`dht [P, HV, K, V]` FP32；`cache` 含本卡 `dhm`、gather 后的
        `ag_hm` 与卡级 `(e_card, p_card)`。
    """
    if not (cp_context.is_inter or cp_context.is_intra):
        raise ValueError("cp_preprocess_bwd 需要 is_inter 或 is_intra 至少一个为 True。")

    intra = cp_context.intra_cu_seqlens
    chunk = cp_context.chunk_size
    num_v_heads = w.shape[1]
    n_local = len(cp_context.cu_seqlens) - 1

    # ---- Stage A：各分区的反向摘要 ----
    dhm = prepare_dhm(q, k, w, d_o, dv, g, intra, gk=gk, scale=scale, chunk_size=chunk)

    # ---- Stage B：首个本地序列的卡级反向摘要 ----
    if cp_context.is_intra:
        first_start = int(cp_context.seq_map_r2c[0])
        first_end = int(cp_context.seq_map_r2c[1])
    else:
        first_start, first_end = 0, 1
    e_card, p_card = aggregate_hm(dhm[first_start:first_end], reverse=True)

    # ---- Stage C：all-gather 卡级 (E, P) ----
    ag_hm = None
    if cp_context.is_inter:
        ag_hm, handle = gather_hm(pack_hm(e_card, p_card), group=cp_context.group,
                                  comm=comm, async_op=async_op)
        if handle is not None:
            handle.wait()

    # ---- Stage D：跨卡逆序校正本卡末个本地序列的末状态梯度 ----
    if dht is not None and dht.dim() == 3:
        dht = dht.unsqueeze(0)
    raw_dht = (dht.to(torch.float32).clone() if dht is not None
               else dhm.new_zeros((n_local, num_v_heads, HEAD_DIM, HEAD_DIM)))
    if raw_dht.shape[0] != n_local:
        raise ValueError(
            f"dht 的序列数 ({raw_dht.shape[0]}) 与本卡本地序列数 ({n_local}) 不一致。")

    post = cp_context.post_num_ranks if cp_context.is_inter else 0
    if post > 0:
        # 折算窗口：本卡自己 + 排在本卡之后、同属一个文档的 post 张卡；`merge(forward=False)`
        # 折叠第 `1..post` 行（第 0 行是本卡自己，不参与）。
        rows = ag_hm[cp_context.rank:cp_context.rank + post + 1].clone()
        # 窗口末卡是该文档的终点：把调用方给的末状态梯度吸收进那一行的 `E`。
        rows[-1, :, :, :HEAD_DIM] += rows[-1, :, :, HEAD_DIM:] @ raw_dht[-1]
        merge_states(rows, post, 0, forward=False, out=raw_dht[-1])

    # ---- Stage E：卡内逆序折算 per-partition 末状态梯度 ----
    seq_map = cp_context.seq_map_r2c if cp_context.is_intra else None
    dht_out = correct_terminal(dhm, raw_dht=raw_dht, seq_map_r2c=seq_map)
    return dht_out, {"dhm": dhm, "ag_hm": ag_hm, "e_card": e_card, "p_card": p_card}, True
