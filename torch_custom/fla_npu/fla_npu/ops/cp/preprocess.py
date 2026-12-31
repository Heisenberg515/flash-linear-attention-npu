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
表示丢弃窗口起点之前的状态贡献；`K` 由 `warmup_chunks` 按衰减阈值给出。截断窗口之间
存在空隙，而 `pre_process_fwd` 的 `cu_seqlens` 必须连续铺满（实测带空隙会算错），
因此截断模式会把各分区保留的尾部窗口拼接成连续张量后一次调用。
"""

from __future__ import annotations

import torch

from ..ascendc import npu_merge_fwd_bwd_kernel, npu_pre_process_fwd_kernel_merged
from .context import CHUNK_SIZE, HEAD_DIM, CPContext
from .decay import warmup_chunks as compute_warmup_chunks


def prepare_hm(k, w, u, g=None, *, gk=None, cu_seqlens, chunk_size: int = CHUNK_SIZE):
    """调用 `pre_process_fwd` 生成各分区摘要。

    Args:
        k: raw key `[1, HK, T, K]`。
        w: WY 表示的 `w` `[1, HV, T, K]`。
        u: WY 表示的 `u` `[1, HV, T, V]`。
        g: base-2 的 chunk 内累积对数衰减 `[1, HV, T]`；与 `gk` 二选一。
        gk: KDA 的 gate `[1, HV, T, K]`；与 `g` 二选一。
        cu_seqlens: 分段边界（host list），必须连续铺满或为单个子区间。
        chunk_size: chunk 长度，固定 64。

    Returns:
        `hm [Nseq, HV, K, V+K]` FP32。
    """
    return npu_pre_process_fwd_kernel_merged(
        k, w, u, g, gk=gk, cu_seqlens=[int(x) for x in cu_seqlens],
        chunk_size=chunk_size)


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


def _prepare_truncated(k, w, u, g, intra, warmup, ht_mask, chunk_size: int):
    """截断模式：把各分区保留的尾部窗口拼接成连续张量后一次调用。

    `pre_process_fwd` 的 `cu_seqlens` 必须连续铺满（带空隙会算错），而截断窗口之间必然
    有空隙，因此先把保留的 token 段拼接成一个连续窗口再调用；拼接只复制保留部分，代价远
    小于逐分区多次调用的固定开销。截断行 `M` 置 0，段尾分区不计算。
    """
    num_partitions = len(intra) - 1
    hm = torch.zeros(num_partitions, g.shape[1], HEAD_DIM, 2 * HEAD_DIM,
                     dtype=torch.float32, device=g.device)
    rows = []
    for j in range(num_partitions):
        if ht_mask[j]:
            continue  # 段尾分区的摘要正向用不到，保持 0（merge 不会读到它）
        bos, eos = int(intra[j]), int(intra[j + 1])
        keep = warmup[j]
        rows.append((j, max(bos, eos - keep * chunk_size), eos,
                     keep < _partition_chunks(intra, j, chunk_size)))
    if not rows:
        return hm

    k_c = torch.cat([k[:, :, a:b, :] for _, a, b, _ in rows], dim=2)
    w_c = torch.cat([w[:, :, a:b, :] for _, a, b, _ in rows], dim=2)
    u_c = torch.cat([u[:, :, a:b, :] for _, a, b, _ in rows], dim=2)
    g_c = torch.cat([g[:, :, a:b] for _, a, b, _ in rows], dim=2)
    cu_c = [0]
    for _, a, b, _ in rows:
        cu_c.append(cu_c[-1] + (b - a))

    packed = prepare_hm(k_c, w_c, u_c, g_c, cu_seqlens=cu_c, chunk_size=chunk_size)
    for idx, (j, _a, _b, truncated) in enumerate(rows):
        row = packed[idx]
        if truncated:
            v_dim = row.shape[-1] - row.shape[-2]
            row[:, :, v_dim:] = 0  # 截断：丢弃窗口起点之前的状态贡献
        hm[j].copy_(row)
    return hm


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
        hm = _prepare_truncated(k, w, u, g, intra, warmup_chunks,
                                cp_context.ht_mask, chunk)
    else:
        hm = prepare_hm(k, w, u, g, gk=gk, cu_seqlens=intra, chunk_size=chunk)

    states = correct_intra(hm, initial_state=initial_state)
    return states, {"hm": hm, "warmup_chunks": warmup_chunks}, cp_context.used_cp
