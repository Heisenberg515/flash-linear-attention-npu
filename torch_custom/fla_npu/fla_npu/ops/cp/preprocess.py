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
"""

from __future__ import annotations

from ..ascendc import npu_merge_fwd_bwd_kernel, npu_pre_process_fwd_kernel_merged
from .context import CHUNK_SIZE, HEAD_DIM, CPContext


def prepare_hm(k, w, u, g=None, *, gk=None, cu_seqlens, chunk_size: int = CHUNK_SIZE):
    """调用 `pre_process_fwd` 生成各分区摘要。

    Args:
        k: raw key `[1, HK, T, K]`。
        w: WY 表示的 `w` `[1, HV, T, K]`。
        u: WY 表示的 `u` `[1, HV, T, V]`。
        g: base-2 的 chunk 内累积对数衰减 `[1, HV, T]`；与 `gk` 二选一。
        gk: KDA 的 gate `[1, HV, T, K]`；与 `g` 二选一。
        cu_seqlens: 分段边界（host list），允许子区间。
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


def cp_preprocess_fwd(cp_context: CPContext, k, w, u, g=None, *, gk=None,
                      initial_state=None):
    """卡内 CP 前向预处理的高层入口。

    Args:
        cp_context: `build_cp_context` 的返回值。
        k / w / u / g / gk: 见 `prepare_hm`。
        initial_state: 外部初始状态 `[HV, K, V]` 或 `[1, HV, K, V]`；None 表示零状态。

    Returns:
        `(initial_states, cache, used_cp)`：
        - `initial_states [P, HV, K, V]` FP32，直接喂 `chunk_fwd_h`；
        - `cache` 含 `hm`（已吸收 `initial_state`），供反向复用；
        - `used_cp` 表示是否实际切段（`P > 1`）。
    """
    if initial_state is not None and initial_state.dim() == 4:
        initial_state = initial_state[0]
    hm = prepare_hm(k, w, u, g, gk=gk,
                    cu_seqlens=cp_context.intra_cu_seqlens,
                    chunk_size=cp_context.chunk_size)
    states = correct_intra(hm, initial_state=initial_state)
    return states, {"hm": hm}, cp_context.used_cp
