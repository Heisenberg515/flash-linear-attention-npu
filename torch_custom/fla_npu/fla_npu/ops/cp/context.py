"""CP 上下文与卡内切段。

M1 只实现卡内（intra-card）切段：把本地打包窗口的每个序列按 chunk 对齐切成若干分区，
分区边界同时作为 `pre_process_fwd`、主算子 `cu_seqlens` 与 canonical chunk 索引的分段依据。
跨卡（inter-card）拓扑在后续里程碑补齐。
"""

from __future__ import annotations

from dataclasses import dataclass, field

CHUNK_SIZE = 64
HEAD_DIM = 128


@dataclass
class CPContext:
    """卡内 CP 的编排上下文。

    Attributes:
        cu_seqlens: 本地打包窗口的原始分段（`[0, ..., T]`，长度即 token 数）。
        intra_cu_seqlens: 卡内切段后的分段，供 `pre_process_fwd` 与主算子使用。
        num_v_heads: value head 数 `HV`。
        num_partitions: 切段后的分区总数。
        seq_map_r2c: 每个原始序列对应的分区区间 `[start, end)`（左闭右开）。
        ht_mask: 该分区是否为其所属序列的最后一个分区（正向不需要它的摘要）。
        chunk_size: chunk 长度，CP 三算子固定 64。
        used_cp: 是否实际启用 CP（分区数 > 1 时为 True）。
    """

    cu_seqlens: list[int]
    intra_cu_seqlens: list[int]
    num_v_heads: int
    num_partitions: int
    seq_map_r2c: list[int] = field(default_factory=list)
    ht_mask: list[bool] = field(default_factory=list)
    chunk_size: int = CHUNK_SIZE
    used_cp: bool = False


def _split_segment(bos: int, eos: int, parts: int, chunk_size: int) -> list[int]:
    """把 `[bos, eos)` 按 chunk 对齐切成至多 `parts` 段，返回分段边界（含两端）。"""
    length = eos - bos
    if length <= 0:
        return [bos, eos]
    n_chunks = (length + chunk_size - 1) // chunk_size
    parts = max(1, min(parts, n_chunks))
    base, rem = divmod(n_chunks, parts)
    cuts = [bos]
    pos = bos
    for i in range(parts):
        take = base + (1 if i < rem else 0)
        pos += take * chunk_size
        cuts.append(min(pos, eos))
    cuts[-1] = eos
    return cuts


def build_cp_context(
    cu_seqlens,
    num_v_heads: int,
    *,
    num_partitions: int = 1,
    chunk_size: int = CHUNK_SIZE,
) -> CPContext:
    """构造卡内 CP 上下文。

    Args:
        cu_seqlens: 本地打包窗口分段，必须从 0 开始、单调不减。
        num_v_heads: value head 数 `HV`。
        num_partitions: 每个序列期望的分区数；实际分区数不超过该序列的 chunk 数。
        chunk_size: chunk 长度，CP 三算子固定 64。

    Returns:
        `CPContext`；`num_partitions <= 1` 时 `used_cp=False` 且不切段。

    Raises:
        ValueError: `cu_seqlens` 非法、`num_v_heads` 非正或 `chunk_size` 不为 64。
    """
    cu = [int(x) for x in cu_seqlens]
    if len(cu) < 2:
        raise ValueError("build_cp_context: cu_seqlens needs at least two entries.")
    if cu[0] != 0:
        raise ValueError(f"build_cp_context: cu_seqlens must start at 0, got {cu[0]}.")
    if any(cu[i + 1] < cu[i] for i in range(len(cu) - 1)):
        raise ValueError("build_cp_context: cu_seqlens must be non-decreasing.")
    if int(num_v_heads) <= 0:
        raise ValueError("build_cp_context: num_v_heads must be positive.")
    if int(chunk_size) != CHUNK_SIZE:
        raise ValueError(
            f"build_cp_context: CP operators require chunk_size={CHUNK_SIZE}, "
            f"got {chunk_size}.")

    intra: list[int] = [0]
    seq_map_r2c: list[int] = []
    ht_mask: list[bool] = []
    for i in range(len(cu) - 1):
        bos, eos = cu[i], cu[i + 1]
        cuts = _split_segment(bos, eos, int(num_partitions), int(chunk_size))
        start = len(intra) - 1
        for j in range(len(cuts) - 1):
            if cuts[j + 1] > cuts[j]:
                intra.append(cuts[j + 1])
                ht_mask.append(j == len(cuts) - 2)
        if len(intra) - 1 == start:  # 空序列也占一个分区位，保持索引对齐
            intra.append(eos)
            ht_mask.append(True)
        seq_map_r2c += [start, len(intra) - 1]

    num_partitions_total = len(intra) - 1
    return CPContext(
        cu_seqlens=cu,
        intra_cu_seqlens=intra,
        num_v_heads=int(num_v_heads),
        num_partitions=num_partitions_total,
        seq_map_r2c=seq_map_r2c,
        ht_mask=ht_mask,
        chunk_size=int(chunk_size),
        used_cp=num_partitions_total > len(cu) - 1,
    )
