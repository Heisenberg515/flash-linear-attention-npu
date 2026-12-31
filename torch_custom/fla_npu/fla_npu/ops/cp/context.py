"""CP 上下文：卡内（intra-card）切段与跨卡（inter-card）拓扑。

- 卡内：把本地打包窗口的每个序列按 chunk 对齐切成若干分区，分区边界同时作为
  `pre_process_fwd`、主算子 `cu_seqlens` 与 canonical chunk 索引的分段依据。
- 跨卡：把全局打包窗口按 rank 均分（contiguous partition），导出本卡的分段与
  `pre/post_num_ranks` 拓扑；由 `build_inter_context` 负责。
"""

from __future__ import annotations

from dataclasses import dataclass, field

CHUNK_SIZE = 64
HEAD_DIM = 128


@dataclass
class CPContext:
    """CP 编排上下文。

    卡内字段（`build_cp_context` 产出）：
        cu_seqlens: 本地打包窗口的原始分段（`[0, ..., T]`，长度即 token 数）。
        intra_cu_seqlens: 卡内切段后的分段，供 `pre_process_fwd` 与主算子使用。
        num_v_heads: value head 数 `HV`。
        num_partitions: 切段后的分区总数。
        seq_map_r2c: 每个原始序列对应的分区区间 `[start, end)`（左闭右开）。
        ht_mask: 该分区是否为其所属序列的最后一个分区（正向不需要它的摘要）。
        chunk_size: chunk 长度，CP 三算子固定 64。
        used_cp: 是否实际启用 CP（分区数 > 1 时为 True）。

    跨卡字段（`build_inter_context` / `build_dual_context` 产出）：
        is_inter: 是否跨卡 CP。
        is_intra: 是否卡内切段。`is_inter=False, is_intra=True` 为纯卡内，
            `is_inter=True, is_intra=False` 为纯跨卡，两者皆 True 为 Dual CP。
        group: 调用方传入的进程组；库内不创建、不持有、不销毁。
        rank: 本卡在 group 内的 rank。
        world_size: group 大小。
        pre_num_ranks: 与本卡**首个本地序列**同属一个文档、且排在本卡之前的卡数。
        post_num_ranks: 与本卡**末个本地序列**同属一个文档、且排在本卡之后的卡数。
        is_first_rank: 本卡是否为其首个本地序列所属文档的首卡。
        is_last_rank: 本卡是否为其末个本地序列所属文档的末卡。
    """

    cu_seqlens: list[int]
    intra_cu_seqlens: list[int]
    num_v_heads: int
    num_partitions: int
    seq_map_r2c: list[int] = field(default_factory=list)
    ht_mask: list[bool] = field(default_factory=list)
    chunk_size: int = CHUNK_SIZE
    used_cp: bool = False
    is_inter: bool = False
    is_intra: bool = False
    group: object | None = None
    rank: int = 0
    world_size: int = 1
    pre_num_ranks: int = 0
    post_num_ranks: int = 0
    is_first_rank: bool = True
    is_last_rank: bool = True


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


def _split_all(cu: list[int], num_partitions: int, chunk_size: int):
    """把每条序列各自按 chunk 对齐切成至多 `num_partitions` 段。

    Returns:
        `(intra_cu_seqlens, seq_map_r2c, ht_mask)`：`intra_cu_seqlens` 连续铺满 `[0, cu[-1]]`，
        `seq_map_r2c` 是每条序列的分区区间 `[start, end)`（成对展平），
        `ht_mask[i]` 表示分区 `i` 是其所属序列的最后一个分区。
    """
    intra: list[int] = [0]
    seq_map_r2c: list[int] = []
    ht_mask: list[bool] = []
    for i in range(len(cu) - 1):
        bos, eos = cu[i], cu[i + 1]
        cuts = _split_segment(bos, eos, num_partitions, chunk_size)
        start = len(intra) - 1
        for j in range(len(cuts) - 1):
            if cuts[j + 1] > cuts[j]:
                intra.append(cuts[j + 1])
                ht_mask.append(j == len(cuts) - 2)
        if len(intra) - 1 == start:  # 空序列也占一个分区位，保持索引对齐
            intra.append(eos)
            ht_mask.append(True)
        seq_map_r2c += [start, len(intra) - 1]
    return intra, seq_map_r2c, ht_mask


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

    intra, seq_map_r2c, ht_mask = _split_all(cu, int(num_partitions), int(chunk_size))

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
        is_intra=True,
    )


def build_inter_context(
    global_cu_seqlens,
    rank: int,
    world_size: int,
    *,
    group=None,
    num_v_heads: int = 1,
    chunk_size: int = CHUNK_SIZE,
) -> CPContext:
    """构造跨卡（纯 inter）CP 上下文：contiguous partition 下的本卡分段与 rank 拓扑。

    全局打包窗口按 token 均分给 `world_size` 张卡（`part_len = total // world_size`），
    本卡持有 `[rank * part_len, (rank + 1) * part_len)`。本卡窗口可能横跨多个文档，
    因此 `cu_seqlens` 是**把全局边界裁剪到本卡区间后**得到的本地分段。

    Args:
        global_cu_seqlens: **全局**打包窗口分段（`[0, ..., total]`），各卡必须一致。
        rank: 本卡在 group 内的 rank。
        world_size: group 大小（>= 2）。
        group: 调用方传入的进程组；库内不创建、不持有、不销毁。
        num_v_heads: value head 数 `HV`。
        chunk_size: chunk 长度，CP 三算子固定 64。

    Returns:
        `CPContext`，`is_inter=True`、`used_cp=True`；`cu_seqlens` 是本卡分段，
        `pre_num_ranks` / `post_num_ranks` 给出跨卡折叠的窗口。

    Raises:
        ValueError: 分段非法、`world_size < 2`、`rank` 越界、全局 token 数不能被
            `world_size` 整除（**padding 是框架侧职责，库内不做**）。
    """
    cu = [int(x) for x in global_cu_seqlens]
    if len(cu) < 2:
        raise ValueError("build_inter_context: global_cu_seqlens needs at least two entries.")
    if cu[0] != 0:
        raise ValueError(f"build_inter_context: global_cu_seqlens must start at 0, got {cu[0]}.")
    if any(cu[i + 1] < cu[i] for i in range(len(cu) - 1)):
        raise ValueError("build_inter_context: global_cu_seqlens must be non-decreasing.")
    if int(num_v_heads) <= 0:
        raise ValueError("build_inter_context: num_v_heads must be positive.")
    if int(chunk_size) != CHUNK_SIZE:
        raise ValueError(
            f"build_inter_context: CP operators require chunk_size={CHUNK_SIZE}, "
            f"got {chunk_size}.")

    world = int(world_size)
    r = int(rank)
    if world < 2:
        raise ValueError(f"build_inter_context: inter-card CP needs world_size >= 2, got {world}.")
    if not 0 <= r < world:
        raise ValueError(f"build_inter_context: rank must be in [0, {world}), got {r}.")

    total = cu[-1]
    if total % world != 0:
        raise ValueError(
            f"build_inter_context: 全局 token 数 ({total}) 必须能被 world_size ({world}) 整除；"
            "padding 到 world_size 的整数倍是框架侧职责。")

    part_len = total // world
    rank_start = part_len * r
    rank_end = rank_start + part_len

    # 本卡窗口覆盖的全局序列区间：首个「结束位置 > rank_start」的序列，
    # 到末个「起始位置 < rank_end」的序列。
    ends = cu[1:]
    starts = cu[:-1]
    start_seq_idx = sum(1 for e in ends if e <= rank_start)
    end_seq_idx = sum(1 for s in starts if s < rank_end)
    if start_seq_idx > end_seq_idx:
        raise ValueError(
            f"build_inter_context: rank {r} 的窗口 [{rank_start}, {rank_end}) 不覆盖任何序列。")

    local: list[int] = []
    for x in cu[start_seq_idx:end_seq_idx + 1]:
        y = min(max(x, rank_start), rank_end) - rank_start
        if not local or local[-1] != y:
            local.append(y)
    if len(local) < 2:
        local = [0, rank_end - rank_start]

    first_seq_global_start = cu[start_seq_idx]
    last_seq_global_end = cu[end_seq_idx]
    first_rank_of_first_seq = first_seq_global_start // part_len
    last_rank_of_last_seq = (last_seq_global_end - 1) // part_len

    return CPContext(
        cu_seqlens=local,
        intra_cu_seqlens=local,
        num_v_heads=int(num_v_heads),
        num_partitions=len(local) - 1,
        seq_map_r2c=list(range(len(local))),
        ht_mask=[True] * (len(local) - 1),
        chunk_size=int(chunk_size),
        used_cp=True,
        is_inter=True,
        is_intra=False,
        group=group,
        rank=r,
        world_size=world,
        pre_num_ranks=r - first_rank_of_first_seq,
        post_num_ranks=last_rank_of_last_seq - r,
        is_first_rank=(r == first_rank_of_first_seq),
        is_last_rank=(r == last_rank_of_last_seq),
    )


def build_dual_context(
    global_cu_seqlens,
    rank: int,
    world_size: int,
    *,
    group=None,
    num_v_heads: int = 1,
    num_partitions: int = 2,
    chunk_size: int = CHUNK_SIZE,
) -> CPContext:
    """构造 Dual CP（跨卡 + 卡内同时开）上下文。

    先按 `build_inter_context` 的 contiguous partition 把全局窗口均分到各卡，再把本卡的
    **每条本地序列**按 chunk 对齐切成至多 `num_partitions` 段。产出的
    `intra_cu_seqlens` 连续铺满本卡窗口，可直接喂 `pre_process_fwd` 与主算子。

    Args:
        global_cu_seqlens: **全局**打包窗口分段（`[0, ..., total]`），各卡必须一致。
        rank: 本卡在 group 内的 rank。
        world_size: group 大小（>= 2）。
        group: 调用方传入的进程组；库内不创建、不持有、不销毁。
        num_v_heads: value head 数 `HV`。
        num_partitions: 每条本地序列期望的卡内分区数；实际分区数不超过该序列的 chunk 数。
        chunk_size: chunk 长度，CP 三算子固定 64。

    Returns:
        `CPContext`，`is_inter=True`、`is_intra=True`、`used_cp=True`。
    """
    inter = build_inter_context(
        global_cu_seqlens, rank, world_size, group=group,
        num_v_heads=num_v_heads, chunk_size=chunk_size)
    intra, seq_map_r2c, ht_mask = _split_all(
        inter.cu_seqlens, int(num_partitions), int(chunk_size))
    return CPContext(
        cu_seqlens=inter.cu_seqlens,
        intra_cu_seqlens=intra,
        num_v_heads=inter.num_v_heads,
        num_partitions=len(intra) - 1,
        seq_map_r2c=seq_map_r2c,
        ht_mask=ht_mask,
        chunk_size=inter.chunk_size,
        used_cp=True,
        is_inter=True,
        is_intra=True,
        group=group,
        rank=inter.rank,
        world_size=inter.world_size,
        pre_num_ranks=inter.pre_num_ranks,
        post_num_ranks=inter.post_num_ranks,
        is_first_rank=inter.is_first_rank,
        is_last_rank=inter.is_last_rank,
    )
