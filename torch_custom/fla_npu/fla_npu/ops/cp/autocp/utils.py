"""Auto CP 的候选枚举与系数表工具。

`decision.py` 只负责「给建议」；这里放两件与策略无关的机制：

- **wave 边界候选**：每分区 chunk 上限 `max_local_chunks` 的候选集合。切段的收益来自
  「最长分区变短」，代价来自「工作项变多 + merge 启动次数变多」，两者随
  `max_local_chunks` 单调方向相反，因此需要枚举候选再比较，而不是只取一个启发式值。
- **系数表读取**：`coefs/<soc>.csv` 的解析与校验，缺省返回 `None`（回落启发式）。
"""

from __future__ import annotations

import math
from pathlib import Path

CHUNK_SIZE = 64
MIN_LOCAL_CHUNKS = 4
_COEF_DIR = Path(__file__).resolve().parent / "coefs"


def heuristic_local_chunks(num_chunks, *, aic_num: int = 28, num_v_heads: int = 1) -> int:
    """`L_cp* ∝ √(B·H·Lc / P)`：取 2 的幂并下限 `MIN_LOCAL_CHUNKS`（保证多段流水）。

    `B·H` 用 `HV × 总 chunk 数` 近似（`P` = AIC 数）。这是未标定模式下唯一的候选，也是标定
    模式候选集合里的一项。
    """
    total = sum(int(c) for c in num_chunks)
    value = 2 ** round(math.log2(
        math.sqrt(max(1, int(num_v_heads)) * total / max(1, int(aic_num))) * 3))
    return max(value, MIN_LOCAL_CHUNKS)


def candidate_local_chunks(num_chunks, *, aic_num: int = 28, num_v_heads: int = 1):
    """每分区 chunk 上限的候选集合（wave 边界）。

    候选来自两处：启发式 `heuristic_local_chunks` 给出的值，以及覆盖
    `[MIN_LOCAL_CHUNKS, max(num_chunks)]` 的 2 的幂。启发式值不一定落在 2 的幂上，
    因此两者取并集后按升序返回；超过最长序列的候选没有意义，直接截掉。

    Args:
        num_chunks: 每个序列的 chunk 数（host list）。
        aic_num: 目标 SoC 的 AIC 数。
        num_v_heads: value head 数 `HV`。

    Returns:
        升序去重的候选列表；`num_chunks` 为空时返回空列表。
    """
    chunks = [int(x) for x in num_chunks]
    if not chunks:
        return []
    longest = max(chunks)
    candidates = {heuristic_local_chunks(chunks, aic_num=aic_num, num_v_heads=num_v_heads)}
    value = MIN_LOCAL_CHUNKS
    while value <= longest:
        candidates.add(value)
        value *= 2
    return sorted(c for c in candidates if c <= max(longest, MIN_LOCAL_CHUNKS))


def split_partitions(num_chunks, max_local_chunks: int) -> int:
    """按每分区 chunk 上限切出的分区总数（每条序列独立向上取整）。"""
    limit = max(1, int(max_local_chunks))
    return sum(-(-int(c) // limit) for c in num_chunks)


def load_coefs(soc: str):
    """读 `coefs/<soc>.csv`；缺省或全部非法时返回 None（回落启发式）。

    CSV 形如 `op,a,b,c`，`#` 开头为注释；每行必须正好 4 列且后三列可解析为 float。
    """
    path = _COEF_DIR / f"{soc}.csv"
    if not path.is_file():
        return None
    coefs: dict[str, tuple[float, float, float]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        try:
            coefs[parts[0]] = (float(parts[1]), float(parts[2]), float(parts[3]))
        except ValueError:
            continue
    return coefs or None
