"""Auto CP 决策器：给「是否开卡内 CP、切成几段」的**建议**。

最终决定权在框架（F6）；本模块只提供可解释的建议与门槛。

两种模式：

- **标定模式**（存在 `coefs/<soc>.csv`）：用延迟模型 `t̂ = a·d + b·R + c` 预测「不切段」
  与「切段」两条路径的耗时，要求相对收益 > `margin`（默认 5%）才建议开 CP。两条路径都算
  `fwd_h` + `fwd_o`，切段路径再加 `pre_process_fwd` 与卡内折叠的 `(P-1)` 次 `merge`。
  系数必须在目标 SoC 上采 `pre_process_fwd` / `merge` / `fwd_h` / `fwd_o` 拟合
  （`examples/cp_autocp_calib.py`，wall clock 含启动开销），**NV 的系数不可复用**。
  标定模式下会**枚举 wave 边界候选**（每分区 chunk 上限），取预测收益最大的那个。
- **启发式模式**（未标定）：按 `L_cp* ∝ √(B·H·Lc / P)`（`P` = AIC 数）给出每分区 chunk 上限，
  并用「最长序列是否够长到摊掉 CP 固定开销」做门槛。**不做收益预测**（`predicted_gain`
  为 `None`），避免用未标定的数字做决策。

深度定义按 NPU 重写：工作项 `(seq, head)` 分配到 AIC，`d = ceil(Nwork / AIC_NUM) × 单链时长`
作代理，`R = Nwork`。

候选枚举与系数表读取见 [`utils.py`](utils.py)。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .utils import (
    CHUNK_SIZE,
    candidate_local_chunks,
    heuristic_local_chunks,
    load_coefs,
    split_partitions,
)


@dataclass
class AutoCPAdvice:
    """决策建议。

    Attributes:
        use_cp: 是否建议开卡内 CP。
        num_partitions: 建议的分区总数（`use_cp=False` 时等于序列数）。
        max_local_chunks: 每分区 chunk 上限。
        predicted_gain: 标定模式下的预测相对收益（`>0` 表示开 CP 更快）；启发式模式为 None。
        model: `"calibrated"` 或 `"heuristic"`。
        reason: 决策理由（便于框架侧记录与回溯）。
    """

    use_cp: bool
    num_partitions: int
    max_local_chunks: int
    predicted_gain: float | None
    model: str
    reason: str


def _predict(coefs, name: str, num_work: int, aic_num: int, chain_us: float) -> float:
    """`t̂ = a·d + b·R + c`，`d = ceil(Nwork / AIC_NUM) × 单链时长`，`R = Nwork`。"""
    a, b, c = coefs[name]
    depth = math.ceil(num_work / max(1, aic_num)) * chain_us
    return a * depth + b * num_work + c


def _times(coefs, num_chunks, heads: int, aic: int, num_partitions: int,
           max_local_chunks: int, chunk_us: float):
    """预测 `(不切段耗时, 切段耗时)`，单位 us。"""
    num_seqs = len(num_chunks)
    work_plain = num_seqs * heads
    work_cp = num_partitions * heads
    chain_plain = max(num_chunks) * chunk_us
    chain_cp = max_local_chunks * chunk_us
    # 卡内折叠第 j 段要折 j 行，链长取平均行数；共 (P-1) 次 merge 启动。
    merge_chain = max(1, num_partitions // 2)
    t_plain = (_predict(coefs, "fwd_h", work_plain, aic, chain_plain)
               + _predict(coefs, "fwd_o", work_plain, aic, chain_plain))
    t_cp = (_predict(coefs, "pre_process_fwd", work_cp, aic, chain_cp)
            + _predict(coefs, "fwd_h", work_cp, aic, chain_cp)
            + _predict(coefs, "fwd_o", work_cp, aic, chain_cp)
            + (num_partitions - 1) * _predict(coefs, "merge", heads, aic, merge_chain))
    return t_plain, t_cp


def decide(num_chunks, num_v_heads: int, *, aic_num: int = 28, chunk_size: int = CHUNK_SIZE,
           is_train: bool = False, margin: float = 0.05, soc: str = "ascend950",
           chunk_us: float = 1.0) -> AutoCPAdvice:
    """给出卡内 CP 的建议。

    Args:
        num_chunks: 每个序列的 chunk 数（host list）。
        num_v_heads: value head 数 `HV`。
        aic_num: 目标 SoC 的 AIC 数（Ascend950 为 28）。
        chunk_size: chunk 长度，固定 64。
        is_train: 训练 step 的 fwd/bwd 必须得到同一决策，因此按 step 而非 pass 取口径。
        margin: 标定模式下的收益门槛（默认 5%）。
        soc: 系数文件名（`coefs/<soc>.csv`）。
        chunk_us: 单 chunk 时长代理（标定模式下用于折算单链时长；单链时长 ∝ 该链 chunk 数）。

    Returns:
        `AutoCPAdvice`。
    """
    chunks = [int(x) for x in num_chunks]
    if not chunks or any(c <= 0 for c in chunks):
        raise ValueError("decide: num_chunks 必须是非空正整数列表。")
    if int(num_v_heads) <= 0:
        raise ValueError("decide: num_v_heads must be positive.")
    if int(aic_num) <= 0:
        raise ValueError("decide: aic_num must be positive.")
    if int(chunk_size) != CHUNK_SIZE:
        raise ValueError(f"decide: CP operators require chunk_size={CHUNK_SIZE}, got {chunk_size}.")

    heads = int(num_v_heads)
    aic = int(aic_num)
    num_seqs = len(chunks)
    heuristic = heuristic_local_chunks(chunks, aic_num=aic, num_v_heads=heads)

    coefs = load_coefs(soc)
    if coefs is None:
        # 未标定：只按「最长序列是否够长」做门槛，不给收益数字。
        num_partitions = split_partitions(chunks, heuristic)
        if num_partitions <= num_seqs:
            return AutoCPAdvice(
                use_cp=False, num_partitions=num_seqs, max_local_chunks=heuristic,
                predicted_gain=None, model="heuristic",
                reason=f"切段后分区数 ({num_partitions}) 不超过序列数 ({num_seqs})，没有并行度收益。")
        min_chunks = 16 if is_train else 128
        use_cp = max(chunks) >= min_chunks
        return AutoCPAdvice(
            use_cp=use_cp, num_partitions=num_partitions if use_cp else num_seqs,
            max_local_chunks=heuristic, predicted_gain=None, model="heuristic",
            reason=(f"未标定（缺 coefs/{soc}.csv）：最长序列 {max(chunks)} chunk "
                    f"{'达到' if use_cp else '未达到'}门槛 {min_chunks}"
                    f"（is_train={is_train}）。"))

    # 标定模式：枚举 wave 边界候选，取预测收益最大的那个。
    best = None
    tried = 0
    for limit in candidate_local_chunks(chunks, aic_num=aic, num_v_heads=heads):
        parts = split_partitions(chunks, limit)
        if parts <= num_seqs:
            continue
        tried += 1
        try:
            t_plain, t_cp = _times(coefs, chunks, heads, aic, parts, limit, chunk_us)
        except KeyError as exc:
            raise ValueError(
                f"decide: coefs/{soc}.csv 缺少 {exc.args[0]!r} 行；"
                "需要 pre_process_fwd / merge / fwd_h / fwd_o 四组 (a, b, c)。") from exc
        gain = (t_plain - t_cp) / t_plain if t_plain > 0 else -1.0
        if best is None or gain > best[0]:
            best = (gain, limit, parts, t_plain, t_cp)

    if best is None:
        return AutoCPAdvice(
            use_cp=False, num_partitions=num_seqs, max_local_chunks=heuristic,
            predicted_gain=None, model="calibrated",
            reason="所有 wave 边界候选切出的分区数都不超过序列数，没有并行度收益。")

    gain, limit, parts, t_plain, t_cp = best
    use_cp = gain > margin
    return AutoCPAdvice(
        use_cp=use_cp, num_partitions=parts if use_cp else num_seqs,
        max_local_chunks=limit, predicted_gain=gain, model="calibrated",
        reason=(f"枚举 {tried} 个 wave 边界候选，最优每分区 {limit} chunk（分区数 {parts}）："
                f"预测不切段 {t_plain:.1f} us vs 切段 {t_cp:.1f} us"
                f"（相对收益 {gain:+.2%}，门槛 {margin:.0%}）。"))
