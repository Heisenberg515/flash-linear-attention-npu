"""Auto CP 决策器：给「是否开卡内 CP、切成几段」的**建议**。

最终决定权在框架（F6）；本模块只提供可解释的建议与门槛。

两种模式：

- **标定模式**（存在 `coefs/<soc>.csv`）：用延迟模型 `t̂ = a·d + b·R + c` 预测「不切段」
  与「切段」两条路径的耗时，要求相对收益 > `margin`（默认 5%）才建议开 CP。系数必须在
  目标 SoC 上用 `msprof op` 采 `pre_process_fwd` / `merge` / `fwd_h` / `fwd_o` 拟合，
  **NV 的系数不可复用**。
- **启发式模式**（未标定）：按 `L_cp* ∝ √(B·H·Lc / P)`（`P` = AIC 数）给出每分区 chunk 上限，
  并用「最长序列是否够长到摊掉 CP 固定开销」做门槛。**不做收益预测**（`predicted_gain`
  为 `None`），避免用未标定的数字做决策。

深度定义按 NPU 重写：工作项 `(seq, head)` 分配到 AIC，`d = ceil(Nwork / AIC_NUM) × 单链时长`
作代理，`R = Nwork`。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

CHUNK_SIZE = 64
_COEF_DIR = Path(__file__).resolve().parent / "coefs"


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


def _load_coefs(soc: str):
    """读 `coefs/<soc>.csv`；缺省返回 None（回落启发式）。"""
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


def _predict(coefs, name: str, num_work: int, aic_num: int, chain_us: float) -> float:
    """`t̂ = a·d + b·R + c`，`d = ceil(Nwork / AIC_NUM) × 单链时长`，`R = Nwork`。"""
    a, b, c = coefs[name]
    depth = math.ceil(num_work / max(1, aic_num)) * chain_us
    return a * depth + b * num_work + c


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
    total_chunks = sum(chunks)

    # L_cp* ∝ √(B·H·Lc / P)，取 2 的幂并下限 4（保证多段流水）。
    max_local_chunks = 2 ** round(math.log2(math.sqrt(heads * total_chunks / aic) * 3))
    max_local_chunks = max(max_local_chunks, 4)

    num_partitions = sum(-(-c // max_local_chunks) for c in chunks)
    if num_partitions <= num_seqs:
        return AutoCPAdvice(
            use_cp=False, num_partitions=num_seqs, max_local_chunks=max_local_chunks,
            predicted_gain=None, model="heuristic",
            reason=f"切段后分区数 ({num_partitions}) 不超过序列数 ({num_seqs})，没有并行度收益。")

    coefs = _load_coefs(soc)
    if coefs is None:
        # 未标定：只按「最长序列是否够长」做门槛，不给收益数字。
        min_chunks = 16 if is_train else 128
        use_cp = max(chunks) >= min_chunks
        return AutoCPAdvice(
            use_cp=use_cp, num_partitions=num_partitions if use_cp else num_seqs,
            max_local_chunks=max_local_chunks, predicted_gain=None, model="heuristic",
            reason=(f"未标定（缺 coefs/{soc}.csv）：最长序列 {max(chunks)} chunk "
                    f"{'达到' if use_cp else '未达到'}门槛 {min_chunks}"
                    f"（is_train={is_train}）。"))

    # 标定模式：比较「不切段」与「切段」两条路径的预测耗时。
    # 单链时长 ∝ 该链 chunk 数：切段后最长分区只有 max_local_chunks 个 chunk，
    # 这是 CP 的并行度收益来源；工作项数变多则是它的代价。
    work_plain = num_seqs * heads
    work_cp = num_partitions * heads
    chain_plain = max(chunks) * chunk_us
    chain_cp = max_local_chunks * chunk_us
    try:
        t_plain = _predict(coefs, "plain", work_plain, aic, chain_plain)
        t_cp = (_predict(coefs, "pre_process_fwd", work_cp, aic, chain_cp)
                + _predict(coefs, "merge", work_cp, aic, chain_cp))
    except KeyError as exc:
        raise ValueError(
            f"decide: coefs/{soc}.csv 缺少 {exc.args[0]!r} 行；"
            "需要 plain / pre_process_fwd / merge 三组 (a, b, c)。") from exc

    gain = (t_plain - t_cp) / t_plain if t_plain > 0 else -1.0
    use_cp = gain > margin
    return AutoCPAdvice(
        use_cp=use_cp, num_partitions=num_partitions if use_cp else num_seqs,
        max_local_chunks=max_local_chunks, predicted_gain=gain, model="calibrated",
        reason=(f"预测不切段 {t_plain:.3f} vs 切段 {t_cp:.3f}（相对收益 {gain:+.2%}，"
                f"门槛 {margin:.0%}）。"))
