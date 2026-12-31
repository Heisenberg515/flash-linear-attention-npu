"""MindSpeed / Megatron 的 CP 适配层（训练）。

薄胶水：mcore CP 组、梯度分组与 `dht` 对接（F7）、训练 step 内的 CP 编排调用。
框架包**只在真正调用时** lazy import；`import fla_npu` 不受影响。

责任边界见 [`docs/cp-orchestration.md`](../../docs/cp-orchestration.md) §6。
"""

from __future__ import annotations

from fla_npu.ops.cp import (
    build_cp_context,
    build_inter_context,
    cp_preprocess_fwd,
    cp_preprocess_inter_fwd,
    decide,
)


def resolve_cp_group(mcore=None):
    """F1/F7：从 mcore 的并行状态取 CP 组。

    Args:
        mcore: 已导入的并行状态模块；None 时 lazy import `megatron.core.parallel_state`。

    Raises:
        RuntimeError: 框架包缺失，或没有 `get_context_parallel_group()`。
    """
    if mcore is None:
        try:
            from megatron.core import parallel_state as mcore
        except ImportError as exc:
            raise RuntimeError(
                "integrations.mindspeed.cp_adapter 需要 megatron.core；请在已安装 "
                "Megatron/MindSpeed 的环境调用，或直接用 fla_npu.ops.cp 的细粒度 API。") from exc
    getter = getattr(mcore, "get_context_parallel_group", None)
    if getter is None:
        raise RuntimeError(
            "parallel_state 没有 get_context_parallel_group()；请显式传入 group。")
    return getter()


def build_context(global_cu_seqlens, rank: int, world_size: int, *, group,
                  num_v_heads: int, num_partitions: int = 1):
    """训练侧上下文。

    `num_partitions > 1` 时先按 rank 均分（跨卡），再在卡内切段。
    **inter+intra 当前未实现**（需要卡级 `(h, M)` 聚合算子），此时只做跨卡或只做卡内。
    """
    if num_partitions > 1 and world_size > 1:
        raise NotImplementedError(
            "inter+intra CP 需要卡级 (h, M) 聚合算子（aggregate_hm），当前未实现；"
            "请只用纯跨卡（num_partitions=1）或纯卡内（world_size=1）。")
    if world_size > 1:
        return build_inter_context(global_cu_seqlens, rank, world_size, group=group,
                                   num_v_heads=num_v_heads)
    return build_cp_context(global_cu_seqlens, num_v_heads, num_partitions=num_partitions)


def preprocess(cp_context, k, w, u, g=None, *, gk=None, initial_state=None,
               decay_threshold=None, warmup_chunks=None, comm=None):
    """调库内 CP 前向预处理，返回 `(states, cache, used_cp)`。

    训练 step 的 fwd/bwd 必须得到同一决策，因此 `decay_threshold` / `warmup_chunks`
    应按 **step** 而非 pass 给定。
    """
    if cp_context.is_inter:
        return cp_preprocess_inter_fwd(cp_context, k, w, u, g, gk=gk,
                                       initial_state=initial_state, comm=comm)
    return cp_preprocess_fwd(cp_context, k, w, u, g, gk=gk, initial_state=initial_state,
                             decay_threshold=decay_threshold, warmup_chunks=warmup_chunks)


def advise(num_chunks, num_v_heads: int, *, is_train: bool = True, **kwargs):
    """F6：训练口径的 CP 建议；**最终决定权在框架**。"""
    return decide(num_chunks, num_v_heads, is_train=is_train, **kwargs)
