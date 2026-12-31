"""vLLM-Ascend 的 CP 适配层（推理 prefill）。

薄胶水：把框架侧的 group / 切分 / padding / state 对接翻译成 `fla_npu.ops.cp` 的调用。
框架包**只在真正调用时** lazy import；`import fla_npu` 不受影响。

框架侧也可以完全不用本模块——直接调 `fla_npu.ops.cp` 的细粒度机制 API 自己写胶水。

责任边界见 [`docs/cp-orchestration.md`](../../docs/cp-orchestration.md) §6。
"""

from __future__ import annotations

from fla_npu.ops.cp import (
    build_inter_context,
    cp_preprocess_inter_fwd,
    decide,
)

# F5：图捕获约束。库内的切段决策是 host 侧 Python 逻辑，必须在捕获之外完成；
# 捕获内只允许走已定型的 CP 路径（切段结果缓存在 CPContext 里）。
CAPTURE_CONTRACT = (
    "build_inter_context / decide 必须在 aclgraph capture 之外调用；"
    "capture 内只允许调用 cp_preprocess_inter_fwd（纯张量运算 + 一次 all-gather）。"
)


def resolve_cp_group(parallel_state=None):
    """F1：从 vLLM-Ascend 的 `parallel_state` 取 CP group。

    Args:
        parallel_state: 已导入的 `parallel_state` 模块；None 时 lazy import `vllm_ascend`。

    Returns:
        框架的 CP 进程组；库内只接收、不创建、不销毁。

    Raises:
        RuntimeError: 框架包缺失，或 `parallel_state` 没有 `get_cp_group()`。
    """
    if parallel_state is None:
        try:
            from vllm_ascend.distributed import parallel_state as ps
        except ImportError as exc:
            raise RuntimeError(
                "integrations.vllm_ascend.cp_adapter 需要 vllm_ascend；请在已安装 "
                "vLLM-Ascend 的环境调用，或直接用 fla_npu.ops.cp 的细粒度 API。") from exc
        parallel_state = ps
    getter = getattr(parallel_state, "get_cp_group", None)
    if getter is None:
        raise RuntimeError("parallel_state 没有 get_cp_group()；请显式传入 group。")
    return getter()


def padded_length(total_tokens: int, world_size: int) -> int:
    """F2：padding 到 `world_size` 整数倍后的长度（**padding 本身由框架完成**）。"""
    if world_size <= 0:
        raise ValueError("world_size must be positive.")
    return -(-int(total_tokens) // int(world_size)) * int(world_size)


def local_range(total_tokens: int, rank: int, world_size: int) -> tuple[int, int]:
    """F2/F3：contiguous partition 下本卡的 token 区间 `[start, end)`。

    要求 `total_tokens % world_size == 0`；不满足时抛错——padding 是框架侧职责。
    """
    total = int(total_tokens)
    world = int(world_size)
    if total % world != 0:
        raise ValueError(
            f"全局 token 数 ({total}) 必须能被 world_size ({world}) 整除；"
            f"请先 padding 到 {padded_length(total, world)}。")
    part = total // world
    return part * int(rank), part * (int(rank) + 1)


def build_context(global_cu_seqlens, rank: int, world_size: int, *, group,
                  num_v_heads: int):
    """按框架给的 group / rank 构造跨卡 CP 上下文（本卡分段 + `pre/post_num_ranks`）。"""
    return build_inter_context(global_cu_seqlens, rank, world_size, group=group,
                               num_v_heads=num_v_heads)


def preprocess(cp_context, k, w, u, g=None, *, gk=None, initial_state=None, comm=None):
    """调库内跨卡三阶段，返回 `(states, cache, used_cp)`。

    `states [N_local, HV, K, V]` 直接喂 `chunk_fwd_h` 的 `initial_state`。
    """
    return cp_preprocess_inter_fwd(cp_context, k, w, u, g, gk=gk,
                                   initial_state=initial_state, comm=comm)


def advise(num_chunks, num_v_heads: int, **kwargs):
    """F6：把 batch 组成喂给 `decide`，拿到建议；**最终决定权在框架**。"""
    return decide(num_chunks, num_v_heads, **kwargs)
