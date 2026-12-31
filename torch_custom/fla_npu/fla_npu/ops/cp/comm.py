"""跨卡通信（可注入实现）。

硬约束：
- `torch.distributed` **只在真正发起通信时** lazy import，不进 `import fla_npu` 的依赖面；
- 库内**不建组、不管 group 生命周期**，group 由调用方（框架 / 适配层）传入；
- 通信实现可注入（`comm`），框架可以用自己的通信层整体替换。
"""

from __future__ import annotations

import torch


def _dist():
    """延迟导入 `torch.distributed`：只有真正走跨卡 CP 时才需要它。"""
    import torch.distributed as dist

    return dist


def all_gather_into_tensor(tensor, *, group=None, comm=None, async_op=False):
    """把每个 rank 的 `tensor` 沿第 0 维 all-gather 成 `[world, *tensor.shape]`。

    Args:
        tensor: 本 rank 的贡献（会被 contiguous 化）。
        group: 调用方传入的进程组；库内不创建、不持有、不销毁。
        comm: 可注入的通信实现 `(tensor, group) -> (gathered, handle)`；给定时完全接管，
            缺省实现不会被调用（框架可借此替换通信层或做单进程拓扑模拟）。
        async_op: 缺省实现下是否异步；异步时返回的 `handle` 需调用方自行 wait。

    Returns:
        `(gathered, handle)`；同步时 `handle is None`。
    """
    if comm is not None:
        return comm(tensor, group)
    dist = _dist()
    world = dist.get_world_size(group)
    gathered = torch.empty((world, *tensor.shape), dtype=tensor.dtype, device=tensor.device)
    handle = dist.all_gather_into_tensor(gathered, tensor.contiguous(), group=group,
                                         async_op=async_op)
    return gathered, handle


def pack_hm(h, m):
    """把 `(h, M)` 拼成 `merge_fwd_bwd_kernel` 的 `ag_hm` 行布局 `[..., K, V+K]`。

    左 `V` 列是 `h`、右 `K` 列是 `M`——与 `pre_process_fwd` 的 `hm` 输出布局一致，
    因此本算子的 `hm` 可以直接当 `ag_hm` 用，无需再打包。
    """
    return torch.cat([h, m], dim=-1).contiguous()


def unpack_hm(ag_hm, v_dim: int):
    """按 `ag_hm` 行布局拆回 `(h, M)`。"""
    return ag_hm[..., :v_dim], ag_hm[..., v_dim:]
