"""Context-parallel orchestration for the GDN CP operators.

本包只做机制，不做策略：不创建进程组、不做 padding、不重排 token、不持有跨 step 的
state。是否开启 CP、切成几段由调用方决定。

两种模式：

- **卡内 CP**（`build_cp_context` + `cp_preprocess_fwd`）：把本地打包窗口切成 P 段当作
  P 条 varlen 序列，用 `pre_process_fwd` 一次算出各段的零状态摘要 `(h̃, M)`，再用 `merge`
  折算出各段入口状态，最后把 per-partition `initial_state` 交给主算子。全程无跨卡通信。
- **跨卡 CP**（`build_inter_context` + `cp_preprocess_inter_fwd`）：全局窗口按 rank 均分，
  各卡算自己末段的零状态摘要并 all-gather，再按 `pre_num_ranks` 拓扑用 `merge` 折算出
  本卡首段的入口状态。通信实现可注入，`torch.distributed` 只在真正通信时 lazy import。
- **Dual CP**（`build_dual_context` + `cp_preprocess_dual_fwd`）：跨卡与卡内同时开。
  先把末个本地序列的各分区摘要聚合成卡级 `(h_card, M_card)`（`aggregate_hm`），
  all-gather 后做跨卡校正，再回到卡内折算出 per-partition 入口状态。

算子契约见 `docs/cp-chain-contract.md`，编排层接口契约见 `docs/cp-orchestration.md`。
"""

from .adapters import canonical_chunk_indices
from .autocp import AutoCPAdvice, decide
from .comm import all_gather_into_tensor, pack_hm, unpack_hm
from .context import (
    CHUNK_SIZE,
    HEAD_DIM,
    CPContext,
    build_cp_context,
    build_dual_context,
    build_inter_context,
)
from .decay import chunk_end_decay, warmup_chunks
from .preprocess import (
    aggregate_hm,
    correct_intra,
    correct_terminal,
    cp_preprocess_bwd,
    cp_preprocess_dual_fwd,
    cp_preprocess_fwd,
    cp_preprocess_inter_fwd,
    gather_hm,
    merge_states,
    prepare_dhm,
    prepare_hm,
)

__all__ = [
    "CHUNK_SIZE",
    "HEAD_DIM",
    "CPContext",
    "build_cp_context",
    "build_dual_context",
    "build_inter_context",
    "canonical_chunk_indices",
    "chunk_end_decay",
    "warmup_chunks",
    "prepare_hm",
    "gather_hm",
    "merge_states",
    "aggregate_hm",
    "correct_intra",
    "correct_terminal",
    "prepare_dhm",
    "cp_preprocess_fwd",
    "cp_preprocess_inter_fwd",
    "cp_preprocess_dual_fwd",
    "cp_preprocess_bwd",
    "all_gather_into_tensor",
    "pack_hm",
    "unpack_hm",
    "AutoCPAdvice",
    "decide",
]
