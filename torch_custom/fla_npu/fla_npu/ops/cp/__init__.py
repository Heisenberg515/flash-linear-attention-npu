"""Context-parallel orchestration for the GDN CP operators.

本包只做机制，不做策略：不创建进程组、不做 padding、不重排 token、不持有跨 step 的
state。是否开启 CP、切成几段由调用方决定（后续里程碑提供 `decide` 建议）。

当前阶段（M1）只覆盖**卡内 CP**：把本地打包窗口切成 P 段当作 P 条 varlen 序列，
用 `pre_process_fwd` 一次算出各段的零状态摘要 `(h̃, M)`，再用 `merge` 折算出各段入口状态，
最后把 per-partition `initial_state` 交给主算子。全程无跨卡通信。

算子契约见 `docs/cp-chain-contract.md`。
"""

from .adapters import canonical_chunk_indices
from .context import CHUNK_SIZE, HEAD_DIM, CPContext, build_cp_context
from .decay import chunk_end_decay, warmup_chunks
from .preprocess import correct_intra, cp_preprocess_fwd, merge_states, prepare_hm

__all__ = [
    "CHUNK_SIZE",
    "HEAD_DIM",
    "CPContext",
    "build_cp_context",
    "canonical_chunk_indices",
    "chunk_end_decay",
    "warmup_chunks",
    "prepare_hm",
    "merge_states",
    "correct_intra",
    "cp_preprocess_fwd",
]
