"""布局与元数据适配：canonical chunk 索引生成。"""

from __future__ import annotations

from .context import CHUNK_SIZE


def canonical_chunk_indices(cu_seqlens, chunk_size: int = CHUNK_SIZE) -> list[int]:
    """生成 canonical sequence-major chunk 索引：`[seq_id, local_chunk_id]` 展平。

    与 `chunk_fwd_h` / `chunk_fwd_o` / `fwd_prepare` 的 varlen 约定一致；`cu_seqlens`
    允许相邻相等（空序列），空序列不产生 chunk。
    """
    out: list[int] = []
    for i in range(len(cu_seqlens) - 1):
        length = int(cu_seqlens[i + 1]) - int(cu_seqlens[i])
        if length <= 0:
            continue
        n = (length + chunk_size - 1) // chunk_size
        for c in range(n):
            out += [i, c]
    return out
