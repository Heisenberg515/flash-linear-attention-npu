"""decay-aware 截断窗口计算。

分区 `j` 只保留最后 `K` 个 chunk 时，被丢弃的是窗口起点处的状态，它对分区末状态的贡献被
这段窗口的衰减乘过。取**最小的 `K`**，使「最后 K 个 chunk 的 chunk 末累积对数衰减之和」
低于阈值；`g` 是 base-2 的 chunk 内累积对数衰减，因此阈值也是 base-2（例如 `-10` 对应
约 `1e-3` 的相对贡献）。为兼顾所有 head，取各 head 所需 `K` 的最大值（保守）。

注意 `pre_process_fwd` 的 `cu_seqlens` 必须连续铺满窗口（实测带空隙的分段会算错），
因此截断窗口不能直接批量传入；编排层会把各分区保留的尾部窗口**拼接成连续张量**后一次调用
（见 `preprocess._prepare_truncated`）。截断窗口起点必须 chunk 对齐，否则与主链的 chunk
划分不一致。
"""

from __future__ import annotations

import torch

from .context import CHUNK_SIZE


def chunk_end_decay(g, bos: int, eos: int, chunk_size: int = CHUNK_SIZE):
    """返回 `[HV, n_chunks]`：分区内每个 chunk 末 token 的 chunk-local 累积对数衰减。"""
    n_chunks = (eos - bos + chunk_size - 1) // chunk_size
    ends = [min(bos + (i + 1) * chunk_size, eos) - 1 for i in range(n_chunks)]
    idx = torch.tensor(ends, device=g.device, dtype=torch.long)
    return g[0].index_select(-1, idx)


def warmup_chunks(g, cu_seqlens, *, chunk_size: int = CHUNK_SIZE,
                  threshold: float = -10.0, max_chunks=None) -> list[int]:
    """每个分区需要保留的 warmup chunk 数（保守：取所有 head 的最大值）。

    整窗只做一次 `index_select` 与一次 `.cpu()` 传输，避免逐分区同步带来的固定开销。

    Args:
        g: base-2 的 chunk 内累积对数衰减 `[1, HV, T]`。
        cu_seqlens: 分区边界（host list）。
        chunk_size: chunk 长度，固定 64。
        threshold: 衰减和阈值（base-2 对数），越小越保守。
        max_chunks: 单分区 warmup chunk 上限；None 表示不限制。

    Returns:
        与分区一一对应的 chunk 数；空分区返回 0。
    """
    spans = []
    ends = []
    for i in range(len(cu_seqlens) - 1):
        bos, eos = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
        n_chunks = (eos - bos + chunk_size - 1) // chunk_size if eos > bos else 0
        spans.append((len(ends), n_chunks))
        for c in range(n_chunks):
            ends.append(min(bos + (c + 1) * chunk_size, eos) - 1)

    if not ends:
        return [0] * len(spans)

    idx = torch.tensor(ends, device=g.device, dtype=torch.long)
    decay_all = g[0].index_select(-1, idx).float().cpu()

    out: list[int] = []
    for start, n_chunks in spans:
        if n_chunks == 0:
            out.append(0)
            continue
        decay = decay_all[:, start:start + n_chunks]
        # suffix[:, m] = 第 m..n-1 个 chunk 的衰减和，即「保留最后 n-m 个 chunk」时的窗口衰减
        suffix = torch.flip(torch.cumsum(torch.flip(decay, dims=[-1]), dim=-1), dims=[-1])
        hit = suffix < threshold
        has_hit = hit.any(dim=-1)
        # 最大的满足条件的起点 m_max ⇒ 最小的 K = n - m_max
        rev_first = torch.argmax(torch.flip(hit, dims=[-1]).to(torch.int8), dim=-1)
        m_max = (n_chunks - 1) - rev_first
        need = torch.where(has_hit, n_chunks - m_max,
                           torch.full_like(m_max, n_chunks))
        k = int(need.max().item())
        if max_chunks is not None:
            k = min(k, int(max_chunks))
        out.append(max(1, min(k, n_chunks)))
    return out
