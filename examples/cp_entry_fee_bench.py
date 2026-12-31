#!/usr/bin/env python3
"""CP 链路入场费与摘要开销基准（手工基准，不参与 CI / ATK 流程）。

测量三件事：

1. 融合单 mega-kernel 与三段式（prepare + fwd_h + fwd_o）的端到端耗时与数值差异，
   即 CP 路径的固定入场费；
2. CP 摘要开销（`pre_process_fwd` + (P−1) 次 `merge`）随卡内分区数 P 的变化；
3. 两者输出是否逐元素一致。

用法（需已安装 a5 档 wheel 并 source CANN 环境）：

    python examples/cp_entry_fee_bench.py

契约要点见 `docs/cp-chain-contract.md`：`chunk_fwd_o` 必须吃 `chunk_fwd_h` 的 `v_new`；
`merge` 的 `rank` 必须小于 `ag_hm` 的行数 `S`。
"""

from __future__ import annotations

import statistics
import time
import traceback

import torch
import torch_npu
from fla_npu.ops.ascendc import (
    npu_chunk_fwd_h,
    npu_chunk_fwd_o,
    npu_chunk_gated_delta_rule_fwd,
    npu_chunk_gated_delta_rule_fwd_prepare,
    npu_merge_fwd_bwd_kernel,
    npu_pre_process_fwd_kernel_merged,
)

CHUNK = 64
K = V = 128


def chunk_indices(cu, chunk=CHUNK):
    """Canonical sequence-major chunk indices: [seq_id, local_chunk_id] pairs."""
    out = []
    for i in range(len(cu) - 1):
        n = (cu[i + 1] - cu[i] + chunk - 1) // chunk
        for c in range(n):
            out += [i, c]
    return out


def bench(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.npu.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts), min(ts), max(ts)


def make_inputs(T, HV, dev="npu", seed=0):
    torch.manual_seed(seed)
    HK = HV
    q = torch.randn(1, HK, T, K, dtype=torch.bfloat16, device=dev)
    k = torch.randn(1, HK, T, K, dtype=torch.bfloat16, device=dev)
    v = torch.randn(1, HV, T, V, dtype=torch.bfloat16, device=dev)
    q = torch.nn.functional.normalize(q.float(), dim=-1).bfloat16()
    k = torch.nn.functional.normalize(k.float(), dim=-1).bfloat16()
    g_bns = (torch.rand(1, HV, T, dtype=torch.float32, device=dev) * 0.1).neg()
    beta_bns = torch.rand(1, HV, T, dtype=torch.float32, device=dev)
    g_bsn = g_bns.transpose(1, 2).contiguous()
    beta_bsn = beta_bns.transpose(1, 2).contiguous()
    return q, k, v, g_bns, beta_bns, g_bsn, beta_bsn


def run(T, HV):
    dev = "npu"
    cu = [0, T]
    ci = chunk_indices(cu)
    q, k, v, g_bns, beta_bns, g_bsn, beta_bsn = make_inputs(T, HV)
    scale = K ** -0.5

    def fused():
        return npu_chunk_gated_delta_rule_fwd(
            q, k, v, g_bsn, beta_bsn, layout="BNSD", scale=scale,
            chunk_size=CHUNK, use_exp2=True, cu_seqlens=cu, chunk_indices=ci,
            disable_recompute=True, output_final_state=False,
            return_intermediate_states=False, state_v_first=False,
        )

    def three_stage():
        (_, _, _, _, _, g_cumsum, w, u, _) = npu_chunk_gated_delta_rule_fwd_prepare(
            q, k, v, g_bns, beta_bns, chunk_size=CHUNK, use_exp2=True,
            cu_seqlens=cu, chunk_indices=ci, output_a=False,
        )
        h, v_new, _ = npu_chunk_fwd_h(
            k, w, u, g=g_cumsum, initial_state=None, output_final_state=False,
            chunk_size=CHUNK, save_new_value=True, cu_seqlens=cu,
            chunk_indices=ci, use_exp2=True, state_v_first=False,
        )
        o = npu_chunk_fwd_o(
            q, k, v_new, h, scale, g=g_cumsum, cu_seqlens=cu, chunk_indices=ci,
            chunk_size=CHUNK, transpose_state_layout=False, use_exp2=True,
            output_layout="BSND",
        )
        return o, g_cumsum, w, u

    o_fused = fused()[0]
    o_three, g_cumsum, w, u = three_stage()
    torch.npu.synchronize()
    diff = (o_fused.float() - o_three.float()).abs()
    rel = (diff.max() / o_fused.float().abs().max().clamp_min(1e-6)).item()

    t_fused = bench(fused)
    t_three = bench(three_stage)

    def cp_summary(P):
        cuts = [T * i // P for i in range(P + 1)]
        cuts[0], cuts[-1] = 0, T

        def fn():
            hm = npu_pre_process_fwd_kernel_merged(
                k, w, u, g_cumsum, cu_seqlens=cuts, chunk_size=CHUNK)
            for j in range(1, P):
                # rank 必须 < S，因此 ag_hm 至少给 j+1 行，多出的行不会被读取。
                hbuf = torch.zeros(HV, K, V, dtype=torch.float32, device=dev)
                npu_merge_fwd_bwd_kernel(hbuf, hm[0:j + 1], j, j,
                                         forward=True, state_v_first=False)
            return hm

        return fn

    t_cp = {P: bench(cp_summary(P)) for P in (1, 2, 4)}

    print(f"T={T} HV={HV} | fused {t_fused[0]:.3f} ms | three-stage {t_three[0]:.3f} ms"
          f" | entry fee {t_three[0] - t_fused[0]:+.3f} ms"
          f" ({(t_three[0] / t_fused[0] - 1) * 100:+.1f}%)", flush=True)
    print(f"    max|o_fused - o_three| = {diff.max().item():.6f}  rel = {rel:.6f}", flush=True)
    for P, (med, lo, hi) in t_cp.items():
        print(f"    CP summary P={P}: {med:.3f} ms (min {lo:.3f} / max {hi:.3f})", flush=True)


if __name__ == "__main__":
    for T, HV in ((4096, 8), (4096, 16), (8192, 8)):
        try:
            run(T, HV)
        except Exception:
            print(f"!! T={T} HV={HV} FAILED", flush=True)
            traceback.print_exc()
