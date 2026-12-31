#!/usr/bin/env python3
"""卡内 CP（M1）正确性与性能看护脚本（手工验证，不参与 CI / ATK 流程）。

对照「不切段」的三段式链路与「卡内切成 P 段」的 CP 链路：

- 正确性：两者输出 `o` 应在同 dtype 容差内一致（含非零外部 `initial_state`）；
- 性能：整链耗时（prepare + CP 摘要 + fwd_h + fwd_o）对比，验证卡内切段是否带来净收益。

用法（需已安装 a5 档 wheel 并 source CANN 环境）：

    python examples/cp_intra_verify.py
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
    npu_chunk_gated_delta_rule_fwd_prepare,
)
from fla_npu.ops.cp import build_cp_context, canonical_chunk_indices, cp_preprocess_fwd

CHUNK = 64
K = V = 128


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
    return statistics.median(ts)


def make_inputs(T, HV, dev="npu", seed=0):
    torch.manual_seed(seed)
    q = torch.nn.functional.normalize(
        torch.randn(1, HV, T, K, device=dev), dim=-1).bfloat16()
    k = torch.nn.functional.normalize(
        torch.randn(1, HV, T, K, device=dev), dim=-1).bfloat16()
    v = torch.randn(1, HV, T, V, dtype=torch.bfloat16, device=dev)
    g = (torch.rand(1, HV, T, dtype=torch.float32, device=dev) * 0.1).neg()
    beta = torch.rand(1, HV, T, dtype=torch.float32, device=dev)
    return q, k, v, g, beta


def run(T, HV, with_state: bool):
    dev = "npu"
    q, k, v, g, beta = make_inputs(T, HV)
    scale = K ** -0.5
    cu = [0, T]
    ci = canonical_chunk_indices(cu, CHUNK)
    s0 = (torch.randn(HV, K, V, dtype=torch.float32, device=dev) * 0.02
          if with_state else None)

    (_, _, _, _, _, g_cumsum, w, u, _) = npu_chunk_gated_delta_rule_fwd_prepare(
        q, k, v, g, beta, chunk_size=CHUNK, use_exp2=True,
        cu_seqlens=cu, chunk_indices=ci, output_a=False)

    def main_chain(cu_seqlens, initial_state):
        idx = canonical_chunk_indices(cu_seqlens, CHUNK)
        h, v_new, _ = npu_chunk_fwd_h(
            k, w, u, g=g_cumsum, initial_state=initial_state,
            output_final_state=False, chunk_size=CHUNK, save_new_value=True,
            cu_seqlens=cu_seqlens, chunk_indices=idx, use_exp2=True,
            state_v_first=False)
        return npu_chunk_fwd_o(
            q, k, v_new, h, scale, g=g_cumsum, cu_seqlens=cu_seqlens,
            chunk_indices=idx, chunk_size=CHUNK, transpose_state_layout=False,
            use_exp2=True, output_layout="BSND")

    def baseline():
        init = None if s0 is None else s0.unsqueeze(0)
        return main_chain(cu, init)

    o_ref = baseline()
    torch.npu.synchronize()
    t_base = bench(baseline)

    print(f"T={T} HV={HV} state={with_state} | baseline(P=1) {t_base:.3f} ms", flush=True)
    for P in (2, 4):
        ctx = build_cp_context(cu, HV, num_partitions=P, chunk_size=CHUNK)

        def cp_path():
            states, _cache, used = cp_preprocess_fwd(
                ctx, k, w, u, g_cumsum, initial_state=s0)
            return main_chain(ctx.intra_cu_seqlens, states), used

        o_cp, used = cp_path()
        torch.npu.synchronize()
        diff = (o_cp.float() - o_ref.float()).abs()
        rel = (diff.max() / o_ref.float().abs().max().clamp_min(1e-6)).item()
        t_cp = bench(cp_path)
        print(f"    P={P} (partitions={ctx.num_partitions}, used_cp={used}): "
              f"{t_cp:.3f} ms ({(t_cp / t_base - 1) * 100:+.1f}%)  "
              f"max diff {diff.max().item():.6f}  rel {rel:.6f}", flush=True)


if __name__ == "__main__":
    for T, HV in ((4096, 8), (8192, 8)):
        for with_state in (False, True):
            try:
                run(T, HV, with_state)
            except Exception:
                print(f"!! T={T} HV={HV} state={with_state} FAILED", flush=True)
                traceback.print_exc()
