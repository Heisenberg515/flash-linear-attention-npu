#!/usr/bin/env python3
"""Auto CP 决策器的 950 标定脚本（手工执行，不参与 CI / ATK 流程）。

按 `docs/cp-orchestration.md` §9 的延迟模型 `t̂ = a·d + b·R + c`（`d = ceil(Nwork/AIC) × 链长`、
`R = Nwork`）在目标 SoC 上采四个算子的耗时并最小二乘拟合，写出
`torch_custom/fla_npu/fla_npu/ops/cp/autocp/coefs/<soc>.csv`。

计时口径：**wall clock（`torch.npu.synchronize()` 包裹单次算子调用，warmup 5 + 20 次取中位数）**，
包含 kernel 启动开销——决策器要回答的是「端到端是否更划算」，小 shape 下启动开销就是主要成本，
用纯 device 时间会低估。计划里写的 `msprof op` 口径给出的是 device 时间，两者对大 shape 接近。

用法（需已安装 a5 档 wheel 并 source CANN 环境）：

    python examples/cp_autocp_calib.py [--soc ascend950] [--aic 28]
"""

from __future__ import annotations

import argparse
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch_npu
from fla_npu.ops.ascendc import (
    npu_chunk_fwd_h,
    npu_chunk_fwd_o,
    npu_chunk_gated_delta_rule_fwd_prepare,
    npu_merge_fwd_bwd_kernel,
    npu_pre_process_fwd_kernel_merged,
)
from fla_npu.ops.cp import canonical_chunk_indices

CHUNK = 64
K = V = 128

HV_GRID = (4, 8, 16, 32)
CHUNK_GRID = (4, 8, 16, 32)
NSEQ_GRID = (1, 2, 4, 8)
MERGE_ROWS = (2, 4, 8)


def bench_us(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.npu.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6)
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


def collect(aic: int):
    """返回 `{op: [(work, chain, us), ...]}`。"""
    samples = {"pre_process_fwd": [], "fwd_h": [], "fwd_o": [], "merge": []}
    for hv in HV_GRID:
        for chunks in CHUNK_GRID:
            for nseq in NSEQ_GRID:
                seg = chunks * CHUNK
                total = seg * nseq
                cu = [i * seg for i in range(nseq + 1)]
                ci = canonical_chunk_indices(cu, CHUNK)
                q, k, v, g, beta = make_inputs(total, hv)
                (_, _, _, _, _, g_cumsum, w, u, _) = npu_chunk_gated_delta_rule_fwd_prepare(
                    q, k, v, g, beta, chunk_size=CHUNK, use_exp2=True,
                    cu_seqlens=cu, chunk_indices=ci, output_a=False)
                work = nseq * hv
                samples["pre_process_fwd"].append(
                    (work, chunks,
                     bench_us(lambda: npu_pre_process_fwd_kernel_merged(
                         k, w, u, g_cumsum, cu_seqlens=cu, chunk_size=CHUNK))))

                h, v_new, _ = npu_chunk_fwd_h(
                    k, w, u, g=g_cumsum, initial_state=None, output_final_state=False,
                    chunk_size=CHUNK, save_new_value=True, cu_seqlens=cu,
                    chunk_indices=ci, use_exp2=True, state_v_first=False)
                samples["fwd_h"].append(
                    (work, chunks,
                     bench_us(lambda: npu_chunk_fwd_h(
                         k, w, u, g=g_cumsum, initial_state=None, output_final_state=False,
                         chunk_size=CHUNK, save_new_value=True, cu_seqlens=cu,
                         chunk_indices=ci, use_exp2=True, state_v_first=False))))
                samples["fwd_o"].append(
                    (work, chunks,
                     bench_us(lambda: npu_chunk_fwd_o(
                         q, k, v_new, h, K ** -0.5, g=g_cumsum, cu_seqlens=cu,
                         chunk_indices=ci, chunk_size=CHUNK, transpose_state_layout=False,
                         use_exp2=True, output_layout="BSND"))))

        for rows in MERGE_ROWS:
            ag_hm = torch.randn(rows + 1, hv, K, V + K, dtype=torch.float32, device="npu") * 0.1
            out = torch.zeros(hv, K, V, dtype=torch.float32, device="npu")
            samples["merge"].append(
                (hv, rows,
                 bench_us(lambda: npu_merge_fwd_bwd_kernel(
                     out, ag_hm, rows, rows, forward=True, state_v_first=False))))
    return samples


def fit(samples, aic: int):
    """最小二乘拟合 `t ≈ a·ceil(work/aic)·chain + b·work + c`（单位 us）。"""
    rows, targets = [], []
    for work, chain, us in samples:
        rows.append([math.ceil(work / aic) * chain, work, 1.0])
        targets.append(us)
    a_mat = np.asarray(rows, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    coef, *_ = np.linalg.lstsq(a_mat, y, rcond=None)
    pred = a_mat @ coef
    rel = np.abs(pred - y) / np.maximum(y, 1e-9)
    return coef, float(np.median(rel)), float(np.max(rel))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soc", default="ascend950")
    ap.add_argument("--aic", type=int, default=28)
    args = ap.parse_args()

    samples = collect(args.aic)
    out_dir = (Path(__file__).resolve().parents[1]
               / "torch_custom/fla_npu/fla_npu/ops/cp/autocp/coefs")
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Auto CP 延迟模型系数（{args.soc}，AIC={args.aic}）",
        "# 口径：wall clock（含 kernel 启动），warmup 5 + 20 次取中位数，单位 us",
        "# 模型：t = a * ceil(Nwork/AIC) * 链长 + b * Nwork + c",
        "# 由 examples/cp_autocp_calib.py 拟合；NV 系数不可复用",
        "op,a,b,c",
    ]
    for name in ("pre_process_fwd", "merge", "fwd_h", "fwd_o"):
        coef, med, worst = fit(samples[name], args.aic)
        print(f"{name:<18} a={coef[0]:+.5f} b={coef[1]:+.5f} c={coef[2]:+.3f}  "
              f"样本 {len(samples[name]):>3}  拟合相对误差 中位 {med:.2%} / 最差 {worst:.2%}",
              flush=True)
        lines.append(f"{name},{coef[0]:.6f},{coef[1]:.6f},{coef[2]:.6f}")
    path = out_dir / f"{args.soc}.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"写出 {path}", flush=True)


if __name__ == "__main__":
    main()
