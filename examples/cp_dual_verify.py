#!/usr/bin/env python3
"""Dual CP（跨卡 + 卡内）正确性看护脚本（手工验证，不参与 CI / ATK 流程）。

单进程多 rank 模拟：按 contiguous partition 把全局窗口切给 `world` 张卡，每张卡再用
`build_dual_context` 做卡内切段；跨卡 all-gather 用注入的 `comm` 模拟（各卡的卡级摘要
先全部算好，再喂回给每个 rank）。对照「不分卡、不切段」的三段式基线，逐元素比较 `o`。

两阶段：

1. **Phase 1**：每个 rank 跑 Stage A（分区零状态摘要）+ Stage B（卡级 `(h, M)` 聚合），
   把卡级行存下来充当 all-gather 的输入；
2. **Phase 2**：每个 rank 跑 Stage C–E（gather + 跨卡校正 + 卡内校正）与主计算
   （Stage F），把各卡输出沿序列维拼回全局。

用法（需已安装 a5 档 wheel 并 source CANN 环境）：

    python examples/cp_dual_verify.py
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
from fla_npu.ops.cp import (
    aggregate_hm,
    build_cp_context,
    build_dual_context,
    build_inter_context,
    canonical_chunk_indices,
    cp_preprocess_dual_fwd,
    cp_preprocess_fwd,
    cp_preprocess_inter_fwd,
    pack_hm,
    prepare_hm,
)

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


def prepare(q, k, v, g, beta, cu):
    ci = canonical_chunk_indices(cu, CHUNK)
    return npu_chunk_gated_delta_rule_fwd_prepare(
        q, k, v, g, beta, chunk_size=CHUNK, use_exp2=True,
        cu_seqlens=cu, chunk_indices=ci, output_a=False)


def main_chain(q, k, w, u, g_cumsum, cu, initial_state, scale):
    idx = canonical_chunk_indices(cu, CHUNK)
    h, v_new, _ = npu_chunk_fwd_h(
        k, w, u, g=g_cumsum, initial_state=initial_state,
        output_final_state=False, chunk_size=CHUNK, save_new_value=True,
        cu_seqlens=cu, chunk_indices=idx, use_exp2=True, state_v_first=False)
    return npu_chunk_fwd_o(
        q, k, v_new, h, scale, g=g_cumsum, cu_seqlens=cu, chunk_indices=idx,
        chunk_size=CHUNK, transpose_state_layout=False, use_exp2=True,
        output_layout="BSND")


def local_doc_ids(global_cu, rank, world):
    """本卡各本地序列对应的全局文档下标（与 `build_inter_context` 的裁剪口径一致）。"""
    total = global_cu[-1]
    part = total // world
    lo, hi = rank * part, (rank + 1) * part
    start_idx = sum(1 for e in global_cu[1:] if e <= lo)
    end_idx = sum(1 for s in global_cu[:-1] if s < hi)
    return list(range(start_idx, end_idx))


def run(T, HV, world, P, with_state, global_cu):
    dev = "npu"
    q, k, v, g, beta = make_inputs(T, HV)
    scale = K ** -0.5
    n_doc = len(global_cu) - 1
    s0 = (torch.randn(n_doc, HV, K, V, dtype=torch.float32, device=dev) * 0.02
          if with_state else None)

    # ---- 基线：不分卡、不切段 ----
    (_, _, _, _, _, g_ref, w_ref, u_ref, _) = prepare(q, k, v, g, beta, global_cu)
    o_ref = main_chain(q, k, w_ref, u_ref, g_ref, global_cu, s0, scale)
    torch.npu.synchronize()

    total = global_cu[-1]
    part = total // world

    # ---- Phase 1：每个 rank 的 Stage A + Stage B ----
    ranks = []
    for r in range(world):
        lo, hi = r * part, (r + 1) * part
        ctx = build_dual_context(global_cu, r, world, num_v_heads=HV,
                                 num_partitions=P, chunk_size=CHUNK)
        ql, kl, vl = q[:, :, lo:hi], k[:, :, lo:hi], v[:, :, lo:hi]
        gl, betal = g[:, :, lo:hi], beta[:, :, lo:hi]
        (_, _, _, _, _, gcs, wl, ul, _) = prepare(ql, kl, vl, gl, betal, ctx.cu_seqlens)
        hm = prepare_hm(kl, wl, ul, gcs, cu_seqlens=ctx.intra_cu_seqlens, chunk_size=CHUNK)
        last_s, last_e = ctx.seq_map_r2c[-2], ctx.seq_map_r2c[-1]
        h_card, m_card = aggregate_hm(hm[last_s:last_e])
        ranks.append({
            "ctx": ctx, "q": ql, "k": kl, "v": vl, "g": gl, "beta": betal,
            "row": pack_hm(h_card, m_card),
            "init": None if s0 is None else s0[local_doc_ids(global_cu, r, world)],
        })

    def fake_comm(tensor, group):
        return torch.stack([d["row"] for d in ranks], 0).contiguous(), None

    # ---- Phase 2：Stage C–F ----
    def rank_path(d):
        """单个 rank 的完整路径：本地 prepare + CP 预处理 + 主计算。"""
        ctx = d["ctx"]
        (_, _, _, _, _, gcs, wl, ul, _) = prepare(
            d["q"], d["k"], d["v"], d["g"], d["beta"], ctx.cu_seqlens)
        states, _cache, _ = cp_preprocess_dual_fwd(
            ctx, d["k"], wl, ul, gcs, initial_state=d["init"], comm=fake_comm)
        return main_chain(d["q"], d["k"], wl, ul, gcs, ctx.intra_cu_seqlens, states, scale)

    def base_path():
        """不分卡、不切段的完整路径（单卡跑全窗口）。"""
        (_, _, _, _, _, gcs, wb, ub, _) = prepare(q, k, v, g, beta, global_cu)
        return main_chain(q, k, wb, ub, gcs, global_cu, s0, scale)

    o_cp = torch.cat([rank_path(d) for d in ranks], dim=1)
    torch.npu.synchronize()
    diff = (o_cp.float() - o_ref.float()).abs()
    rel = (diff.max() / o_ref.float().abs().max().clamp_min(1e-6)).item()

    t_base = bench(base_path)
    t_rank = bench(lambda: rank_path(ranks[0]))
    n_part = ranks[0]["ctx"].num_partitions
    print(f"T={T} HV={HV} docs={n_doc} world={world} P={P} state={with_state} | "
          f"partitions/rank={n_part}  base(full) {t_base:.3f} ms  rank {t_rank:.3f} ms "
          f"(vs base/world {(t_rank / (t_base / world) - 1) * 100:+.1f}%)  "
          f"max diff {diff.max().item():.6f}  rel {rel:.6f}", flush=True)


def bench_preprocess(T, HV, world, P):
    """Dual CP 单遍预处理 vs 朴素两级组合（先纯跨卡一遍、再纯卡内一遍）的耗时对照。

    朴素两级组合需要**两遍** `pre_process_fwd`（跨卡一遍按整段算卡级摘要，卡内一遍按分区
    算摘要）；Dual CP 只算一遍分区摘要，再用卡级聚合 + 分层校正一次到位。同时单独给出
    `aggregate_hm` 的耗时，作为「是否值得做融合聚合算子」的依据。
    """
    dev = "npu"
    global_cu = [0, T]
    q, k, v, g, beta = make_inputs(T, HV)
    part = T // world

    ranks = []
    for r in range(world):
        lo, hi = r * part, (r + 1) * part
        ctx = build_dual_context(global_cu, r, world, num_v_heads=HV,
                                 num_partitions=P, chunk_size=CHUNK)
        ql, kl, vl = q[:, :, lo:hi], k[:, :, lo:hi], v[:, :, lo:hi]
        gl, betal = g[:, :, lo:hi], beta[:, :, lo:hi]
        (_, _, _, _, _, gcs, wl, ul, _) = prepare(ql, kl, vl, gl, betal, ctx.cu_seqlens)
        hm = prepare_hm(kl, wl, ul, gcs, cu_seqlens=ctx.intra_cu_seqlens, chunk_size=CHUNK)
        ls, le = ctx.seq_map_r2c[-2], ctx.seq_map_r2c[-1]
        hc, mc = aggregate_hm(hm[ls:le])
        ranks.append({"ctx": ctx, "k": kl, "w": wl, "u": ul, "g": gcs,
                      "rows": hm[ls:le], "row": pack_hm(hc, mc)})

    def fake_comm(tensor, group):
        return torch.stack([d["row"] for d in ranks], 0).contiguous(), None

    d = ranks[-1]  # 末卡：pre_num_ranks > 0，跨卡折算真实发生
    ctx = d["ctx"]
    inter_ctx = build_inter_context(global_cu, ctx.rank, world, num_v_heads=HV,
                                    chunk_size=CHUNK)
    intra_ctx = build_cp_context(ctx.cu_seqlens, HV, num_partitions=P, chunk_size=CHUNK)

    def dual():
        return cp_preprocess_dual_fwd(ctx, d["k"], d["w"], d["u"], d["g"], comm=fake_comm)

    def naive():
        st, _c, _u = cp_preprocess_inter_fwd(
            inter_ctx, d["k"], d["w"], d["u"], d["g"], comm=fake_comm)
        return cp_preprocess_fwd(intra_ctx, d["k"], d["w"], d["u"], d["g"],
                                 initial_state=st[0])

    t_dual = bench(dual)
    t_naive = bench(naive)
    t_agg = bench(lambda: aggregate_hm(d["rows"]))
    print(f"[prep] T={T} HV={HV} world={world} P={P} | dual {t_dual:.3f} ms  "
          f"naive-2level {t_naive:.3f} ms  ratio {t_naive / t_dual:.2f}x  "
          f"(aggregate_hm alone {t_agg:.3f} ms, {t_agg / t_dual * 100:.0f}% of dual)",
          flush=True)


if __name__ == "__main__":
    single = lambda T: [0, T]  # noqa: E731
    # 第二个文档横跨两张卡（world=2 时 part=T/2），同时覆盖跨卡与多文档两条路径
    spanning = lambda T: [0, T // 4, T]  # noqa: E731
    for T, HV in ((4096, 4),):
        for world in (2, 4):
            for P in (1, 2, 4):
                for with_state in (False, True):
                    try:
                        run(T, HV, world, P, with_state, single(T))
                    except Exception:
                        print(f"!! T={T} HV={HV} world={world} P={P} "
                              f"state={with_state} FAILED", flush=True)
                        traceback.print_exc()
        for world in (2, 4):
            for with_state in (False, True):
                try:
                    run(T, HV, world, 2, with_state, spanning(T))
                except Exception:
                    print(f"!! spanning-doc T={T} HV={HV} world={world} "
                          f"state={with_state} FAILED", flush=True)
                    traceback.print_exc()
    for T, HV in ((4096, 4), (16384, 8)):
        for world, P in ((2, 2), (2, 4), (4, 4)):
            try:
                bench_preprocess(T, HV, world, P)
            except Exception:
                print(f"!! prep T={T} HV={HV} world={world} P={P} FAILED", flush=True)
                traceback.print_exc()
