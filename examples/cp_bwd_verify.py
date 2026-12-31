#!/usr/bin/env python3
"""CP 反向（M6）正确性看护脚本（手工验证，不参与 CI / ATK 流程）。

对照「不分卡、不切段」的融合反向与「Dual CP 逐分区 `dht` 校正 + 融合反向」：
两者输出的 `dq / dk / dv / d_beta / d_g / dh0` 应在同 dtype 容差内一致。

单进程多 rank 模拟：前向与反向各有一轮 all-gather，分别用注入的 `comm` 喂入各卡的卡级摘要
（前向是 `(h_card, M_card)`，反向是 `(E_card, P_card)`），因此分四步：

1. 每个 rank 的前向 Stage A + Stage B（卡级 `(h, M)`）；
2. 每个 rank 的前向 Stage C–E，产出 per-partition 入口状态；
3. 每个 rank 的反向 Stage A + Stage B（卡级 `(E, P)`）；
4. 每个 rank 的反向 Stage C–E + 融合反向，产出各分区梯度。

用法（需已安装 a5 档 wheel 并 source CANN 环境）：

    python examples/cp_bwd_verify.py
"""

from __future__ import annotations

import traceback

import torch
import torch_npu
from fla_npu.ops.ascendc import (
    npu_chunk_gated_delta_rule_bwd,
    npu_chunk_gated_delta_rule_fwd_prepare,
    npu_chunk_gdn_bwd_intra,
)
from fla_npu.ops.cp import (
    aggregate_hm,
    build_dual_context,
    canonical_chunk_indices,
    cp_preprocess_bwd,
    cp_preprocess_dual_fwd,
    pack_hm,
    prepare_dhm,
    prepare_hm,
)

CHUNK = 64
K = V = 128


def make_inputs(T, HV, dev="npu", seed=0):
    torch.manual_seed(seed)
    q = torch.nn.functional.normalize(
        torch.randn(1, HV, T, K, device=dev), dim=-1).bfloat16()
    k = torch.nn.functional.normalize(
        torch.randn(1, HV, T, K, device=dev), dim=-1).bfloat16()
    v = torch.randn(1, HV, T, V, dtype=torch.bfloat16, device=dev)
    g = (torch.rand(1, HV, T, dtype=torch.float32, device=dev) * 0.1).neg()
    beta = torch.rand(1, HV, T, dtype=torch.float32, device=dev)
    d_o = torch.randn(1, HV, T, V, dtype=torch.bfloat16, device=dev) * 0.1
    return q, k, v, g, beta, d_o


def prepare(q, k, v, g, beta, cu):
    ci = canonical_chunk_indices(cu, CHUNK)
    return npu_chunk_gated_delta_rule_fwd_prepare(
        q, k, v, g, beta, chunk_size=CHUNK, use_exp2=True,
        cu_seqlens=cu, chunk_indices=ci, output_a=True)


def bwd(q, k, v, g, beta, a, d_o, g_cumsum, scale, cu, initial_state, dht):
    """融合反向：`q/k/v` 走 BNSD，`g/beta` 要 BSN、`d_o` 要 BSND。"""
    return npu_chunk_gated_delta_rule_bwd(
        q, k, v,
        g_cumsum.transpose(1, 2).contiguous(),
        beta.transpose(1, 2).contiguous(),
        a, d_o.transpose(1, 2).contiguous(), scale,
        chunk_size=CHUNK, cu_seqlens=cu,
        chunk_indices=canonical_chunk_indices(cu, CHUNK),
        initial_state=initial_state, dht=dht, use_exp2=True, layout="BNSD")


def report(tag, got, ref):
    diff = (got.float() - ref.float()).abs()
    rel = (diff.max() / ref.float().abs().max().clamp_min(1e-6)).item()
    print(f"    {tag:<8} max_abs {diff.max().item():.3e}  rel {rel:.3e}", flush=True)
    return rel


def run(T, HV, world, P, with_state, with_dht):
    dev = "npu"
    q, k, v, g, beta, d_o = make_inputs(T, HV)
    scale = K ** -0.5
    cu = [0, T]
    s0 = (torch.randn(HV, K, V, dtype=torch.float32, device=dev) * 0.02
          if with_state else None)
    dht_ext = (torch.randn(HV, K, V, dtype=torch.float32, device=dev) * 0.02
               if with_dht else None)

    # ---- 基线：不分卡、不切段 ----
    (_, _, _, _, _, g_ref, w_ref, u_ref, a_ref) = prepare(q, k, v, g, beta, cu)
    ref = bwd(q, k, v, g, beta, a_ref, d_o, g_ref, scale, cu,
              None if s0 is None else s0.unsqueeze(0).bfloat16(),
              None if dht_ext is None else dht_ext.unsqueeze(0).bfloat16())
    torch.npu.synchronize()

    part = T // world
    ranks = []
    for r in range(world):
        lo, hi = r * part, (r + 1) * part
        ctx = build_dual_context(cu, r, world, num_v_heads=HV,
                                 num_partitions=P, chunk_size=CHUNK)
        # `chunk_gdn_bwd_intra` 只吃连续 BNSD；切片后的 view 必须先 contiguous。
        ql, kl, vl = (x[:, :, lo:hi].contiguous() for x in (q, k, v))
        gl, betal, dol = (x[:, :, lo:hi].contiguous() for x in (g, beta, d_o))
        (_, _, _, _, _, gcs, wl, ul, al) = prepare(ql, kl, vl, gl, betal, ctx.cu_seqlens)
        hm = prepare_hm(kl, wl, ul, gcs, cu_seqlens=ctx.intra_cu_seqlens, chunk_size=CHUNK)
        ls, le = ctx.seq_map_r2c[-2], ctx.seq_map_r2c[-1]
        hc, mc = aggregate_hm(hm[ls:le])
        ranks.append({"ctx": ctx, "q": ql, "k": kl, "v": vl, "g": gl, "beta": betal,
                      "d_o": dol, "gcs": gcs, "w": wl, "u": ul, "a": al,
                      "fwd_row": pack_hm(hc, mc)})

    def fwd_comm(tensor, group):
        return torch.stack([d["fwd_row"] for d in ranks], 0).contiguous(), None

    # ---- 前向 Stage C–E：per-partition 入口状态 ----
    for d in ranks:
        states, _cache, _ = cp_preprocess_dual_fwd(
            d["ctx"], d["k"], d["w"], d["u"], d["gcs"],
            initial_state=None if s0 is None else s0, comm=fwd_comm)
        d["states"] = states

    # ---- 反向 Stage A + Stage B：各卡的卡级 (E, P) ----
    for d in ranks:
        w2, _u2, dv_local = npu_chunk_gdn_bwd_intra(
            d["q"], d["k"], d["v"], d["gcs"], d["beta"], d["a"], d["d_o"], scale, CHUNK,
            cu_seqlens=d["ctx"].intra_cu_seqlens,
            chunk_indices=canonical_chunk_indices(d["ctx"].intra_cu_seqlens, CHUNK),
            use_exp2=True)
        d["w2"], d["dv_local"] = w2, dv_local
        dhm = prepare_dhm(d["q"], d["k"], w2, d["d_o"], dv_local, d["gcs"],
                          d["ctx"].intra_cu_seqlens, scale=scale, chunk_size=CHUNK)
        fs, fe = d["ctx"].seq_map_r2c[0], d["ctx"].seq_map_r2c[1]
        ec, pc = aggregate_hm(dhm[fs:fe], reverse=True)
        d["bwd_row"] = pack_hm(ec, pc)

    def bwd_comm(tensor, group):
        return torch.stack([d["bwd_row"] for d in ranks], 0).contiguous(), None

    # ---- 反向 Stage C–E + 融合反向 ----
    outs = []
    for d in ranks:
        ctx = d["ctx"]
        dht_p, _bcache, _ = cp_preprocess_bwd(
            ctx, d["q"], d["k"], d["w2"], d["d_o"], d["dv_local"], d["gcs"],
            scale=scale, dht=None if dht_ext is None else dht_ext, comm=bwd_comm)
        outs.append(bwd(d["q"], d["k"], d["v"], d["g"], d["beta"], d["a"], d["d_o"],
                        d["gcs"], scale, ctx.intra_cu_seqlens,
                        d["states"].bfloat16(), dht_p.bfloat16()))
    torch.npu.synchronize()

    print(f"T={T} HV={HV} world={world} P={P} state={with_state} dht={with_dht} | "
          f"partitions/rank={ranks[0]['ctx'].num_partitions}", flush=True)
    cat = lambda i, dim: torch.cat([o[i] for o in outs], dim=dim)  # noqa: E731
    report("dq", cat(0, 2), ref[0])
    report("dk", cat(1, 2), ref[1])
    report("dv", cat(2, 2), ref[2])
    report("d_beta", cat(3, 1), ref[3])
    report("d_g", cat(4, 1), ref[4])
    if s0 is not None:
        report("dh0", outs[0][5][0], ref[5][0])


if __name__ == "__main__":
    for T, HV in ((2048, 4),):
        for world in (2, 4):
            for P in (1, 2, 4):
                for with_state, with_dht in ((False, False), (True, True)):
                    try:
                        run(T, HV, world, P, with_state, with_dht)
                    except Exception:
                        print(f"!! T={T} HV={HV} world={world} P={P} "
                              f"state={with_state} dht={with_dht} FAILED", flush=True)
                        traceback.print_exc()
