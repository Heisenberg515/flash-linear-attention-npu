# PreProcessFwdKernelMerged 开发期验证记录（D2：per-head `num_warmup_chunks`）

> 开发期记录，最终交付前按 `05-算子测试.md` 归档或删除；正式设计见 [`design.md`](design.md) §6，
> 接口契约见 [`api.md`](api.md) §2.4。

## 1. 差异与回归范围

| 项 | 内容 |
| --- | --- |
| 接口差异 | 新增可选输入 `num_warmup_chunks`（device INT64 `[Nseq, HV]`）；def / aclnn / op_api / kernel 入口 / Python wrapper 同步 |
| 语义差异 | `K >= NT` 全历史；`0 < K < NT` 截断且 `m = 0`；`K = 0` 整行写 0；越界 clamp 到 `[0, NT]` |
| 保持不变 | 缺省路径逐位一致；`cu_seqlens` 语义、`hm` 布局、TilingKey、返回码、DPLR 拦截；不改 bwd 与 merge 算子 |
| 回归范围 | 现有 111 精度 + 4 性能 + 5 确定性/内存用例全部重跑（缺省路径）；新增 11 条截断精度用例（×3 种子）与 1 条截断确定性/内存用例 |

## 2. host tiling 校验项

| 校验 | 期望 |
| --- | --- |
| 非空时 shape | 必须等于 `[nSeq, Hv]`，否则 `ACLNN_ERR_PARAM_INVALID` |
| dtype | 必须 INT64 |
| 值 | **不读**（避免 D2H 同步）；越界由 kernel clamp |
| tiling 字段 | 新增 `hasWarmup`（0/1）；不新增 TilingKey（`GATE_MODE` 仍是唯一位） |
| 缺省 | `hasWarmup = 0`，与本扩展引入前逐位一致 |

## 3. kernel 验证项

| 项 | 方法 | 成功条件 |
| --- | --- | --- |
| `K` 读取一致性 | AIC / AIV 共用 `ClampWarmupChunks`、同一 `n * HV + hv` 索引 | 两侧控制流一致，无死锁、无 flag 残留 |
| chunk 循环范围 | `start = NT - clamp(K, 0, NT)` | 与 CPU 标杆一致 |
| 截断 `m` | prologue 把 `m` 初值从 `I` 改成 0（epilogue 不改） | `hm[..., V:]` 对应 head 全 0 |
| `K = 0` | AIV 零写 + AIC 跳过任务（**都在首个 flag 之前**） | 该 `(n, hv)` 的 `hm` 全 0 |
| `colSplit = 1 / 2` | hwItems ≤ aic/2 的用例自然命中 | 与 `colSplit = 1` 一致 |
| `hybridS > 1` | hwItems > aic 且有余数的用例自然命中 | 与 `hybridS = 1` 一致 |
| arch22（A2/A3） | **未实现**：tiling 对非空 `num_warmup_chunks` 直接报错 | 不做静默降级（见 §7） |

## 4. 精度与容差

- 缺省路径：沿用现有混合容差与 `output_dtype_overrides`，不做任何放宽。
- 截断路径：期望值来自 CPU 标杆，容差与缺省路径同口径。
- **标杆自检（已完成）**：`K = NT` 与全历史逐位一致；`K <= 0` 全 0；`K > NT` clamp 为全历史；
  per-head 混合 `K = [1, 0, 4, 2]` 与「单 head + 窗口切片」独立路径逐位一致。

## 5. 新增测试矩阵

| 用例 | 覆盖 |
| --- | --- |
| `num_warmup_chunks` 缺省 | 逐位回归 |
| `K = NT` | 与缺省逐位一致 |
| `K = 0`（整段 / 部分 head） | 零写 |
| `0 < K < NT`（单值 / per-head 混合） | 截断 + `m = 0` |
| 越界（负值 / `> NT`） | clamp |
| `Nseq > 1` | 多段各自 `K` |
| GVA（`HK < HV`） | 按 `HV` 索引 |
| KDA（`gk`） | 逐 K gate 路径 |
| `colSplit = 1 / 2`、`hybridS > 1` | 分核路径 |

## 6. 追溯表

| 设计项 | 代码位置 | 验证 | 状态 |
| --- | --- | --- | --- |
| CPU 标杆语义 | `tests/atk/pre_process_fwd_kernel_merged/scripts/pre_process_fwd_kernel_merged_cpu.py` | 自检通过 | 已完成 |
| 接口契约归档 | `docs/api.md` §2.4 | 用户确认 | 已完成 |
| 设计差异 | `docs/design.md` §6 | 待评审 | 已完成 |
| def 新增输入 | `op_host/pre_process_fwd_kernel_merged_def.cpp` | a5 wheel 编译通过 | 已完成 |
| aclnn 签名 | `op_host/op_api/aclnn_pre_process_fwd_kernel_merged.h` | 同上 | 已完成 |
| op_api 第 9 输入 | `op_host/op_api/pre_process_fwd_kernel_merged.cpp` | 同上 | 已完成 |
| tiling `hasWarmup` + shape/dtype 校验 + arch 门控 | `op_host/pre_process_fwd_kernel_merged_tiling_processor.h` | 同上 | 已完成 |
| tiling struct 字段 | `op_kernel/pre_process_fwd_kernel_merged_struct.h` | 同上 | 已完成 |
| kernel 入口形参与 ctx | `op_kernel/pre_process_fwd_kernel_merged.cpp` | 同上 | 已完成 |
| Vector：读 `K` / `start` / `m` 初值 0 / 零写 | `op_kernel/arch35/*_vector.h` | 上板对拍 12 组全通过 | 已完成 |
| Cube：读 `K` / 跳过任务与 chunk | `op_kernel/arch35/*_cube.h` | 同上（无死锁） | 已完成 |
| arch22（A2/A3） | — | tiling 显式拒绝 | **未实现（见 §7）** |
| Python wrapper | `_stable.py`、stable C++ 适配器 `stable_pre_process_fwd_kernel_merged.cpp` | `tools/stable_coverage.py` 全绿 | 已完成 |
| ATK executor + 用例 | `tests/atk/pre_process_fwd_kernel_merged/` | 144 精度 + 4 性能 + 6 确定性/内存 | 已完成 |

## 7. 上板实测（2026-12-31，Ascend950 / CANN 9.2.1 / a5 档 wheel）

单算子 a5 wheel（`FLA_NPU_SOC=ascend950`）编译通过；直接调 NPU DUT 与 CPU 标杆对拍 12 组：

| 判据 | 结果 |
| --- | --- |
| A. `K >= NT` 的 head 与缺省（全历史）**逐位一致** | 12/12 通过 |
| B. `K == 0` 的 (段, head) `hm` 全 0 | 全部通过 |
| C. `0 < K < NT` 的 head `m` 半边全 0 | 全部通过 |
| D. DUT vs CPU 标杆 `max_abs` | 4.16e-05 ~ 4.69e-03（与缺省路径同量级；截断路径因链更短，误差普遍**更小**） |
| 覆盖组合 | GDN / KDA（`gk`）、GVA（HK<HV）、多段（Nseq=3）、子区间 `[40,512)`、尾块（T=1023）、colSplit=2（hwItems=8）、hybridS>1（hwItems=30）——**无死锁** |

性能（中位数，30 次；单次 kernel 调用，**无 host D2H 同步**）：

| shape | 全历史 | `K=1` | `K=2` | `K=4` |
| --- | --- | --- | --- | --- |
| `T=11264, HK=HV=32`（模型档，NT=176） | 1.780 ms | 0.089 ms（−95.0%） | 0.101 ms（−94.3%） | 0.116 ms（−93.5%） |
| `T=4096, HK=HV=8`（NT=64） | 0.349 ms | 0.087 ms（−75.2%） | 0.088 ms（−74.6%） | 0.090 ms（−74.2%） |
| `T=2048, HK=4, HV=8`（NT=32） | 0.202 ms | 0.086 ms（−57.3%） | 0.092 ms（−54.5%） | 0.103 ms（−49.1%） |

对照 M2：截断摘要 0.376 → 0.179 ms，但 host 侧算 `K` 的 D2H 同步 0.195 ms 吃掉了收益；
D2 把它压到 **0.087 ms 且零额外同步**。

### 7.1 全量回归（ATK，Ascend950 / a5 档 wheel）

| 动作 | 用例数 | 结果 |
| --- | --- | --- |
| 精度（`mixed_tolerance_bm` + `output_dtype_overrides{"0":"bf16"}`） | 144 | **Pass（144/144，0 失败）** |
| 确定性（`accuracy_dc`） | 6 | **Pass（6/6，0 失败）** |
| 内存检测（`mssanitizer`） | 6 | **Pass（6/6，0 失败）** |
| 性能 | 4 | 4/4 执行完成（`perf: not_key`，不作通过判定） |

144 条精度用例 = 37 条既有（缺省路径逐位回归）+ 11 条新增截断用例，每条 3 个固定种子。

## 8. 风险与待确认

- **死锁风险**：AIC / AIV 对 `K` 的读取与 clamp 必须逐位一致；实现时两侧共用 `ClampWarmupChunks`
  与同一 `n * HV + hv` 索引，回归覆盖 `K = 0` / 截断 / 全历史三档 × `colSplit` × `hybridS`（已覆盖）。
- **本轮不跳过 m 相位**：截断 head 仍付 m 相位成本；后续候选见 `design.md` §6.6。
- **多 SoC（未完成）**：截断路径**只在 arch35（Ascend950）实现**；A2/A3 上 tiling 对非空
  `num_warmup_chunks` 直接报错，不做静默降级。arch22 的 vector/cube 尚未实现——若要在 A2/A3
  交付，需要补 arch22 实现并单独上板（本轮无 A2 设备可验）。
- **ATK 口径已验证**：报告里 `npu_npu_dut_精度通过` 列为空只是展示口径，判定实际记在
  `cpu_cpu_golden` 行。已用「故意把 DUT 输出乘 1.5」的注入实验确认：ATK 会报 `Failed`
  （2/2 失败），即 **`accuracy` 动作确实在做 DUT vs golden 比对**，可作为验收证据。
- **性能口径**：本次为 Python 侧 `torch.npu.synchronize()` 计时；如需与既有基线对比，改用
  `msprof op_summary` 的 `Task Duration(us)`。
