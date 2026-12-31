# PreProcessFwdKernelMerged 开发期验证记录（D2：per-head `num_warmup_chunks`）

> 开发期记录，最终交付前按 `05-算子测试.md` 归档或删除；正式设计见 [`design.md`](design.md) §6，
> 接口契约见 [`api.md`](api.md) §2.4。

## 1. 差异与回归范围

| 项 | 内容 |
| --- | --- |
| 接口差异 | 新增可选输入 `num_warmup_chunks`（device INT64 `[Nseq, HV]`）；def / aclnn / op_api / kernel 入口 / Python wrapper 同步 |
| 语义差异 | `K >= NT` 全历史；`0 < K < NT` 截断且 `m = 0`；`K = 0` 整行写 0；越界 clamp 到 `[0, NT]` |
| 保持不变 | 缺省路径逐位一致；`cu_seqlens` 语义、`hm` 布局、TilingKey、返回码、DPLR 拦截；不改 bwd 与 merge 算子 |
| 回归范围 | 现有 111 精度 + 4 性能 + 5 确定性/内存用例全部重跑（缺省路径） |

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
| `K` 读取一致性 | AIC / AIV 读同一 `num_warmup_chunks[n * HV + hv]` | 两侧控制流一致，无死锁、无 flag 残留 |
| chunk 循环范围 | `start = NT - clamp(K, 0, NT)` | 与 CPU 标杆逐位一致 |
| 截断 `m` | epilogue 置 0 | `hm[..., V:]` 对应 head 全 0 |
| `K = 0` | AIV 零写 + AIC 跳过任务 | 该 `(n, hv)` 的 `hm` 全 0 |
| `colSplit = 1 / 2` | `PPFM_FORCE_COLSPLIT` 强制 | 与 `colSplit = 1` 逐位一致 |
| `hybridS > 1` | `PPFM_HYBRID_S` 强制 | 与 `hybridS = 1` 逐位一致 |
| arch22（A2/A3） | 与 arch35 同语义 | 同一公开接口下行为一致 |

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
| def 新增输入 | `op_host/pre_process_fwd_kernel_merged_def.cpp` | — | 待实现 |
| aclnn 签名 | `op_host/op_api/aclnn_pre_process_fwd_kernel_merged.h` | — | 待实现 |
| op_api 第 9 输入 | `op_host/op_api/pre_process_fwd_kernel_merged.cpp` | — | 待实现 |
| tiling `hasWarmup` + shape/dtype 校验 | `op_host/pre_process_fwd_kernel_merged_tiling_processor.h` | — | 待实现 |
| tiling struct 字段 | `op_kernel/pre_process_fwd_kernel_merged_struct.h` | — | 待实现 |
| kernel 入口形参与 ctx | `op_kernel/pre_process_fwd_kernel_merged.cpp` | — | 待实现 |
| Vector：读 `K` / `start` / 零写 | `op_kernel/arch35/*_vector.h`、`arch22/*_vector.h` | — | 待实现 |
| Cube：读 `K` / 跳过任务与 chunk | `op_kernel/arch35/*_cube.h`、`arch22/*_cube.h` | — | 待实现 |
| Python wrapper | `_stable.py`、`_aclnn_ctypes.py`、stable C++ 适配器 | — | 待实现 |
| ATK executor + 用例 | `tests/atk/pre_process_fwd_kernel_merged/` | — | 待实现 |

## 7. 风险与待确认

- **死锁风险**：AIC / AIV 对 `K` 的读取与 clamp 必须逐位一致；实现时两侧共用同一读取逻辑，
  回归覆盖 `K = 0` / 截断 / 全历史三档 × `colSplit` × `hybridS`。
- **本轮不跳过 m 相位**：截断 head 仍付 m 相位成本；后续候选见 `design.md` §6.6。
- **多 SoC**：def 同时配置 `ascend910b` / `ascend910_93` / `ascend950`，arch22 与 arch35 必须同语义，
  不能只在 950 上实现。
- **性能口径**：`msprof op_summary` 的 `Task Duration(us)`；对比基线为同一 shape 的缺省路径。
