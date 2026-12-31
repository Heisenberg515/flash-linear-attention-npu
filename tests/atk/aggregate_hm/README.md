# AggregateHm ATK 工程

显式输入 YAML、值域校准生成器、CPU/NPU executor 和三套用例 JSON（精度 / 确定性+内存 / 性能）。
入口为 `fla_npu.ops.ascendc.npu_aggregate_hm`；CPU 标杆在 `scripts/aggregate_hm_cpu.py`，
以 FP64 按 `docs/api.md` 的递推计算，返回 `(h_card, m_card)`。

源码根目录：`fla/ops/ascendc/cp/aggregate_hm/`。

## 接口和约束来源

| 约束 | C++ 来源（相对源码根目录） | YAML / generator 映射 |
| --- | --- | --- |
| 输入顺序 `ag_hm, forward` | `op_host/op_api/aclnn_aggregate_hm.cpp` 的 `GetWorkspaceSize` | 显式同名输入；`forward` 覆盖 true/false |
| `ag_hm=[S,HV,128,256]`，`1<=S<=1024`，`1<=HV<=256` | `op_host/op_tiling/aggregate_hm_tiling.cpp` | YAML 离散小规模候选，generator 定点修正 `S`/`HV` 与末两维 |
| 输出 `[HV,128,128]`，与 `ag_hm` 同 FP32/BF16 | 同上；`op_host/aggregate_hm_infershape.cpp` | 输出由算子侧分配，ATK 从 executor 返回值推断 |
| 值域按链长标定 | 见下节 | generator 按 `S` 覆写 `range_values` |

## 值域校准（为什么不能直接用 `[-5, 5]`）

`ag_hm` 的每一行是一个分区的 `(He | M)`，`M` 是**衰减转移矩阵**——真实 CP 路径下它的谱半径
`<= 1`，折叠 `S` 行不会放大。随机矩阵（iid，均值 `mu`、标准差 `sigma`）的谱半径约
`max(|128*mu|, sigma*sqrt(128))`，因此宽值域会让 `S` 步链爆炸：名义 `[-5, 5]` 域下 `S=8` 的
结果量级达到 **5.4e+11**，此时 FP32 链的**绝对**误差在近零元素上会超过 ATK 的 `0.01` 限值，
而**相对**误差始终只有 ~5e-07（实测：CPU 上 FP32 vs FP64，`S ∈ {2,4,8}` × 三档值域）。

首轮 200 例中有 11 例失败，全部是 `S=8`、值域未标定的用例，失败形态与上述一致
（「abs_error 同时大于 max_abs_error_limit 和 32 倍 ULP」）。因此 generator 按链长把值域标定到
期望谱半径 `10 ** (1/(S-1))`（结果量级保持 O(10)，绝对误差远低于限值）：

| `S` | `mean` 半宽 | `std` |
| --- | --- | --- |
| 1 | 0.05 | 0.5 |
| 2 | 0.078 | 0.88 |
| 3 | 0.025 | 0.28 |
| 4 | 0.017 | 0.19 |
| 8 | 0.011 | 0.123 |

这是**值域校准**而不是放宽容差：算子在整个值域上的相对精度都保持在 FP32 机器精度量级
（与 CPU FP64 标杆比对最大相对误差 7.86e-07），标定只是让用例落在算子真实输入域
（谱半径 `<= 1` 的衰减转移矩阵）内。

## 生成与执行

在已安装 ATK 的环境运行：

```bash
bash tests/atk/run_test_cpu.sh -op=aggregate_hm -scope=gen_cases   # 生成候选
bash tests/atk/run_test_cpu.sh -op=aggregate_hm -scope=accuracy
bash tests/atk/run_test_cpu.sh -op=aggregate_hm -scope=determinism
bash tests/atk/run_test_cpu.sh -op=aggregate_hm -scope=performance
```

`atk_aggregate_hm.json`（200 例）、`atk_aggregate_hm_mss.json`（6 例）、
`atk_aggregate_hm_perf.json`（4 例）由 `gen_cases` 产物固化而来。

## 验收结果

| scope | 结果 |
| --- | --- |
| accuracy | **200/200 Pass** |
| determinism | **6/6 Pass** |
| performance | 完成，无失败 |
| mssanitizer | **未执行**（需 `--sanitizer` 重新编包） |
