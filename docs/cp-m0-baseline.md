# CP 链路 M0 基线实测

单卡 Ascend950PR、a5 档 wheel、CANN 9.2.1、torch 2.12.0 / torch_npu 2.12.0。
计时口径：warmup 5 次 + 20 次取中位数，每次 `torch.npu.synchronize()`；输入 BF16，
`K = V = 128`、`chunk_size = 64`、`B = 1` varlen 打包（`cu_seqlens=[0, T]` + canonical `chunk_indices`）。
复现脚本：[`examples/cp_entry_fee_bench.py`](../examples/cp_entry_fee_bench.py)（手工基准，不参与 CI）。

## 1. 三段式 vs 融合单 mega-kernel（CP 入场费）

| shape | 融合前向 | 三段式 | 入场费 | max\|diff\| |
| --- | --- | --- | --- | --- |
| T=4096, HV=8 | 0.398 ms | 0.393 ms | −0.005 ms (−1.3%) | 0.000000 |
| T=4096, HV=16 | 0.500 ms | 0.498 ms | −0.002 ms (−0.4%) | 0.000000 |
| T=8192, HV=8 | 0.709 ms | 0.704 ms | −0.005 ms (−0.7%) | 0.000000 |

结论：

- 三段式（prepare + fwd_h + fwd_o）与融合前向**逐元素一致**，端到端耗时基本相同（入场费约 −1%）。
- CP 路径走三段式**不损失融合红利**；「CP 必须付三段式入场费」的假设不成立。
- 一致性的前提是 `chunk_fwd_o` 吃 `chunk_fwd_h` 产出的 `v_new`；传原始 `v` 时相对误差接近 1.0。

## 2. CP 摘要开销（pre_process_fwd + (P−1) 次 merge）

| shape | P=1 | P=2 | P=4 |
| --- | --- | --- | --- |
| T=4096, HV=8 | 0.331 ms | 0.249 ms | 0.262 ms |
| T=4096, HV=16 | 0.425 ms | 0.383 ms | 0.373 ms |
| T=8192, HV=8 | 0.607 ms | 0.433 ms | 0.414 ms |

结论：

- 摘要开销随卡内分区数 P 增大而下降（T=8192 / HV=8：P=1 → P=4 下降约 32%），符合 `Nseq × HV`
  并行度提升的预期。
- 摘要是 CP 路径相对非 CP 的**纯增成本**；净收益取决于主计算按 P 段切分后的加速，需下一步实测。

## 3. merge 链式语义验证

与按定义折叠的参考实现对比（`S=4, HV=2`）：

| 方向 | rank | N | max diff |
| --- | --- | --- | --- |
| forward | 3 | 3 | 0.000e+00 |
| forward | 2 | 2 | 0.000e+00 |
| backward | 0 | 3 | 0.000e+00 |
| backward | 1 | 2 | 0.000e+00 |

- `forward=true`：`h ← He[rank−N]`，再对 `i = 1..N−1` 做 `h ← M[rank−N+i] @ h + He[rank−N+i]`。
- `forward=false`：`h ← He[rank+N]`，再对 `i = N−1..1` 做 `h ← M[rank+i] @ h + He[rank+i]`，
  与 `dH_start = P_r @ dH_end + E_r` 的逆序链式一致，可直接用于反向 CP 合并。
- 约束：`rank` 必须 `< S`（`S` 为 `ag_hm` 行数）；`h` 必须连续且为非私有 format。

## 4. 构建与验证要点

- a5 档 wheel 需在构建时设置环境变量 `FLA_NPU_SOC=ascend950`；`--build-args` 里的 `--soc`
  不影响 wheel 档位（会静默产出 a2 档）。
- ATK 精度验证需 `ATK_GM_INIT_MODE=off`：默认 `on` 时 GM 数据初始化会申请整卡 HBM 而 OOM。
- 单算子 ATK 精度（有界用例）结果：4/4 Pass。
