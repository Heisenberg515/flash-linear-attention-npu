# 框架适配层（`integrations/`）

本目录是**框架适配层**，不属于算子交付物，也不走 `docs/agents/` 的五阶段流程。

## 职责边界

| # | 职责 | 归属 | 本目录做什么 |
| --- | --- | --- | --- |
| F1 | CP 进程组的建立与生命周期 | 框架 | 从框架取 group 并传给库内；库内不建组、不持有、不销毁 |
| F2 | 全局 token 切分 + padding | 框架 | 按 `world_size` 切分并 padding 到整数倍 |
| F3 | 本地 token 的 layout 顺序 | 框架 | 按库内声明的契约（contiguous）喂入，**不重排** |
| F4 | state 跨 step 持有与复用 | 框架 | 对接 paged state pool / prefix cache / checkpoint |
| F5 | stream 与图捕获 | 框架约定 + 库内开关 | 暴露 capture 约束：决策在捕获之外完成 |
| F6 | 是否开 CP 的策略 | **共享** | 把 batch 组成 / 序列长度 / 并行组合喂给 `decide`，**最终决定权在框架** |
| F7 | 训练侧梯度分组与 `dht` | 框架 | 对接 CP 组与 reduce 分组 |

## 硬约束

- **不进 wheel 核心依赖**：`setup.py::_packages` 只收 `fla_npu` / `fla_npu.*`，本目录天然不在
  wheel 里，无需改打包配置。
- **框架包 lazy import**：`import fla_npu` 不受影响；只有真正调用适配层时才 import 框架包，
  缺失时抛清晰错误。
- **框架侧仍可选择不采用本目录**：库内细粒度机制 API（`fla_npu.ops.cp`）照样可用，框架自己写
  胶水即可。

## 当前内容

| 文件 | 内容 |
| --- | --- |
| `vllm_ascend/cp_adapter.py` | 推理 prefill：取 CP group、切分与 padding、调用库内跨卡入口、暴露 capture 约束 |
| `mindspeed/cp_adapter.py` | 训练：mcore CP 组、梯度分组与 `dht` 对接 |

接口契约见 [`docs/cp-orchestration.md`](../docs/cp-orchestration.md)。
