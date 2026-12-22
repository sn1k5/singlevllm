# 主引擎 Control：单进程请求与执行控制

## 1. 文件职责

| 文件 | 职责 | 明确不负责 |
|---|---|---|
| `src/control/engine.py` | Engine 门面、tokenizer、请求与输出 | 模型 forward、KV kernel |
| `src/control/client.py` | InprocClient 同进程转发 | DP 副本、ZMQ、rank 路由 |
| `src/control/core.py` | 一个 step 的调度→执行→采样→更新 | CUDA 实现、HTTP 协议 |
| `src/control/scheduler.py` | waiting/running/swapped/restoring 状态机 | 设备计算 |
| `src/control/executor.py` | Executor 接口和 UniprocExecutor | 多进程控制通道、集合通信 |

single-vllm 已删除 `mp_client.py`、`MultiprocExecutor`、`ControlCommand` 和 worker_loop。保留抽象基类是为了让 EngineCore 依赖稳定接口并允许测试注入，不是为了隐藏多卡分支。

## 2. Engine 与 InprocClient

`Engine.add_request` 创建 Sequence 并交给 client；`Engine.step` 驱动 Core；`destroy` 向下释放资源。InprocClient 只是显式边界，所有调用都在同一进程，无序列化、无消息队列。

这层虽然代码很短，仍有价值：Engine 不直接访问 Scheduler 队列，API 与执行核心可以分别演进。若未来只需嵌入使用，也可以注入符合 Executor 接口的假实现做 Core 测试。

## 3. EngineCore 初始化

1. `configure_tracing` 配置本进程有界 trace 和 JSONL。
2. 创建 `UniprocExecutor`（或测试注入 executor）。
3. `_init_kv` 让 executor 初始化 Worker/KVPool，再构造 KVManager。
4. 创建 Scheduler；n-gram 开启时注入 NgramProposer。

模型权重在第一次 init_kv 时加载，避免 Engine 对象创建和显存分配完全耦合。

## 4. 一个 step 的事务边界

| 顺序 | 调用 | trace stage | 责任 |
|---|---|---|---|
| 1 | `scheduler.schedule()` | `scheduler.schedule` | 生成 ScheduledBatch |
| 2 | `executor.run(batch)` | `executor.run` | 同步调用唯一 Worker |
| 3 | `executor.read_samples` | `executor.read_samples` | 读取 CPU token ids |
| 4 | `scheduler.update` | `scheduler.update` | 提交 token、EOS/draft/抢占状态 |
| 5 | `executor.release_states` | 请求完成边界 | 清理 GDN/QSA/PLE 状态 |

同一 `step_id` 和 request ids 关联这些事件。异常 span 标记 error 并保存 `attrs.error`，异常继续向上抛出。

## 5. UniprocExecutor

源码：`src/control/executor.py::UniprocExecutor`。

- 构造唯一 `Worker(config)`；rank/tp/pp 在 Worker 内固定为 0/1。
- `init_kv` 延迟 `worker.initialize`，构造 KVManager 并附着可选 KV offload。
- `run` 调用 `worker.execute_model(sched.to_wire())`。
- `read_samples` 直接读取本进程采样 buffer。
- `reset_kv` 重建 KV 并清理 hybrid state。
- `release_states` 转发完成 seq_ids。
- `destroy` 释放 Worker/CUDA/本地 size=1 进程组。

`sched.to_wire()` 沿用统一数据结构，不表示发生 IPC。若进一步优化，可让单进程直接消费 ScheduledBatch，但需要保持接口测试和类型边界。

## 6. Scheduler 契约

Scheduler 只输出批次，不执行模型。`schedule` 先处理 restore/swap-in，再 mixed/prefill-first，再附加 drafts。`update` 消费采样输出并改变请求状态。详细公式和策略见 `05-调度与请求生命周期.md`。

CPU 测试不加载模型即可验证状态机，是 Control/Compute 拆分最直接的收益。

## 7. 空步和资源耗尽

没有请求时返回空 batch 是正常空闲；有未完成请求却持续空调度可能表示 KV 耗尽或状态机错误。`_MAX_IDLE_STEPS` 防止静默死循环。排查时结合 queue gauges、KV utilization、preemptions 和 schedule trace。

## 8. 请求完成释放清单

1. Scheduler 不再运行该 Sequence。
2. KV 块与前缀引用按所有权释放。
3. n-gram 统计调用 drop，避免 seq_id 状态泄漏。
4. `UniprocExecutor.release_states` 删除 recurrent state。
5. 若存在 host restore job，完成/取消并释放引用。
6. 最后的 trace 仍可在有界 recent 中查询。

与多卡版不同，这里只需释放本进程资源，不需要向其他 ranks 广播。

## 9. 配置防错

`EngineConfig` 的多卡字段是 ClassVar 常量，不能作为构造参数传入。CLI 无 `--tp/--pp/--dp/--ep`，YAML 也不含这些字段。`test_single_topology.py` 固定此契约。

这避免“用户设置 tp=2 但实际仍单卡”的静默行为。需要多卡时应明确切换 mini-vllm。

## 10. 测试与质询

- `test_scheduler_cpu.py`：调度和状态转移。
- `test_ngram.py`：draft 调度与更新。
- `test_tracing.py`：Core/Worker 事件语义。
- `test_single_topology.py`：无多卡公开配置。
- `tests/gpu/test_dense_smoke.py`：真实 Engine 单卡路径，需 4090 验收。

**为什么保留 Executor 抽象？** 它让 Core 的调度事务与具体资源调用解耦、方便测试；Single 版实现已收敛，不包含无用的多卡代码。

**为什么不做异步 Executor？** 当前首先保证状态与资源生命周期可读、正确。异步能重叠调度与计算，但会引入 outstanding batch、取消、异常和背压，必须以实测收益为前提。
