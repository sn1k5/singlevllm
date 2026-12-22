# 主引擎 Compute：单卡 Worker 与 ModelRunner

## 1. 分层

```text
UniprocExecutor
  → Worker（唯一 GPU、模型、KVPool、Sampler、资源生命周期）
    → ModelRunner（一个 batch 的 prefill/decode/sample）
      → Batch（元数据/H2D）
      → models/layers/moe（数学与算子）
      → KVPool（物理缓存）
```

single-vllm 不含 PP send/recv、TP all-reduce、跨 rank trace gather和采样 rank 选择。底层模型层保留 size=1 抽象以复用已验证实现，但 Worker 始终以 rank0、world=1 初始化。

## 2. Worker 生命周期

源码：`src/compute/worker.py::Worker`。

### 初始化

1. 解析 CUDA 设备与 dtype，配置 trace。
2. `init_environment` 设置 FlashInfer 架构，建立 size=1 Gloo 本地组，满足共享层接口；不配置 NCCL/跨机网络。
3. `_load_model` 调用 `models/factory.create_model`，MoE 后端和专家卸载参数在这里进入模型。
4. `move_model_to_device` 放置普通参数，保留 offloaded expert 的 CPU 源权重。
5. `initialize` 创建 KVPool、ModelRunner、Sampler，并按显存预算确定块数。

### 执行

`execute_model(SchedulerOutput)` 设置 step/request trace 上下文，记录 prefill/decode token 数，然后调用 `ModelRunner.run_forward`。单卡 `is_last_pp=True`，总返回采样计数。

### 清理

- `release_states`：完成请求时删除 recurrent state。
- `reset_kv`：KV 与 recurrent state 一起清。
- `destroy_environment`：同步/释放 CUDA、runner、KV、model 和本地组。

## 3. ModelRunner 输入与阶段

源码：`src/compute/model_runner.py::ModelRunner`。

| 阶段 | 输入重点 | 输出/状态 |
|---|---|---|
| prefill | 当前 chunk tokens、连续 positions、slot mapping、变长 cu_seqlens | 写 KV、推进 GDN/PLE/QSA 状态、最后位置 logits |
| decode | 每请求当前 token、下一位置、块表 | 追加 KV/recurrent state、采样 |
| n-gram verify | 当前 token + drafts、额外 slots | dense 按接受长度提交；hybrid 当前禁用 |
| sample | 有效 batch 的 logits、采样参数 | GPU token tensor |
| D2H | prefill/decode 计数 | CPU token id lists |

prefill 与 decode 分别有 `model.prefill/model.decode` span；采样和 D2H 也有独立 span，避免把整个 step 的慢都归因于模型 GEMM。

## 4. 分块 prefill 的不变量

- 第二段 token 是当前 chunk，position 从已缓存长度继续。
- `cu_seqlens_k` 包含历史长度，`cu_seqlens_q` 只描述当前 query chunk。
- slot 根据全局 token 位置计算，部分块不能从块头重新写。
- GDN 卷积窗、递归矩阵、QSA 和 PLE token/卷积历史使用同一 ActiveSequence。
- 输出只包含当前 chunk；测试第二段输出时应与完整输出尾部比较。

`test_hybrid_models.py` 和 `test_hybrid_parity.py` 是这些不变量的直接入口。

## 5. Batch 与 H2D

`src/compute/batch.py` 中 `_pinned` 复用 host pinned buffer，`_h2d` 复制有效长度，`_gpu` 统一设备张量构造。索引张量保持整型，hidden/logits 保持模型 dtype。

可维护性要求：新增元数据必须同时更新 Batch、对应 attention/model 输入和单测；不要通过读取上一批 buffer 的尾部隐式推断有效长度。

## 6. KVPool 与 CPU reference

`KVPool` 根据 registry 的 full/indexed 层数分配缓存。single-vllm 的层范围始终是完整模型，但 KV layer id 仍只给真实 attention 层连续编号。

CPU 测试使用 `kv_reference.py` 的简单索引语义；GPU 使用 `kv_ops.py` 的 Triton/FP8 路径。二者共享输入契约，GPU kernel 仍需独立验收。

## 7. Sampler 与输出所有权

`Sampler` 处理 greedy、temperature/top-k/top-p。单卡版采样就在本进程，没有 sampler_rank 回传。D2H 后 token ids 交给 Scheduler.update，ModelRunner 不自行决定请求完成或从队列删除。

这样 EOS、max_tokens、draft 接受和资源释放都在 Control 中一致处理。

## 8. CUDA Graph 与编译

`CUDAGraphRunner` 为 decode 捕获固定 buffer，动态 batch 用 padding 对齐容量，只读取有效输出。`torch.compile` 服务 prefill；fake/meta 函数必须返回正确 shape/dtype。

混合模型当前强制 eager，Qwen4 强制 Torch attention。Dense/MoE CUDA Graph 和 compile 性能必须到 4090 测量，不能从 CPU parity 推断。

## 9. 专家卸载的设备边界

`move_model_to_device` 对 offloaded Experts 特殊处理：host_w13/host_w2 保持 CPU，GPU 只创建有界 cache。`torch.stack` 和正在加载的 tensor 会形成临时峰值；测量显存时必须同时记录 cache capacity、批次选中专家和 KV 块数。

## 10. 审查与测试顺序

1. `worker.py`：设备、模型工厂、KV、释放。
2. `model_runner.py`：输入、prefill/decode、sample/D2H。
3. `batch.py`：dtype、shape、有效长度。
4. `kv_pool.py`：真实 KV 层数和 shape。
5. hybrid 两个测试：分块与官方数值。
6. GPU smoke/MoE graph：目标机真实执行。

新增请求私有状态时必须同时回答创建、续算、抢占回滚、完成释放和观测五个问题；不能回答时显式禁用相关组合。
