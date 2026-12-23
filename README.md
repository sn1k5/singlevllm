# single-vllm

一个以**可读性、可维护性和可观测性**为优先级的单进程、单 GPU LLM 推理引擎。与多卡项目 [mini-vllm](https://github.com/sn1k5/minivllm) 共享已验证的模型数学与部分底层抽象，但删除了多进程执行器、DP 副本路由和 TP/PP/EP 对外配置。

## 已实现能力

- Continuous Batching、chunked prefill、prefill/decode 混合调度、抢占与准入控制。
- Paged KV Cache、hash/radix 前缀缓存、KV FP8、主机 KV offload。
- Qwen3 dense/MoE、Qwen3-Next dense/MoE、Qwen4 dense/MoE 文本模型；含 Gated DeltaNet、QSA、hyper-connection 和 PLE。
- n-gram 投机解码、W8A16 权重量化、FlashAttention/Torch attention、CUDA Graph/torch.compile 路径。
- MoE Torch/CUTLASS/Triton 后端，以及 CPU 全量专家权重 + GPU 有界 LRU 缓存。
- 请求级全链路 span、分阶段 Prometheus 指标、有界 recent/summary 查询和可选 JSONL。
- 仅一个 Worker；没有 NCCL 集合通信、跨 rank trace gather、ZMQ 副本客户端或分布式启动器。

> Qwen3-Next/Qwen4 的 tiny 官方权重 CPU 数值对照已加入测试。真实大模型 checkpoint、RTX 4090 性能、CUDA 后端组合仍需 GPU 验收；混合模型当前显式禁用 prefix cache、n-gram、W8A16 和 recurrent-state swap，并强制 eager。不要用 tiny CPU 对照代替生产性能或全组合正确性结论。

## 快速开始

```bash
python -m pip install -r requirements.txt
# config.yaml 中 model 填本地 Hugging Face 模型目录
python run.py --eager
python run.py --batch --cg --compile
```

OpenAI 风格服务：

```bash
# 在 config.yaml 设置 model 为本地 Hugging Face 模型目录
python serve_api.py --config config.yaml --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/metrics
curl 'http://127.0.0.1:8000/internal/traces?limit=50'
curl http://127.0.0.1:8000/internal/traces/summary
```

专家卸载示例：

```bash
python run.py --model /path/to/qwen-moe \
  --moe-backend torch --expert-offload --expert-cache-size 8 --eager
```

## 测试

```bash
PYTHONPATH=. pytest -q tests
```

测试分为 unit、integration 与 GPU 条件测试。CPU 环境会跳过依赖 CUDA 的项目，跳过不代表这些路径已验证。

## 阅读路线

先读 `docs/00-项目导览.md`，再按 `docs/01-源码与测试对应表.md` 的“模块 → 源码 → 关键类/函数 → 测试”定位实现。主引擎拆分、调度、KV Cache、模型、算子、投机解码、量化、专家卸载、观测与测试均有独立文档；`docs/90-面试问答.md` 含 145 个主问题及连续追问，重点覆盖项目亮点、真实困难、单卡/多卡完整差异和单机工程质量。

## 目录

```text
src/
  control/       Engine、Scheduler、单进程 Executor
  compute/       Worker、ModelRunner、模型、KV Pool、算子
  data/          Sequence、批次、KVManager、前缀与主机换出
  moe/           MoE 路由、后端、专家卸载
  speculative/   n-gram 提议与验证数据流
  metrics/       指标与全链路 trace
  serving/       HTTP API
```

本项目固定单卡；需要 TP/PP/DP/EP 时请使用 mini-vllm，而不是向 single-vllm 添加多卡参数。
