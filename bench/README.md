# single-vllm 单卡基准

在独立环境安装官方 vLLM，避免与 single-vllm 的 PyTorch/FlashInfer 依赖相互污染。

## 本引擎 TTFT / decode / E2E

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
PYTHONPATH=. python bench/moe_e2e.py --model dense --device 0 --eager
PYTHONPATH=. python bench/moe_e2e.py --model moe --device 0 --cg --moe-backend triton
```

`--device` 通过 `CUDA_VISIBLE_DEVICES` 映射为进程内的逻辑 `cuda:0`。所有用例固定 prompt、输出长度、warmup 和 greedy，便于复现。

## 与官方 vLLM 对比

```bash
PYTHONPATH=. python bench/vs_vllm.py \
  --model dense --device 0 \
  --vllm-python /path/to/official-vllm-venv/bin/python
```

只跑 single-vllm：

```bash
PYTHONPATH=. python bench/vs_vllm.py --model moe --device 0 --skip-vllm
```

输出包含 TTFT、decode tokens/s、E2E tokens/s 和 token_match。官方 `LLM.generate` 的 TTFT 是单独 `max_tokens=1` 的近似测量，不应与同请求流式 TTFT 混为一谈。

多卡 TP/PP/DP/EP benchmark 属于 mini-vllm，本目录不提供多卡矩阵。
