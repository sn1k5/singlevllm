"""Single-GPU MoE/dense latency benchmark for single-vllm."""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import Engine, EngineConfig, SamplingParams  # noqa: E402
from tests.helpers.paths import DENSE_MODEL, MOE_MODEL  # noqa: E402


def _measure(eng: Engine, prompt: str, *, n: int, warmup: int, reps: int) -> dict:
    warmup_sampling = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)
    for _ in range(warmup):
        seq = eng.add_request(prompt, warmup_sampling)
        while not seq.is_finished:
            eng.step()

    latencies, ttfts = [], []
    last: list[int] = []
    sampling = SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True)
    for _ in range(reps):
        seq = eng.add_request(prompt, sampling)
        started = time.perf_counter()
        first = None
        while not seq.is_finished:
            eng.step()
            if first is None and seq.num_completion_tokens >= 1:
                first = time.perf_counter()
        ended = time.perf_counter()
        latencies.append(ended - started)
        ttfts.append((first - started) * 1e3 if first else float("nan"))
        last = list(seq.token_ids[seq.num_prompt_tokens :])

    e2e = statistics.mean(latencies)
    ttft = statistics.mean(ttfts)
    decode_s = max(e2e - ttft / 1e3, 1e-6)
    return {
        "ttft_ms": ttft,
        "e2e_s": e2e,
        "e2e_tok_s": n / e2e,
        "decode_tok_s": (n - 1) / decode_s,
        "tokens": last,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("dense", "moe"), default="moe")
    parser.add_argument("--device", type=int, default=0, help="Physical CUDA device index")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--moe-backend", choices=("auto", "cutlass", "triton", "torch"), default="auto")
    graph = parser.add_mutually_exclusive_group()
    graph.add_argument("--cg", action="store_true", help="Enable decode CUDA Graph")
    graph.add_argument("--eager", action="store_true", help="Force eager execution")
    args = parser.parse_args()

    # Set visibility before the first CUDA context is created; Worker sees logical cuda:0.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    model = str(DENSE_MODEL if args.model == "dense" else MOE_MODEL)
    if not Path(model).is_dir():
        raise SystemExit(f"missing model: {model}")

    engine = Engine(
        EngineConfig(
            model=model,
            enforce_eager=not args.cg or args.eager,
            max_num_seqs=1,
            context_len=2048,
            num_kvcache_blocks=64,
            gpu_memory_utilization=0.85,
            prefix_backend="none",
            moe_backend=args.moe_backend,
        )
    )
    try:
        result = _measure(engine, args.prompt, n=args.n, warmup=args.warmup, reps=args.reps)
    finally:
        engine.destroy()

    mode = "cg" if args.cg and not args.eager else "eager"
    print(f"model={args.model} device={args.device} mode={mode} n={args.n}")
    print(
        f"ttft_ms={result['ttft_ms']:.2f} "
        f"decode_tok/s={result['decode_tok_s']:.2f} "
        f"e2e_tok/s={result['e2e_tok_s']:.2f}"
    )
    tokens = result["tokens"]
    print(f"tokens={tokens[:16]}{'...' if len(tokens) > 16 else ''}")


if __name__ == "__main__":
    main()
