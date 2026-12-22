"""single-vllm command-line demo and benchmark entry point."""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import fields
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from model_hub import resolve_model_path  # noqa: E402
from src import Engine, EngineConfig, SamplingParams  # noqa: E402
from utils.run_utils import (  # noqa: E402
    cuda_sync,
    drain_engine,
    handle_hub_cli,
    load_config,
    merge_cli,
    print_bench_report,
    warmup_engine,
)

DEFAULTS = {
    "model": "Qwen3-0.6B",
    "prompt": "Hello, my name is",
    "max_new_tokens": 200,
    "temperature": 0.9,
    "top_p": 0.95,
    "top_k": 20,
    "enforce_eager": True,
    "torch_compile": False,
    "compile_mode": "reduce-overhead",
    "compile_dynamic": True,
    "dtype": "auto",
    "context_len": 4096,
    "max_num_seqs": 256,
    "max_num_batched_tokens": 8192,
    "mix_prefill_decode": True,
    "kvcache_block_size": 256,
    "prefix_backend": "hash",
    "gpu_memory_utilization": 0.9,
    "num_kvcache_blocks": 0,
    "moe_backend": "auto",
    "offload_enable": False,
    "offload_host_blocks": 512,
    "expert_offload_enable": False,
    "expert_offload_cache_size": 8,
    "expert_offload_pin_memory": True,
    "expert_offload_prefetch": True,
    "observability_enable": True,
    "trace_capacity": 8192,
    "trace_jsonl": None,
    "preemption_mode": "auto",
    "swap_threshold_tokens": 512,
    "priority_enable": False,
    "adaptive_budget_enable": False,
    "adaptive_budget_min": 512,
    "adaptive_budget_alpha": 0.5,
    "admission_policy": "default",
    "admission_gen_estimate": 256,
    "spec_algorithm": "none",
    "spec_num_draft_tokens": 4,
    "spec_ngram_window": 3,
    "weight_quant": "none",
    "kv_cache_dtype": "auto",
    "attention_backend": "auto",
}


def _make_engine(cfg: dict) -> Engine:
    """Build configuration once; avoid a second hand-maintained field list."""
    cfg = dict(cfg)
    cfg["model"] = str(resolve_model_path(cfg["model"]))
    print(f"Loading {cfg['model']} ...")
    accepted = {f.name for f in fields(EngineConfig) if f.init}
    return Engine(EngineConfig(**{k: v for k, v in cfg.items() if k in accepted}))


def _warmup(engine: Engine, prompt_lens: list[int]) -> float:
    sampling = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
    return warmup_engine(
        prompt_lens,
        add_request=engine.add_request,
        drain=lambda: drain_engine(engine.has_unfinished, engine.step),
        sync=cuda_sync,
        sampling_params=sampling,
    )


def _measure(engine: Engine, seqs: list, *, warmup_s: float) -> None:
    cuda_sync()
    started = time.perf_counter()
    first = None
    while engine.has_unfinished():
        engine.step()
        if first is None and any(s.num_completion_tokens > 0 for s in seqs):
            cuda_sync()
            first = time.perf_counter()
    cuda_sync()
    ended = time.perf_counter()
    token_count = sum(s.num_completion_tokens for s in seqs)
    print_bench_report(
        (first - started) if first is not None else None,
        token_count,
        ended - started,
        decode_s=(ended - first) if first is not None else None,
        warmup_s=warmup_s,
    )


def run_single(cfg: dict) -> None:
    engine = _make_engine(cfg)
    prompt = cfg["prompt"]
    token_ids = list(prompt) if isinstance(prompt, list) else engine.tokenizer.encode(prompt)
    sampling = SamplingParams(
        temperature=cfg["temperature"],
        top_p=cfg["top_p"],
        top_k=cfg["top_k"],
        max_tokens=cfg["max_new_tokens"],
    )
    warmup_s = _warmup(engine, [len(token_ids)])
    seq = engine.add_request(token_ids, sampling)
    _measure(engine, [seq], warmup_s=warmup_s)
    completion = seq.token_ids[seq.num_prompt_tokens :]
    print(f"Prompt: {prompt}\n{prompt}{engine.tokenizer.decode(completion)}")


def run_batch(cfg: dict) -> None:
    engine = _make_engine(cfg)
    prompts = [
        "Hello, my name is",
        "Once upon a time",
        "The capital of France is",
        "In machine learning,",
    ]
    encoded = [engine.tokenizer.encode(p) for p in prompts]
    sampling = SamplingParams(temperature=0.0, max_tokens=cfg["max_new_tokens"])
    warmup_s = _warmup(engine, [len(ids) for ids in encoded])
    seqs = [engine.add_request(ids, sampling) for ids in encoded]
    _measure(engine, seqs, warmup_s=warmup_s)
    for prompt, seq in zip(prompts, seqs):
        ids = seq.token_ids[seq.num_prompt_tokens :]
        print(f"\n>>> {prompt}\n{engine.tokenizer.decode(ids)}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="single-vllm: single-GPU continuous batching and hybrid Qwen inference"
    )
    parser.add_argument("--config", default=None, help="YAML configuration path")
    parser.add_argument("--model", default=None)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    graph = parser.add_mutually_exclusive_group()
    graph.add_argument("--cg", action="store_true", help="Enable decode CUDA Graph")
    graph.add_argument("--eager", action="store_true", help="Force eager execution")
    compile_group = parser.add_mutually_exclusive_group()
    compile_group.add_argument("--compile", action="store_true")
    compile_group.add_argument("--no-compile", action="store_true")
    parser.add_argument("--compile-mode", choices=("default", "reduce-overhead", "max-autotune"))
    parser.add_argument("--prefix-backend", choices=("none", "hash", "radix"))
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--moe-backend", choices=("auto", "cutlass", "triton", "torch"))
    parser.add_argument("--offload", action="store_true", help="Enable KV host offload")
    parser.add_argument("--expert-offload", action="store_true", help="Enable bounded GPU expert cache")
    parser.add_argument("--expert-cache-size", type=int)
    parser.add_argument("--trace-jsonl", default=None)
    parser.add_argument("--preemption", choices=("auto", "recompute", "swap"))
    parser.add_argument("--priority", action="store_true")
    parser.add_argument("--adaptive-budget", action="store_true")
    parser.add_argument("--admission", choices=("default", "conservative"))
    parser.add_argument("--spec", choices=("none", "ngram"))
    parser.add_argument("--spec-draft-tokens", type=int)
    parser.add_argument("--weight-quant", choices=("none", "w8a16"))
    parser.add_argument("--kv-dtype", choices=("auto", "fp8"))
    parser.add_argument("--batch", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--list", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if handle_hub_cli(args):
        return
    config_path = Path(args.config) if args.config else HERE / "config.yaml"
    cfg = load_config(config_path, DEFAULTS)
    merge_cli(
        cfg,
        args,
        (
            "model", "prompt", "max_new_tokens", "temperature", "top_p", "top_k",
            "compile_mode", "prefix_backend", "max_num_seqs", "moe_backend",
            "expert_cache_size", "trace_jsonl",
        ),
    )
    direct = {
        "enforce_eager": args.eager if args.eager else (False if args.cg else None),
        "torch_compile": args.compile if args.compile else (False if args.no_compile else None),
        "offload_enable": True if args.offload else None,
        "expert_offload_enable": True if args.expert_offload else None,
        "preemption_mode": args.preemption,
        "priority_enable": True if args.priority else None,
        "adaptive_budget_enable": True if args.adaptive_budget else None,
        "admission_policy": args.admission,
        "spec_algorithm": args.spec,
        "spec_num_draft_tokens": args.spec_draft_tokens,
        "weight_quant": args.weight_quant,
        "kv_cache_dtype": args.kv_dtype,
    }
    cfg.update({key: value for key, value in direct.items() if value is not None})
    if args.expert_cache_size is not None:
        cfg["expert_offload_cache_size"] = args.expert_cache_size
    (run_batch if args.batch else run_single)(cfg)


if __name__ == "__main__":
    main()
