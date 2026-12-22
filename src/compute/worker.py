from __future__ import annotations

import copy
import gc
import io
import os
from contextlib import redirect_stdout

import torch

from ..config import EngineConfig
from ..metrics.tracing import configure_rank, configure_tracing, trace_context, trace_span
from ..data import SchedulerOutput
from ..distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_world_group,
    init_distributed_environment,
    initialize_model_parallel,
    set_expert_parallel,
)
from .device import move_model_to_device
from .kv_pool import KVPool
from .model_runner import ModelRunner
from .models.loader import default_dtype_context, load_model, skip_param_init
from .sampler import Sampler


class Worker:
    def __init__(self, config: EngineConfig, local_rank: int = 0):
        self.config = config
        self.rank = self.tp_rank = self.pp_rank = 0
        configure_rank(rank=0)
        configure_tracing(
            enabled=config.observability_enable,
            capacity=config.trace_capacity,
            jsonl_path=config.trace_jsonl,
        )
        self.tp_size = self.pp_size = 1
        self.world_size = 1
        self.local_rank = local_rank
        self.device = torch.device(f"cuda:{self._device_id()}")
        self.dtype = self._resolve_dtype()
        self.sampler: Sampler | None = None
        self.kv: KVPool | None = None
        self.model: torch.nn.Module | None = None
        self.is_last_pp = False
        self.model_runner: ModelRunner | None = None
        self._mem_baseline = 0
        self._step_id = 0

    def init_environment(self, init_method: str | None = None) -> None:
        """Initialize the size-one groups required by shared layer implementations."""
        from ..utils.cuda_env import apply_flashinfer_arch_list

        apply_flashinfer_arch_list([self._device_id()], overwrite=True)
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=self._device_id(),
            backend="gloo",
            init_method=init_method or f"file:///tmp/singlevllm_rdv_{os.getpid()}",
        )
        initialize_model_parallel(1, 1, 0, 0)
        set_expert_parallel(False)
        self.is_last_pp = True

    def _device_id(self) -> int:
        return self.local_rank

    def initialize(self) -> None:
        model = self._load_model()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self.model = model
        self.sampler = Sampler()
        self._mem_baseline = torch.cuda.memory_reserved()
        self.kv = self._make_kv()
        self.model_runner = ModelRunner(
            model, self.kv, self.sampler, config=self.config, device=self.device
        )

    def _resolve_dtype(self) -> torch.dtype:
        if self.config.dtype != "auto":
            return getattr(torch, self.config.dtype)
        dt = getattr(self.config.hf_config, "torch_dtype", None)
        return dt if isinstance(dt, torch.dtype) else torch.float16

    def _load_model(self) -> torch.nn.Module:
        from .layers.w8a16 import set_w8a16_enabled
        from .models.factory import create_model

        set_w8a16_enabled(self.config.weight_quant == "w8a16")
        with default_dtype_context(self.dtype), skip_param_init():
            model = create_model(self.config, tp_rank=self.tp_rank)
        load_model(model, self.config.model)
        model.to(dtype=self.dtype)
        move_model_to_device(model, self.device)
        return model.eval()

    def _probe_cg_footprint(self) -> int:
        probe_config = copy.copy(self.config)
        probe_config.torch_compile = False
        kv = KVPool(
            self.config.hf_config,
            num_blocks=8,
            block_size=self.config.block_size,
            device=self.device,
            dtype=self.dtype,
        )
        with redirect_stdout(io.StringIO()):
            runner = ModelRunner(
                self.model, kv, self.sampler, config=probe_config, device=self.device
            )
        torch.cuda.synchronize()
        footprint = torch.cuda.memory_reserved() - self._mem_baseline
        runner.destroy()
        del runner, kv
        gc.collect()
        torch.cuda.empty_cache()
        return int(footprint)

    def _make_kv(self) -> KVPool:
        use_cg = not self.config.enforce_eager
        # C2：KV FP8 存储减半；注意力读取时按 scale 反量化
        kv_dtype = (
            torch.float8_e4m3fn
            if self.config.kv_cache_dtype == "fp8"
            else self.dtype
        )
        if self.config.num_kvcache_blocks > 0:
            num_blocks = self.config.num_kvcache_blocks
        else:
            reserve = self._probe_cg_footprint() if use_cg else 0
            num_blocks = KVPool.auto_num_blocks(
                self.config.hf_config,
                block_size=self.config.block_size,
                dtype=kv_dtype,
                device=self.device,
                gpu_memory_utilization=self.config.gpu_memory_utilization,
                reserve_bytes=reserve,
            )
            self.config.num_kvcache_blocks = num_blocks
            if use_cg:
                print(
                    f"CG footprint measured: {reserve / 2**30:.3f} GiB; "
                    f"KV pool sized to remainder ({num_blocks} blocks)"
                )
        return KVPool(
            self.config.hf_config,
            num_blocks=num_blocks,
            block_size=self.config.block_size,
            device=self.device,
            dtype=kv_dtype,
        )

    def get_kv_cache_size(self) -> int:
        assert self.kv is not None, "initialize() must be called first"
        return self.kv.num_blocks_total

    def reset_kv(self, prefix_backend: str | None = None) -> None:
        """重建 GPU KV 池与 ModelRunner。多卡 driver 广播后每 rank 都要走这里。"""
        if self.model_runner is not None:
            self.model_runner.destroy()
            self.model_runner = None
        recurrent_states = getattr(self.model, "recurrent_states", None)
        if recurrent_states is not None:
            recurrent_states.clear()
        if prefix_backend is not None:
            self.config.prefix_backend = prefix_backend
        assert self.model is not None and self.sampler is not None
        self.kv = self._make_kv()
        self.model_runner = ModelRunner(
            self.model, self.kv, self.sampler, config=self.config, device=self.device
        )

    def execute_model(self, sched: SchedulerOutput) -> tuple[int, int] | None:
        """只发射前向 + 异步 D2H，不等待采样结果。"""
        assert self.model_runner is not None
        request_ids = [s.seq_id for s in (*sched.prefills, *sched.decodes)]
        with trace_context(step_id=self._step_id, request_ids=request_ids):
            with trace_span(
                "worker.execute_model",
                prefill_tokens=sched.num_prefill_tokens(),
                decode_tokens=sched.num_decode_tokens(),
            ):
                result = self.model_runner.run_forward(sched)
        self._step_id += 1
        if not self.is_last_pp:
            return None
        return result

    def release_states(self, seq_ids: list[int]) -> None:
        if self.model_runner is not None:
            self.model_runner.release_states(seq_ids)

    def sync_traces(self) -> None:
        """Collect one step's spans on rank 0 using the existing Gloo world group."""
        if self.world_size == 1:
            return
        from ..metrics.tracing import ingest_trace_events

        events = self.drain_traces()
        gathered: list[list[dict] | None] = [None] * self.world_size
        torch.distributed.all_gather_object(
            gathered,
            events,
            group=get_world_group().cpu_group,
        )
        if self.rank == 0:
            for rank_events in gathered:
                ingest_trace_events(rank_events or [])

    def drain_traces(self) -> list[dict]:
        from ..metrics.tracing import drain_trace_events

        return drain_trace_events()

    def read_samples(self, n_p: int, n_d: int) -> tuple[list[int], list[int]]:
        assert self.model_runner is not None
        return self.model_runner.read_samples(n_p, n_d)

    def destroy_environment(self) -> None:
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except RuntimeError:
                pass
        if self.model_runner is not None:
            self.model_runner.destroy()
        self.model_runner = None
        self.kv = None
        self.model = None
        destroy_model_parallel()
        destroy_distributed_environment()
