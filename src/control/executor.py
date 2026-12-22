"""Single-process execution bridge between ``EngineCore`` and ``Worker``.

There is deliberately no process-pool, control channel, rank broadcast or DP
branch in this module.  Multi-GPU execution belongs to the mini-vllm project.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from ..compute.worker import Worker
from ..config import EngineConfig
from ..data import KVManager, ScheduledBatch


class Executor(ABC):
    """Small synchronous interface consumed by :class:`EngineCore`."""

    def __init__(
        self, config: EngineConfig, device: torch.device, dtype: torch.dtype
    ) -> None:
        self.config = config
        self.device = device
        self.dtype = dtype
        self.sampler_rank = 0
        self.kv: KVManager | None = None

    def _kv_manager(self, num_blocks: int) -> KVManager:
        return KVManager(
            num_blocks=num_blocks,
            block_size=self.config.block_size,
            prefix_backend=self.config.prefix_backend,
        )

    @abstractmethod
    def init_kv(self) -> KVManager: ...

    @abstractmethod
    def reset_kv(self, prefix_backend: str | None = None) -> KVManager: ...

    @abstractmethod
    def run(self, sched: ScheduledBatch) -> tuple[int, int]: ...

    @abstractmethod
    def read_samples(self, n_p: int, n_d: int) -> tuple[list[int], list[int]]: ...

    @abstractmethod
    def destroy(self) -> None: ...

    def collective_rpc(self, op: str, **payload) -> object:
        raise ValueError(f"unknown control op: {op}")

    def shutdown(self) -> None:
        return None

    def release_states(self, seq_ids: list[int]) -> None:
        return None


class UniprocExecutor(Executor):
    """Own the only Worker and call it directly, without IPC or collectives."""

    def __init__(
        self, config: EngineConfig, device: torch.device, dtype: torch.dtype
    ) -> None:
        super().__init__(config, device, dtype)
        self.worker = Worker(config)
        self.worker.init_environment()
        self._ready = False

    def init_kv(self) -> KVManager:
        """Load weights lazily, then expose the worker-owned KV pool."""
        if not self._ready:
            self.worker.initialize()
            self._ready = True
        self.kv = self._kv_manager(self.worker.get_kv_cache_size())
        self._attach_offload()
        return self.kv

    def _attach_offload(self) -> None:
        if not self.config.offload_enable:
            return
        from ..compute.offload import HostKVBackend
        from ..data.offload import KVOffloader

        offloader = KVOffloader(host_max_blocks=self.config.offload_host_blocks)
        backend = HostKVBackend(
            self.worker.kv, host_max_blocks=self.config.offload_host_blocks
        )
        offloader.attach_backend(backend)
        self.kv.attach_offloader(offloader)

    def reset_kv(self, prefix_backend: str | None = None) -> KVManager:
        if prefix_backend is not None:
            self.config.prefix_backend = prefix_backend
        self.worker.reset_kv(prefix_backend)
        self.kv = self._kv_manager(self.worker.get_kv_cache_size())
        self._attach_offload()
        return self.kv

    def run(self, sched: ScheduledBatch) -> tuple[int, int]:
        counts = self.worker.execute_model(sched.to_wire())
        assert counts is not None
        return counts

    def read_samples(self, n_p: int, n_d: int) -> tuple[list[int], list[int]]:
        return self.worker.read_samples(n_p, n_d)

    def release_states(self, seq_ids: list[int]) -> None:
        self.worker.release_states(seq_ids)

    def collective_rpc(self, op: str, **payload) -> object:
        if op == "reset_kv":
            self.worker.reset_kv(payload.get("prefix_backend"))
            return None
        return super().collective_rpc(op, **payload)

    def destroy(self) -> None:
        self.kv = None
        self.worker.destroy_environment()


def create_executor(
    config: EngineConfig, device: torch.device, dtype: torch.dtype
) -> UniprocExecutor:
    """Named factory retained for embedding code; topology is not configurable."""
    return UniprocExecutor(config, device, dtype)
