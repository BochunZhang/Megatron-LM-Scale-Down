# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

"""Host staging and native NVMe AIO for Megatron-FSDP offload."""

from __future__ import annotations

import mmap
import os
import tempfile
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING
from weakref import finalize

import torch

from .priority_copy import CopyPriority, CopyTask, PriorityCopyScheduler
from .storage_queue import NativeStorageQueue, StoragePriority
from .utils import nvtx_range

if TYPE_CHECKING:
    from .param_and_grad_buffer import DataParallelBuffer


def _release_swap(directory, regions) -> None:
    for region in regions.values():
        region.close()
    if directory is not None:
        directory.cleanup()


class NVMeOffload:
    """Store CPU tensor payloads in per-process direct-I/O swap files."""

    # Keep the native transfer length and the address alignment of the mmap buffer.
    io_alignment = 4096
    buffer_alignment = max(io_alignment, mmap.PAGESIZE)

    def __init__(self, path: str, *, backend: str = "native"):
        self.directory = None
        self._queue = None
        self._rdma = None
        self._regions = {}
        self._region_lock = Lock()
        if backend == "rdma":
            from megatron.core.pipeline_parallel.rdma_ssd import rdma_ssd_client

            self._rdma = rdma_ssd_client()
        else:
            root = Path(path)
            root.mkdir(parents=True, exist_ok=True)
            self._queue = NativeStorageQueue.for_device(root.stat().st_dev)
            self.directory = tempfile.TemporaryDirectory(
                dir=root, prefix=f"mfsdp-rank{torch.distributed.get_rank()}-"
            )
        self._cleanup = finalize(self, _release_swap, self.directory, self._regions)

    @classmethod
    def allocate_pinned(cls, size: int, dtype: torch.dtype) -> torch.Tensor:
        """Allocate a typed host shard with a direct-I/O-aligned padded backing."""
        nbytes = size * dtype.itemsize
        padded = ((nbytes + cls.io_alignment - 1) // cls.io_alignment) * cls.io_alignment
        allocation = torch.empty(
            padded + cls.buffer_alignment - 1, device="cpu", dtype=torch.uint8, pin_memory=True
        )
        offset = -allocation.data_ptr() % cls.buffer_alignment
        return allocation[offset : offset + nbytes].view(dtype)

    def _submit_aligned(
        self, key: str, buffer: torch.Tensor, *, write: bool, priority: StoragePriority
    ) -> Future[None]:
        if self._rdma is not None:
            with self._region_lock:
                region = self._regions.get(key)
                if region is None:
                    if not write:
                        raise FileNotFoundError(key)
                    region = self._regions[key] = self._rdma.allocate(buffer.numel())
                if write:
                    region.reserve(buffer.numel())
            transfer = region.pwrite if write else region.pread
            return transfer(buffer, priority=priority)
        filename = str(Path(self.directory.name) / key)
        if write:
            fd = os.open(filename, os.O_CREAT | os.O_WRONLY | os.O_CLOEXEC, 0o600)
            os.close(fd)
        with memoryview(buffer.numpy()) as view:
            return self._queue.transfer(view, filename, write=write, offset=0, priority=priority)

    def _transfer(
        self, key: str, tensor: torch.Tensor, *, write: bool, priority: StoragePriority
    ) -> None:
        if tensor.numel() == 0:
            return
        payload = tensor.reshape(-1).view(torch.uint8)
        alignment = self.io_alignment
        size = ((payload.numel() + alignment - 1) // alignment) * alignment
        with nvtx_range(lambda: f"fsdp.nvme.{'write' if write else 'read'} {key} bytes={size}"):
            # Concurrency needs one scratch allocation per outstanding transfer.
            # An optimizer write must release the device queue between chunks
            # without holding a staging lock that prevents weight requests.
            storage = mmap.mmap(-1, size)
            staging = torch.frombuffer(storage, dtype=torch.uint8)
            if write:
                staging[: payload.numel()].copy_(payload)
                staging[payload.numel() :].zero_()
            self._submit_aligned(key, staging, write=write, priority=priority).result()
            if not write:
                payload.copy_(staging[: payload.numel()])

    def write(
        self, key: str, tensor: torch.Tensor, *, priority: StoragePriority = StoragePriority.WEIGHT
    ) -> None:
        """Write a contiguous CPU tensor to swap."""
        self._transfer(key, tensor, write=True, priority=priority)

    def read(
        self, key: str, tensor: torch.Tensor, *, priority: StoragePriority = StoragePriority.WEIGHT_DEMAND
    ) -> torch.Tensor:
        """Read a swap region into a contiguous CPU tensor."""
        self._transfer(key, tensor, write=False, priority=priority)
        return tensor

    def read_aligned(self, key: str, buffer: torch.Tensor) -> None:
        """Read swap directly into an aligned, padded CPU byte buffer."""
        if buffer.numel() == 0:
            return
        with nvtx_range(lambda: f"fsdp.nvme.read {key} bytes={buffer.numel()}"):
            self._submit_aligned(
                key, buffer, write=False, priority=StoragePriority.WEIGHT_DEMAND
            ).result()

    def prefetch(
        self, key: str, tensor: torch.Tensor, *, priority: StoragePriority = StoragePriority.WEIGHT
    ) -> Future[torch.Tensor]:
        """Submit directly to the device queue using an aligned shard allocation."""
        future = Future()
        if not tensor.numel():
            future.set_result(tensor)
            return future
        future.set_running_or_notify_cancel()
        payload = tensor.view(torch.uint8)
        size = ((payload.numel() + self.io_alignment - 1) // self.io_alignment) * self.io_alignment
        available = payload.untyped_storage().nbytes() - payload.storage_offset()
        if available < size or payload.data_ptr() % self.io_alignment:
            raise ValueError("NVMe prefetch requires a shard from allocate_pinned")
        staging = payload.as_strided((size,), (1,))
        request = self._submit_aligned(key, staging, write=False, priority=priority)

        # Keep this swap and its files/regions alive until the request finishes.
        request.add_done_callback(partial(self._complete_prefetch, future, tensor))
        return future

    def _complete_prefetch(self, future, tensor, request) -> None:
        error = request.exception()
        if error is None:
            future.set_result(tensor)
        else:
            future.set_exception(error)


class CPUGradientAccumulator:
    """Reuse a pinned MaxPool double buffer sized for the largest shard of each dtype."""

    def __init__(self, sizes: dict[torch.dtype, int]):
        self.slots = {
            dtype: [torch.empty(size, dtype=dtype, device="cpu", pin_memory=True) for _ in range(2)]
            for dtype, size in sizes.items()
        }
        self.next_slot = defaultdict(int)
        self.pending = {}
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fsdp-cpu-grad")

    def submit(
        self,
        grad: torch.Tensor,
        buffer: DataParallelBuffer,
        stream: torch.cuda.Stream,
        *,
        scheduler: PriorityCopyScheduler | None = None,
        producer: torch.cuda.Event | None = None,
    ) -> torch.cuda.Event | CopyTask:
        """Queue a D2H transfer and accumulate after its event signals."""
        dtype = grad.dtype
        slot_id = self.next_slot[dtype]
        self.next_slot[dtype] = 1 - slot_id
        key = (dtype, slot_id)
        if key in self.pending:
            # The slot stays leased until both DMA and CPU accumulation have finished.
            self.pending.pop(key).result()
        slot = self.slots[dtype][slot_id][: grad.numel()]
        label = f"fsdp.cpu_grad.d2h bucket={buffer.bucket_id}"
        if scheduler is not None and producer is not None and scheduler.can_copy(slot, grad):
            event = scheduler.submit(
                slot, grad, priority=CopyPriority.BULK, dependencies=(producer,), label=label
            )
        else:
            with nvtx_range(lambda: label), torch.cuda.stream(stream):
                slot.copy_(grad, non_blocking=True)
                event = stream.record_event()
            grad.record_stream(stream)
        valid = buffer.cpu_data_valid
        buffer.cpu_data_valid = True
        buffer.cpu_data_reduced = True
        self.pending[key] = self.worker.submit(self._accumulate, slot, buffer, event, valid)
        return event

    @staticmethod
    @torch.no_grad()
    def _accumulate(slot, buffer, event, valid):
        with nvtx_range(lambda: f"fsdp.cpu_grad.wait_d2h bucket={buffer.bucket_id}"):
            event.synchronize()
        with nvtx_range(lambda: f"fsdp.cpu_grad.accumulate bucket={buffer.bucket_id}"):
            if valid:
                main_grad = buffer.read_cpu_data()
                main_grad.add_(slot)
            else:
                main_grad = buffer.new_cpu_data()
                main_grad.copy_(slot)
            buffer.store_cpu_data(main_grad)

    def wait(self) -> None:
        """Drain the worker before finalizing gradients or starting another iteration."""
        for task in self.pending.values():
            task.result()
        self.pending.clear()
