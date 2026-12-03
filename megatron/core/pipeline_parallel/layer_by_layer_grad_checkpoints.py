# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Stage layer-group boundary gradients outside the compute stream."""

import os
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Literal

import torch

from megatron.core.distributed.fsdp.src.megatron_fsdp.offload import NVMeOffload
from megatron.core.distributed.fsdp.src.megatron_fsdp.priority_copy import (
    CopyPriority,
    CopyTask,
    PriorityCopyScheduler,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.storage_queue import (
    NativeStorageQueue,
    StoragePriority,
)

_DeviceReady = CopyTask | torch.cuda.Event
_Completion = _DeviceReady | Future


@dataclass
class _Slot:
    host: torch.Tensor | None = None
    device_tensor: torch.Tensor | None = None
    stored: _Completion | None = None
    read: Future[None] | None = None
    reload: _DeviceReady | None = None
    activation_tail: tuple[_Completion, ...] = ()
    activation_acquired: bool = False


@dataclass
class _Staging:
    host: torch.Tensor
    storage: torch.Tensor
    pending: CopyTask | Future[None] | None = None


@dataclass(frozen=True)
class _GradientReload:
    tensor: torch.Tensor
    ready: _DeviceReady


class LayerByLayerGradientCheckpoints:
    """Store layer-group boundary gradients in device memory, pinned DRAM or NVMe.

    The backward schedule issues gradient operations in order. Activation
    staging can share CPU slots and publish its completion from a worker.
    The copy scheduler owns each GPU gradient until D2H has completed. NVMe
    uses up to two pinned slots per direction regardless of microbatch count.

    Args:
        tier: Keep checkpoints on the GPU, in pinned DRAM or on native NVMe.
        nvme_path: Rank-local swap directory for the NVMe tier.
        num_microbatches: Maximum number of simultaneous boundary checkpoints.
        copy_scheduler: Copy scheduler for the CPU and NVMe tiers.
    """

    def __init__(
        self,
        *,
        tier: Literal["gpu", "cpu", "nvme"],
        nvme_path: str | Path | None,
        num_microbatches: int,
        copy_scheduler: PriorityCopyScheduler | None,
    ) -> None:
        if tier not in ("gpu", "cpu", "nvme") or (tier == "nvme" and nvme_path is None):
            raise ValueError("Gradient checkpoints require the GPU tier, CPU tier or an NVMe path.")
        if num_microbatches < 1:
            raise ValueError("Gradient checkpoints require at least one microbatch.")
        if tier != "gpu" and copy_scheduler is None:
            raise ValueError("Gradient checkpoints require a priority copy scheduler.")

        self._tier = tier
        self._root = Path(nvme_path) if tier == "nvme" else None
        self._slots: list[_Slot | None] = [None] * num_microbatches
        self._slot_lock = Lock()
        self._copy_scheduler = copy_scheduler
        self._allocation_stream: torch.cuda.Stream | None = None
        self._geometry: tuple[torch.Size, torch.dtype, torch.device] | None = None
        self._directory: TemporaryDirectory | None = None
        self._filename: str | None = None
        self._queue: NativeStorageQueue | None = None
        self._writer: ThreadPoolExecutor | None = None
        self._reader: ThreadPoolExecutor | None = None
        self._write_pool: list[_Staging] = []
        self._read_pool: list[_Staging] = []
        self._next_write = self._next_read = 0
        self._stride = 0
        self._closed = False

    def _reserve_swap(self, nbytes: int) -> None:
        assert self._root is not None
        align = NVMeOffload.io_alignment
        self._stride = (nbytes + align - 1) // align * align
        self._root.mkdir(parents=True, exist_ok=True)
        queue = NativeStorageQueue.for_device(self._root.stat().st_dev)
        directory = TemporaryDirectory(dir=self._root, prefix=f"mfsdp-grad-{os.getpid()}-")
        filename = str(Path(directory.name) / "gradients.bin")
        try:
            with open(filename, "xb") as swap:
                os.posix_fallocate(swap.fileno(), 0, self._stride * len(self._slots))
        except BaseException:
            directory.cleanup()
            raise
        self._directory, self._filename, self._queue = directory, filename, queue
        self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="layer-group-grad-write")
        self._reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="layer-group-grad-read")

    def _get_slot(self, microbatch: int) -> _Slot | None:
        if self._closed:
            raise RuntimeError("Gradient checkpoints are already closed.")
        if not 0 <= microbatch < len(self._slots):
            raise IndexError("Gradient checkpoint microbatch is outside the configured slots.")
        return self._slots[microbatch]

    def _initialize_geometry(self, tensor: torch.Tensor) -> None:
        shape, dtype, device = tensor.shape, tensor.dtype, tensor.device
        if device.type != "cuda" or not shape.numel():
            raise ValueError("A gradient checkpoint requires a nonempty CUDA tensor.")
        geometry = (shape, dtype, device)
        if self._geometry is None:
            if self._root is not None:
                self._reserve_swap(tensor.nbytes)
                depth = min(2, len(self._slots))
                self._write_pool = [self._allocate_staging(tensor) for _ in range(depth)]
                self._read_pool = [self._allocate_staging(tensor) for _ in range(depth)]
            self._geometry = geometry
        elif geometry != self._geometry:
            raise ValueError("Layer-group checkpoint shape, dtype or device changed.")

    def _slot_for_write(self, microbatch: int, tensor: torch.Tensor) -> _Slot:
        slot = self._get_slot(microbatch)
        if slot is not None:
            if slot.activation_acquired:
                raise RuntimeError("An acquired activation slot has no published completion.")
            if slot.stored is not None and slot.reload is None:
                raise RuntimeError("A checkpoint must be prefetched before reusing its microbatch slot.")
        self._initialize_geometry(tensor)
        if slot is None:
            slot = _Slot()
            if self._tier == "cpu":
                slot.host = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
            self._slots[microbatch] = slot
        return slot

    def acquire_activation_slot(
        self, microbatch: int, tensor: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[_Completion, ...]]:
        """Acquire the CPU slot and return dependencies for its next use.

        The caller must order its new operation after every dependency and
        publish the completion before any other writer acquires the slot.
        """
        if self._tier != "cpu":
            raise RuntimeError("Only CPU gradient checkpoints can share pinned activation slots.")
        with self._slot_lock:
            slot = self._slot_for_write(microbatch, tensor)
            assert slot.host is not None
            slot.activation_acquired = True
            waits = slot.activation_tail
            if slot.reload is not None:
                waits += (slot.reload,)
            return slot.host, waits

    def mark_activation_slot(self, microbatch: int, pending: _Completion) -> None:
        """Publish an activation operation that uses the acquired CPU slot.

        The first publication retires the previous generation. Additional
        publications register independent readers of this generation.
        """
        if pending is None:
            raise ValueError("Publishing an activation slot requires a completion.")
        with self._slot_lock:
            slot = self._get_slot(microbatch)
            if slot is None or not (slot.activation_acquired or slot.activation_tail):
                raise RuntimeError("No activation owns this checkpoint slot.")
            if slot.activation_acquired:
                slot.activation_acquired = False
                slot.stored = slot.read = slot.reload = None
                slot.activation_tail = (pending,)
            else:
                slot.activation_tail += (pending,)

    def _allocate_staging(self, dx: torch.Tensor) -> _Staging:
        align = NVMeOffload.buffer_alignment
        allocation = torch.empty(self._stride + align - 1, dtype=torch.uint8, device="cpu", pin_memory=True)
        offset = -allocation.data_ptr() % align
        storage = allocation[offset : offset + self._stride]
        storage[dx.nbytes :].zero_()
        return _Staging(storage[: dx.nbytes].view(dx.dtype).view(dx.shape), storage)

    @staticmethod
    def _wait_for(*operations: _Completion | None) -> None:
        for operation in operations:
            if isinstance(operation, Future):
                operation.result()
            elif operation is not None:
                operation.synchronize()

    def _io_after(
        self, after: Future[None], storage: torch.Tensor, microbatch: int, *, write: bool
    ) -> Future[None]:
        assert self._queue is not None and self._filename is not None
        completion: Future[None] = Future()
        completion.set_running_or_notify_cancel()

        def finish(request: Future[None]) -> None:
            try:
                request.result()
            except BaseException as error:
                completion.set_exception(error)
            else:
                completion.set_result(None)

        def submit(prerequisite: Future[None]) -> None:
            try:
                prerequisite.result()
                priority = StoragePriority.ACTIVATION_WRITE if write else StoragePriority.ACTIVATION_READ
                request = self._queue.transfer(
                    memoryview(storage.numpy()),
                    self._filename,
                    write=write,
                    offset=microbatch * self._stride,
                    priority=priority,
                )
            except BaseException as error:
                completion.set_exception(error)
            else:
                request.add_done_callback(finish)

        after.add_done_callback(submit)
        return completion

    def save(self, microbatch: int, dx: torch.Tensor) -> None:
        """Enqueue a boundary gradient as soon as its producer submits compute."""
        with self._slot_lock:
            slot = self._slot_for_write(microbatch, dx)
            dx = dx.detach()
            if self._tier == "gpu":
                slot.device_tensor = dx
                slot.stored = torch.cuda.current_stream(dx.device).record_event()
                slot.reload = None
            else:
                self._save_to_host(microbatch, slot, dx.contiguous())

    def _save_to_host(self, microbatch: int, slot: _Slot, dx: torch.Tensor) -> None:
        assert self._copy_scheduler is not None
        staging = None
        host = slot.host
        if self._write_pool:
            staging = self._write_pool[self._next_write]
            self._next_write = (self._next_write + 1) % len(self._write_pool)
            host = staging.host
        assert host is not None
        previous_write = staging.pending if staging is not None else None
        producer = torch.cuda.current_stream(dx.device).record_event()
        # Preserve any activation readers. NVMe also waits for the previous
        # write from its staging slot and the previous read from its file extent.
        dependencies = tuple(dep for dep in (producer, slot.reload, previous_write) if dep is not None)
        ready = self._copy_scheduler.submit(
            host,
            dx,
            priority=CopyPriority.ACTIVATION,
            dependencies=dependencies + slot.activation_tail,
            label=f"gradient.checkpoint.d2h microbatch={microbatch}",
        )
        slot.stored, slot.read, slot.reload = ready, None, None
        slot.activation_tail = ()
        if staging is not None:
            assert self._writer is not None
            staging.pending = ready
            after = self._writer.submit(ready.synchronize)
            slot.stored = self._io_after(after, staging.storage, microbatch, write=True)
            staging.pending = slot.stored

    def prefetch(self, microbatch: int) -> _GradientReload:
        """Queue a checkpoint reload while the compute stream can do other work."""
        with self._slot_lock:
            slot = self._get_slot(microbatch)
            if (
                slot is None
                or slot.stored is None
                or slot.read is not None
                or slot.reload is not None
                or slot.activation_acquired
            ):
                raise RuntimeError("Gradient prefetch requires a saved checkpoint without a pending reload.")
            if self._tier == "gpu":
                assert slot.device_tensor is not None and not isinstance(slot.stored, Future)
                tensor, slot.device_tensor = slot.device_tensor, None
                slot.reload = slot.stored
                return _GradientReload(tensor, slot.reload)
            return self._prefetch_from_host(microbatch, slot)

    def _prefetch_from_host(self, microbatch: int, slot: _Slot) -> _GradientReload:
        assert self._copy_scheduler is not None and self._geometry is not None and slot.stored is not None
        if self._allocation_stream is None:
            self._allocation_stream = torch.cuda.Stream(device=self._geometry[2])
        ready = slot.stored
        staging = None
        host = slot.host
        if self._read_pool:
            assert self._reader is not None
            staging = self._read_pool[self._next_read]
            self._next_read = (self._next_read + 1) % len(self._read_pool)
            host = staging.host
            # The previous H2D may still be reading this staging slot. Keep
            # its wait off both the compute thread and the D2H writer.
            after = self._reader.submit(self._wait_for, ready, staging.pending)
            slot.read = self._io_after(after, staging.storage, microbatch, write=False)
            staging.pending = slot.read
            ready = slot.read
        assert host is not None
        with torch.cuda.stream(self._allocation_stream):
            tensor = torch.empty_like(host, device=self._allocation_stream.device, pin_memory=False)
            allocation = self._allocation_stream.record_event()
        slot.reload = self._copy_scheduler.submit(
            tensor,
            host,
            priority=CopyPriority.ACTIVATION,
            dependencies=(ready, allocation),
            label=f"gradient.checkpoint.h2d microbatch={microbatch}",
        )
        if staging is not None:
            staging.pending = slot.reload
        return _GradientReload(tensor, slot.reload)

    def take(self, reload: _GradientReload) -> torch.Tensor:
        """Order the current compute stream after this microbatch's reload."""
        tensor = reload.tensor
        stream = torch.cuda.current_stream(tensor.device)
        reload.ready.wait(stream)
        tensor.record_stream(stream)
        return tensor

    def close(self) -> None:
        """Drain copies and storage before releasing the slots and swap file."""
        with self._slot_lock:
            if self._closed:
                return
            self._closed = True
            first_error = None
            operations = []
            for slot in self._slots:
                if slot is None:
                    continue
                if slot.activation_acquired:
                    first_error = RuntimeError("An acquired activation slot has no published completion.")
                operations.extend((slot.stored, slot.read, slot.reload, *slot.activation_tail))
            operations.extend(staging.pending for staging in (*self._write_pool, *self._read_pool))
        for pending in operations:
            try:
                self._wait_for(pending)
            except BaseException as error:
                if first_error is None:
                    first_error = error
        for executor in (self._writer, self._reader):
            if executor is not None:
                executor.shutdown()
        if self._directory is not None:
            self._directory.cleanup()
        self._slots.clear()
        self._write_pool.clear()
        self._read_pool.clear()
        if first_error is not None:
            raise first_error
