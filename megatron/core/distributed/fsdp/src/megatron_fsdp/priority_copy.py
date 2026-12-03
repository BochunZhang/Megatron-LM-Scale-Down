# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bound the queued CUDA DMA work so urgent transfers can pass bulk transfers."""

import heapq
import itertools
import threading
import weakref
from concurrent.futures import Future
from dataclasses import dataclass
from enum import IntEnum

import torch


class CopyPriority(IntEnum):
    """Priority among ready copies in one direction, smallest value first."""

    ACTIVATION = 0
    WEIGHT_DEMAND = 1
    WEIGHT = 2
    BULK = 3


class CopyTask:
    """CUDA completion with host publication before consumers enqueue a wait."""

    def __init__(self) -> None:
        self._recorded = threading.Event()
        self._event = torch.cuda.Event(blocking=True)
        self._error: BaseException | None = None

    def _record(self, stream: torch.cuda.Stream) -> None:
        self._event.record(stream)
        self._recorded.set()

    def _fail(self, error: BaseException) -> None:
        self._error = error
        self._recorded.set()

    def _check_error(self) -> None:
        if self._error is not None:
            raise RuntimeError("Priority CUDA copy failed.") from self._error

    def wait(self, stream: torch.cuda.Stream | None = None) -> None:
        """Wait for event publication, then order a CUDA consumer after the copy."""
        self._recorded.wait()
        self._check_error()
        self._event.wait(stream)

    def query(self) -> bool:
        """Report whether all chunks have completed."""
        if not self._recorded.is_set():
            return False
        self._check_error()
        return self._event.query()

    def synchronize(self) -> None:
        """Wait on the host until all chunks have completed."""
        self._recorded.wait()
        self._check_error()
        self._event.synchronize()


@dataclass
class _Copy:
    dst: torch.Tensor
    src: torch.Tensor
    dependencies: tuple[torch.cuda.Event | CopyTask | Future, ...]
    priority: CopyPriority
    label: str
    completion: CopyTask
    offset: int = 0


class _CopyDirection:
    def __init__(self, device: torch.device, chunk_bytes: int) -> None:
        self._chunk_bytes = chunk_bytes
        self._device = device
        self._stream = torch.cuda.Stream(device=device)
        self._condition = threading.Condition()
        self._queue: list[tuple[int, int, _Copy]] = []
        self._sequence = itertools.count()
        self._closing = False
        self._worker = threading.Thread(target=self._run, name="fsdp-copy-engine", daemon=True)
        self._worker.start()

    def submit(self, copy: _Copy) -> None:
        with self._condition:
            if self._closing:
                raise RuntimeError("The priority CUDA copy worker has already closed.")
            heapq.heappush(self._queue, (copy.priority, next(self._sequence), copy))
            self._condition.notify()

    def close(self) -> None:
        with self._condition:
            self._closing = True
            self._condition.notify()
        self._worker.join()

    def _take_ready_heads(self, limit: int) -> dict[CopyPriority, tuple[int, int, _Copy]]:
        """Take the oldest ready request from up to `limit` distinct priorities."""
        with self._condition:
            while self._queue or not self._closing:
                waiting = []
                ready = {}
                while self._queue and len(ready) < limit:
                    entry = heapq.heappop(self._queue)
                    copy = entry[2]
                    if copy.priority in ready:
                        waiting.append(entry)
                        continue
                    try:
                        if all(_dependency_ready(dependency) for dependency in copy.dependencies):
                            ready[copy.priority] = entry
                            continue
                    except Exception as error:
                        copy.completion._fail(error)
                        continue
                    waiting.append(entry)
                for entry in waiting:
                    heapq.heappush(self._queue, entry)
                if ready or (self._closing and not self._queue):
                    return ready
                # A producer may complete on another stream without submitting
                # another copy. Check its CUDA event even without a host wakeup.
                self._condition.wait(timeout=0.00005 if self._queue else None)
            return {}

    def _next_ready(self) -> tuple[int, int, _Copy] | None:
        return next(iter(self._take_ready_heads(1).values()), None)

    def _copy_chunk(self, copy: _Copy, chunk_done: torch.cuda.Event) -> bool:
        begin = copy.offset
        if begin == 0:
            gpu_tensor = copy.src if copy.src.is_cuda else copy.dst
            if gpu_tensor.is_cuda:
                gpu_tensor.record_stream(self._stream)
        length = max(1, self._chunk_bytes // copy.src.element_size())
        end = min(begin + length, copy.src.numel())
        final = end == copy.src.numel()
        with torch.cuda.nvtx.range(copy.label):
            copy.dst[begin:end].copy_(copy.src[begin:end], non_blocking=True)
            if final:
                copy.completion._record(self._stream)
            else:
                chunk_done.record(self._stream)
        # Queue depth one per direction. A new high-priority task can pass at
        # the next chunk boundary even if the bulk task was submitted first.
        if final:
            copy.completion.synchronize()
        else:
            chunk_done.synchronize()
        copy.offset = end
        return final

    def _run(self) -> None:
        with torch.cuda.device(self._device), torch.cuda.stream(self._stream), torch.no_grad():
            chunk_done = torch.cuda.Event(blocking=True)
            while (entry := self._next_ready()) is not None:
                copy = entry[2]
                try:
                    if not self._copy_chunk(copy, chunk_done):
                        with self._condition:
                            heapq.heappush(self._queue, entry)
                except Exception as error:
                    copy.completion._fail(error)
                del copy, entry


def _dependency_ready(dependency: torch.cuda.Event | CopyTask | Future) -> bool:
    if not isinstance(dependency, Future):
        return dependency.query()
    if not dependency.done():
        return False
    dependency.result()
    return True


def _close_directions(directions: dict[bool, _CopyDirection]) -> None:
    for direction in directions.values():
        direction.close()


def _is_dense(tensor: torch.Tensor) -> bool:
    expected = 1
    for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
        if size > 1:
            if stride != expected:
                return False
            expected *= size
    return True


def _is_dma_copy(dst: torch.Tensor, src: torch.Tensor) -> bool:
    if src.is_cuda == dst.is_cuda:
        return False
    host = dst if src.is_cuda else src
    return (
        host.device.type == "cpu"
        and host.is_pinned()
        and src.layout == dst.layout == torch.strided
        and src.dtype == dst.dtype
        and src.shape == dst.shape
        and (
            (src.is_contiguous() and dst.is_contiguous())
            or (src.stride() == dst.stride() and _is_dense(src))
        )
        and not src.is_conj()
        and not dst.is_conj()
        and not src.is_neg()
        and not dst.is_neg()
    )


class PriorityCopyScheduler:
    """Schedule pinned-host transfers on two independent CUDA copy streams.

    A CUDA event makes producer and consumer ordering visible to CUDA. No CUDA
    kernel or stream memory wait is needed for DMA ordering. Only ready work
    reaches the copy engine, and at most one bounded chunk per direction sits
    ahead of newly submitted critical work on these streams.
    """

    def __init__(self, device: torch.device, chunk_bytes: int) -> None:
        if chunk_bytes <= 0:
            raise ValueError("Priority copy chunk size must be positive.")
        device = torch.device(device)
        self._device = (
            device if device.index is not None else torch.device("cuda", torch.cuda.current_device())
        )
        self._chunk_bytes = chunk_bytes
        self._directions: dict[bool, _CopyDirection] = {}
        self._shutdown = weakref.finalize(self, _close_directions, self._directions)
        self._shutdown.atexit = False
        self._closed = False
        self._lock = threading.Lock()

    def can_copy(self, dst: torch.Tensor, src: torch.Tensor) -> bool:
        """Return whether the two tensors can be copied by bounded pure DMA."""
        return (
            _is_dma_copy(dst, src)
            and src.element_size() <= self._chunk_bytes
            and (src if src.is_cuda else dst).device == self._device
        )

    def submit(
        self,
        dst: torch.Tensor,
        src: torch.Tensor,
        *,
        priority: CopyPriority,
        dependencies: tuple[torch.cuda.Event | CopyTask | Future, ...],
        label: str,
    ) -> CopyTask:
        """Submit an equal-dtype, shape-compatible pinned CPU/CUDA copy.

        Args:
            dst: Destination tensor.
            src: Source tensor.
            priority: Relative priority among ready transfers of this direction.
            dependencies: Recorded CUDA events, submitted copy tasks or host I/O futures.
            label: NVTX range for each DMA command.

        Returns:
            Completion usable by the host or a consuming CUDA stream.
        """
        if not self.can_copy(dst, src):
            raise ValueError("Priority copies require matching dense tensors and pinned host memory.")
        # Equal dense strides let us copy the physical order with no layout
        # conversion kernel. Retain both backing allocations until DMA ends.
        copy = _Copy(
            dst.detach().as_strided((dst.numel(),), (1,)),
            src.detach().as_strided((src.numel(),), (1,)),
            dependencies,
            priority,
            label,
            CopyTask(),
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("The priority CUDA copy scheduler has already closed.")
            direction = self._directions.get(src.is_cuda)
            if direction is None:
                direction = self._make_direction()
                self._directions[src.is_cuda] = direction
            direction.submit(copy)
        return copy.completion

    def _make_direction(self):
        return _CopyDirection(self._device, self._chunk_bytes)

    def close(self) -> None:
        """Finish pending copies and stop the workers."""
        with self._lock:
            self._closed = True
        self._shutdown()
