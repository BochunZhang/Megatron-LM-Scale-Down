# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU arbitration for pre-enqueued pinned host DMA chunks."""

import ctypes
import os
from collections import deque
from concurrent.futures import Future

import torch
import triton
import triton.language as tl

from .priority_copy import CopyPriority, PriorityCopyScheduler, _Copy


@triton.jit
def _load_signal(address):
    # DMA and stream memory operations can change these flags during a kernel.
    return tl.inline_asm_elementwise(
        "ld.acquire.sys.global.b32 $0, [$1];",
        constraints="=r,l",
        args=[address],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit(do_not_specialize=["chunks"])
def _grant_chunks(flags, chunks, num_priorities: tl.constexpr):
    """Spend a bounded number of grants, choosing among all ready queues."""
    lanes = tl.arange(0, num_priorities)
    for _ in range(chunks):
        granted = _load_signal(flags + num_priorities + lanes)
        ready = _load_signal(flags + lanes)
        priority = tl.min(tl.where(ready > granted, lanes, num_priorities), axis=0)
        while priority == num_priorities:
            ready = _load_signal(flags + lanes)
            priority = tl.min(tl.where(ready > granted, lanes, num_priorities), axis=0)
        seq = tl.sum(tl.where(lanes == priority, granted, 0), axis=0) + 1
        tl.atomic_xchg(flags + num_priorities + priority, seq, sem="release", scope="sys")
        # StreamWriteValue32 follows the actual DMA, so the next grant cannot
        # overtake a chunk already given to the copy engine.
        done = flags + 2 * num_priorities + priority
        completed = _load_signal(done)
        while completed < seq:
            completed = _load_signal(done)


class _StreamMemoryOps:
    def __init__(self):
        self._driver = ctypes.CDLL("libcuda.so.1")
        self._wait = self._symbol("cuStreamWaitValue32")
        self._write = self._symbol("cuStreamWriteValue32")

    def _symbol(self, name):
        func = getattr(self._driver, name + "_v2", None)
        if func is None:
            func = getattr(self._driver, name)
        func.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
        func.restype = ctypes.c_int
        return func

    @staticmethod
    def _call(op, stream, address, value):
        # Flag 0 is GEQ for a wait and the default memory barrier for a write.
        status = op(stream.cuda_stream, address, value, 0)
        if status:
            raise RuntimeError(f"{op.__name__} failed with CUDA error {status}.")

    def wait(self, stream, address, value):
        self._call(self._wait, stream, address, value)

    def write(self, stream, address, value):
        self._call(self._write, stream, address, value)


class _GpuCopyDirection:
    """Expose independent FIFO streams so a gated low-priority copy cannot block a high one."""

    def __init__(self, device: torch.device, chunk_bytes: int):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("GPU priority copies must be queued outside CUDA graph capture.")
        self._device = device
        self._chunk_bytes = chunk_bytes
        self._num_priorities = len(CopyPriority)
        self._next = [0] * self._num_priorities
        self._inflight = [deque() for _ in self._next]
        self._memop = _StreamMemoryOps()
        self._arbiter = torch.cuda.Stream(device=device)
        self._dma = [torch.cuda.Stream(device=device) for _ in self._next]
        self._publish = [torch.cuda.Stream(device=device) for _ in self._next]
        with torch.cuda.stream(self._arbiter):
            # Layout: ready end, last granted chunk, last completed chunk.
            self._flags = torch.zeros(3 * self._num_priorities, device=device, dtype=torch.int32)
            # Check driver support and compile before any consumer is gated.
            self._memop.write(self._arbiter, self._address(0), 0)
            self._memop.wait(self._arbiter, self._address(0), 0)
            _grant_chunks[(1,)](self._flags, 0, self._num_priorities, num_warps=1)
            initialized = self._arbiter.record_event()
        for stream in (*self._dma, *self._publish):
            stream.wait_event(initialized)

    def _address(self, index):
        return self._flags.data_ptr() + 4 * index

    def _publish_grants(self, priority, first, count):
        self._next[priority] = first + count
        self._memop.write(self._publish[priority], self._address(priority), first + count)
        with torch.cuda.stream(self._arbiter):
            _grant_chunks[(1,)](self._flags, count, self._num_priorities, num_warps=1)

    def submit(self, copy: _Copy) -> None:
        """Post the whole request and record its CUDA tail event before returning."""
        with torch.cuda.device(self._device), torch.no_grad():
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("GPU priority copies must be queued outside CUDA graph capture.")
            priority = int(copy.priority)
            inflight = self._inflight[priority]
            while inflight and inflight[0].completion.query():
                inflight.popleft()

            stream = self._dma[priority]
            publish = self._publish[priority]
            length = self._chunk_bytes // copy.src.element_size()
            chunks = (copy.src.numel() + length - 1) // length
            first = self._next[priority]
            if first + chunks >= 2**31:
                raise RuntimeError("GPU priority-copy sequence counter exhausted.")
            with torch.cuda.stream(publish):
                for dependency in copy.dependencies:
                    if isinstance(dependency, Future):
                        dependency.result()
                    else:
                        dependency.wait(publish)
                prerequisites = publish.record_event()

            if not chunks:
                copy.completion._record(publish)
                return

            granted = self._address(self._num_priorities + priority)
            done = self._address(2 * self._num_priorities + priority)
            gpu = copy.src if copy.src.is_cuda else copy.dst
            posted = 0
            with torch.cuda.stream(stream):
                # Keep producer dependencies visible to CUDA as well as the
                # ready flag used by the GPU arbiter.
                stream.wait_event(prerequisites)
                gpu.record_stream(stream)
                try:
                    for start in range(0, copy.src.numel(), length):
                        end = min(start + length, copy.src.numel())
                        seq = first + posted + 1
                        self._memop.wait(stream, granted, seq)
                        try:
                            with torch.cuda.nvtx.range(copy.label):
                                copy.dst[start:end].copy_(copy.src[start:end], non_blocking=True)
                        finally:
                            # Pair a successfully posted wait with its completion,
                            # even if a framework error aborts the copy itself.
                            self._memop.write(stream, done, seq)
                            posted += 1
                finally:
                    if posted:
                        copy.completion._record(stream)
                        inflight.append(copy)
                        self._publish_grants(priority, first, posted)

    def close(self) -> None:
        """Drain device grants and transfers before releasing the request buffers."""
        with torch.cuda.device(self._device):
            self._arbiter.synchronize()
            for stream, inflight in zip(self._dma, self._inflight, strict=True):
                stream.synchronize()
                inflight.clear()


class GpuPriorityCopyScheduler(PriorityCopyScheduler):
    """Pre-enqueue pinned-host copies and choose their chunk order on the GPU."""

    def _make_direction(self) -> _GpuCopyDirection:
        if os.environ.get("CUDA_LAUNCH_BLOCKING") == "1":
            raise RuntimeError("GPU priority copies require asynchronous CUDA launches.")
        with torch.cuda.device(self._device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("GPU priority copies must be initialized outside graph capture.")
            return _GpuCopyDirection(self._device, self._chunk_bytes)
