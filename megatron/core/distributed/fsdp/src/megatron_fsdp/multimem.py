# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host producer, GPU ticket waits and per-CTA tracing for NCCL multimem."""

from __future__ import annotations

import csv
import ctypes as ct
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist


class _Descriptor(ct.Structure):
    _fields_ = [
        ("send", ct.c_void_p),
        ("recv", ct.c_void_p),
        ("count", ct.c_size_t),
        ("dtype", ct.c_int),
        ("op", ct.c_int),
        ("kind", ct.c_int),
    ]


class _Row(ct.Structure):
    _fields_ = [
        ("start", ct.c_uint64),
        ("end", ct.c_uint64),
        ("ticket", ct.c_uint32),
        ("sm", ct.c_uint32),
    ]


_DTYPES = {
    torch.uint8: 1,
    torch.float16: 6,
    torch.float32: 7,
    torch.bfloat16: 9,
    torch.float8_e4m3fn: 10,
    torch.float8_e5m2: 11,
}
_OPS = {dist.ReduceOp.SUM: 0, dist.ReduceOp.MAX: 2, dist.ReduceOp.MIN: 3, dist.ReduceOp.AVG: 4}


@dataclass
class MultimemTask:
    """One AG (op=None) or RS. Keep distinct local shards and symmetric windows."""

    send: torch.Tensor
    recv: torch.Tensor
    op: dist.ReduceOp | None
    label: str

    def descriptor(self, group: dist.ProcessGroup, stream: torch.cuda.Stream) -> _Descriptor:
        """Validate the tensor layout before any CTA is allowed to poll."""
        rs = self.op is not None
        shard, full = (self.recv, self.send) if rs else (self.send, self.recv)
        if full.numel() != shard.numel() * group.size() or full.dtype != shard.dtype:
            raise ValueError("Invalid FSDP3 multimem shard")
        if full.dtype not in _DTYPES or (rs and (full.dtype == torch.uint8 or self.op not in _OPS)):
            raise ValueError(f"Unsupported multimem dtype or reduction: {full.dtype}, {self.op}")
        for tensor in (shard, full):
            if tensor.device != stream.device or not tensor.is_contiguous():
                raise ValueError("Multimem buffers must be contiguous on the communication device")
            tensor.record_stream(stream)
        return _Descriptor(
            self.send.data_ptr(),
            self.recv.data_ptr(),
            shard.numel(),
            _DTYPES[full.dtype],
            _OPS[self.op] if rs else 0,
            int(rs),
        )


def bind_multimem(lib: ct.CDLL) -> None:
    """Require the dynamic ABI. An older pair library must fail before training."""
    ptr, u32 = ct.c_void_p, ct.c_uint32
    specs = {
        "QueueSize": [u32],
        "Check": [ptr, ct.POINTER(_Descriptor)],
        "Start": [ptr, u32, ptr, ptr, ct.c_int, ptr, ptr],
        "Submit": [ptr, ct.POINTER(_Descriptor), ct.POINTER(u32)],
        "Stop": [ptr],
        "Wait": [ptr, u32, ptr],
        "Query": [ptr, ct.POINTER(u32)],
        "Trace": [ptr, u32, ct.c_int, ct.POINTER(_Row)],
    }
    for name, args in specs.items():
        fn = getattr(lib, "ncclMultimem" + name, None)
        if fn is None:
            raise RuntimeError(
                f"Rebuild NCCL 2.32.3 persistent-multimem-ag-rs: missing ncclMultimem{name}"
            )
        fn.argtypes = args
        fn.restype = ct.c_size_t if name == "QueueSize" else ct.c_int


# Pinned allocations are not protected by Tensor.record_stream. Retain them
# across pipeline destruction until both the grid and the last stream wait retire.
_inflight = deque()
_capture: list | None = None


def start_multimem_trace() -> None:
    """Begin a capture aligned to the Bridge cudaProfilerStart boundary."""
    global _capture
    _capture = []


def stop_multimem_trace(directory: str) -> None:
    """Export raw hardware timestamps after the capture, outside the training path."""
    global _capture
    batches, _capture = _capture, None
    if not batches:
        return
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    rank = dist.get_rank()
    with (path / f"rank-{rank}.csv").open("x", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "gpu_uuid",
                "launch_id",
                "rank",
                "cta",
                "ticket",
                "sm",
                "name",
                "dtype",
                "op",
                "start",
                "end",
                "label",
            ]
        )
        for launch, (batch, event) in enumerate(batches):
            event.synchronize()
            uuid = str(torch.cuda.get_device_properties(batch.device).uuid).removeprefix("GPU-")
            for ticket, (name, dtype, op, label) in enumerate(batch.labels, 1):
                for cta in range(batch.ctas):
                    row = _Row()
                    batch.check(batch.lib.ncclMultimemTrace(batch.ptr, ticket, cta, ct.byref(row)))
                    writer.writerow(
                        [
                            uuid,
                            launch,
                            rank,
                            cta,
                            ticket,
                            row.sm,
                            name,
                            dtype,
                            op,
                            row.start,
                            row.end,
                            label,
                        ]
                    )


class MultimemQueue:
    """One FIFO per contiguous communicator run. Close it before the hook returns."""

    def __init__(self, lib: ct.CDLL, ctas: int, capacity: int, device: torch.device) -> None:
        while _inflight and all(event.query() for event in _inflight[0][1]):
            _inflight.popleft()
        self.lib = lib
        self.ctas = ctas
        self.device = device
        self.capacity = capacity
        self.labels = []
        size = lib.ncclMultimemQueueSize(capacity)
        if not size:
            raise ValueError(f"Invalid FSDP3 queue capacity {capacity}")
        self.storage = torch.empty(size, device="cpu", dtype=torch.uint8, pin_memory=True)
        self.ptr = self.storage.data_ptr()

    def check(self, result: int) -> None:
        """Turn host submission errors into training failures."""
        if result:
            raise RuntimeError(
                f"NCCL multimem failure ({result}): {self.lib.ncclGetErrorString(result)!r}"
            )

    def launch(self, comm: int, group, stream, started, tasks: list[MultimemTask]) -> None:
        """Publish RS and AG requests after launch, then close without waiting for drain."""
        if len(tasks) != self.capacity:
            raise ValueError("Queue storage must cover the whole hook without slot reuse")
        descs = [task.descriptor(group, stream) for task in tasks]
        for task, desc in zip(tasks, descs):
            self.check(self.lib.ncclMultimemCheck(comm, ct.byref(desc)))
            if _capture is not None:
                name = (
                    "ncclSymkRun_ReduceScatter_LDMC" if desc.kind else "ncclSymkRun_AllGather_STMC"
                )
                self.labels.append((name, desc.dtype, desc.op, task.label))
        ticket = ct.c_uint32()
        self.check(
            self.lib.ncclMultimemStart(
                self.ptr,
                self.capacity,
                comm,
                None,
                self.ctas,
                stream.cuda_stream,
                started.cuda_event,
            )
        )
        try:
            # Never perform allocations, stream synchronizations or CUDA copies
            # between start and stop. Submit only publishes mapped host memory.
            for i, desc in enumerate(descs, 1):
                self.check(self.lib.ncclMultimemSubmit(self.ptr, ct.byref(desc), ct.byref(ticket)))
                if ticket.value != i:
                    raise RuntimeError("Non-monotonic NCCL multimem ticket")
        finally:
            self.check(self.lib.ncclMultimemStop(self.ptr))
            self.finished = stream.record_event()
            self._consumers = [self.finished]
            _inflight.append((self.storage, self._consumers))
        if _capture is not None:
            _capture.append((self, self.finished))

    def wait(self, ticket: int, stream: torch.cuda.Stream) -> None:
        """Insert a device wait for this task, independent of subsequent AGs."""
        self.check(self.lib.ncclMultimemWait(self.ptr, ticket, stream.cuda_stream))

    def retain_until(self, event: torch.cuda.Event) -> None:
        """Keep the mapped ticket alive through a second stream's last read."""
        self._consumers.append(event)
