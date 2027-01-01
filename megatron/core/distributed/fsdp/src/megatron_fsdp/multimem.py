# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host producer, GPU ticket waits and per-CTA tracing for NCCL multimem."""

from __future__ import annotations

import csv
import ctypes as ct
import json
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


class _PlanTask(ct.Structure):
    _fields_ = [("task", _Descriptor), ("pause_cycles", ct.c_uint32), ("qos", ct.c_uint32)]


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


@dataclass(frozen=True)
class MultimemOptions:
    """Runtime settings for one GPU. Cycles are independent per direction."""

    overlap: bool = False
    qos: bool = False
    ag_cycles: int = 0
    rs_cycles: int = 0
    ag_warps: int = 0
    rs_warps: int = 0

    def warp_layout(self, prefix: int) -> tuple[int, ...]:
        """Single-direction batches keep all 16 warps on the existing kernel."""
        return (self.ag_warps, self.rs_warps) if prefix and self.ag_warps else ()

    def __post_init__(self) -> None:
        if self.ag_warps or self.rs_warps:
            if (
                not self.overlap
                or min(self.ag_warps, self.rs_warps) <= 0
                or (self.ag_warps + self.rs_warps not in (8, 16) and (self.ag_warps, self.rs_warps) != (6, 6))
            ):
                raise ValueError("AG and RS warps require overlap and positive counts summing to 8 or 16, or 6+6")
        if not all(0 <= n <= 0xFFFFFFFF for n in (self.ag_cycles, self.rs_cycles)):
            raise ValueError("Multimem pauses must fit unsigned 32-bit SM cycles")

    def ag_cycles_for_batch(self, rs_prefix: int) -> int:
        """In overlap mode, throttle AG only when it shares a grid with RS."""
        return self.ag_cycles if not self.overlap or rs_prefix else 0

    @property
    def extended(self) -> bool:
        """Whether this request needs the extended NCCL producer API."""
        return bool(self.overlap or self.qos or self.ag_cycles or self.rs_cycles)


_qos_address: int | None = None
_qos_start: tuple[int, ...] | None = None


def enable_tp_qos(lib: ct.CDLL) -> None:
    """Bind TE to the current CUDA device's NCCL-owned reference counter."""
    global _qos_address
    get_address = getattr(lib, "ncclMultimemQosAddress", None)
    if get_address is None:
        raise RuntimeError("TP QoS requires NCCL with ncclMultimemQosAddress")
    from transformer_engine.common import _TE_LIB_CTYPES

    register = getattr(_TE_LIB_CTYPES, "nvte_set_tp_qos_v1", None)
    if register is None:
        raise RuntimeError("TP QoS requires TE with nvte_set_tp_qos_v1")
    get_address.argtypes, get_address.restype = [ct.POINTER(ct.c_void_p)], ct.c_int
    register.argtypes, register.restype = [ct.c_void_p], ct.c_int
    flag = ct.c_void_p()
    if get_address(ct.byref(flag)) or not flag.value or register(flag):
        raise RuntimeError("Cannot share NCCL TP QoS state with TE on this GPU")
    _qos_address = flag.value


def _read_qos() -> tuple[int, ...] | None:
    # Bridge synchronizes before BOTH trace boundaries. No polling on the host.
    if _qos_address is None:
        return None
    values = (ct.c_uint32 * 5)()
    copy = ct.CDLL("libcuda.so.1").cuMemcpyDtoH_v2
    copy.argtypes, copy.restype = [ct.c_void_p, ct.c_uint64, ct.c_size_t], ct.c_int
    if copy(values, _qos_address, ct.sizeof(values)) or values[0] or values[1] != values[2]:
        raise RuntimeError(f"Unbalanced TP QoS at capture boundary: {list(values)}")
    return tuple(values)


def bind_multimem(lib: ct.CDLL, options: MultimemOptions = MultimemOptions()) -> None:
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
    if options.extended:
        specs["StartEx"] = [*specs["Start"], u32, u32, u32, u32]
    if options.ag_warps:
        specs["StartWarp"] = [*specs["StartEx"], u32, u32]
        specs["PlanRecordWarp"] = [
            ptr, ptr, ct.c_int, u32, ct.POINTER(_PlanTask), u32, ptr, ptr, ct.c_size_t, ptr, u32, u32
        ]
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
    global _capture, _qos_start
    _qos_start = _read_qos()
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
    if _qos_start is not None:
        end = _read_qos()
        keys = ("active", "enters", "leaves", "ag_warp_holds", "rs_warp_holds")
        counts = {k: (b - a) & 0xFFFFFFFF for k, a, b in zip(keys, _qos_start, end)}
        (path / f"qos-{rank}.json").write_text(json.dumps(counts, indent=2) + "\n")
        if not counts["enters"]:
            raise RuntimeError("TE issued no TP QoS updates during profiling")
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
                            cta
                            + (batch.ctas if batch.rs_prefix and not batch.options.ag_warps
                               and ticket > batch.rs_prefix else 0),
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

    def __init__(
        self,
        lib: ct.CDLL,
        ctas: int,
        capacity: int,
        device: torch.device,
        *,
        options: MultimemOptions = MultimemOptions(),
    ) -> None:
        self.options = options
        self.rs_prefix = 0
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

    def _split(self, tasks, descs):
        if self.options.overlap:
            nr = sum(desc.kind for desc in descs)
            if 0 < nr < len(descs):
                if self.ctas > 6:
                    raise ValueError("AG/RS overlap needs at most six CTAs per direction")
                if any(desc.kind != (i < nr) for i, desc in enumerate(descs)):
                    raise ValueError("Expected an RS prefix followed by AGs")

                # The two directions may run concurrently only on independent buffers.
                def spans(entries):
                    for task in entries:
                        for buf in (task.send, task.recv):
                            addr = buf.data_ptr()
                            yield addr, addr + buf.numel() * buf.element_size()

                rs, ag = list(spans(tasks[:nr])), list(spans(tasks[nr:]))
                if any(a < d and c < b for a, b in rs for c, d in ag):
                    raise ValueError("Overlapping FSDP3 RS and AG buffers cannot run concurrently")
                return nr
        return 0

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
        options = self.options
        self.rs_prefix = self._split(tasks, descs)
        args = (
            self.ptr,
            self.capacity,
            comm,
            None,
            self.ctas,
            stream.cuda_stream,
            started.cuda_event,
        )
        if options.extended:
            layout = options.warp_layout(self.rs_prefix)
            start = self.lib.ncclMultimemStartWarp if layout else self.lib.ncclMultimemStartEx
            self.check(
                start(
                    *args,
                    self.rs_prefix,
                    options.ag_cycles_for_batch(self.rs_prefix),
                    options.rs_cycles,
                    3 if options.qos else 0,
                    *layout,
                )
            )
        else:
            self.check(self.lib.ncclMultimemStart(*args))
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


class MultimemGraphBatch(MultimemQueue):
    """A single immutable HBM slice. All its tickets retire at the kernel boundary."""

    def __init__(self, lib, ctas, options, streams, storage, stream, tasks, group, comm, *, started=None):
        self.streams = streams
        self.lib = lib
        self.ctas = ctas
        self.options = options
        descriptors = [task.descriptor(group, stream) for task in tasks]
        prefix = self._split(tasks, descriptors)
        ag_cycles = options.ag_cycles_for_batch(prefix)
        batch = (_PlanTask * len(tasks))(
            *(
                _PlanTask(d, options.rs_cycles if d.kind else ag_cycles, int(options.qos))
                for d in descriptors
            )
        )
        host, device, size = storage
        layout = options.warp_layout(prefix)
        if started is not None:
            # Capture the startup edge separately from the completion event below.
            record = lib.ncclMultimemPlanRecordFirst
            layout = (*(layout or (0, 0)), started.cuda_event)
        else:
            record = lib.ncclMultimemPlanRecordWarp if layout else lib.ncclMultimemPlanRecord
        self.check(
            record(
                comm, None, ctas, prefix, batch, len(tasks), host, device, size, stream.cuda_stream, *layout
            )
        )
        self.finished = stream.record_event()

    def wait(self, ticket: int, stream: torch.cuda.Stream) -> None:
        """Use a graph edge instead of polling a CPU ticket from a previous replay."""
        self.streams.add(stream)
        stream.wait_event(self.finished)

    def retain_until(self, event: torch.cuda.Event) -> None:
        """Graph storage is retained by the graph itself."""


def bind_multimem_plan(lib: ct.CDLL, *, launch_first: bool = False) -> int:
    """Validate the capture ABI before starting training and return the HBM entry size."""
    ptr, u32 = ct.c_void_p, ct.c_uint32
    if not hasattr(lib, "ncclMultimemPlanRecord") or not hasattr(lib, "ncclMultimemPlanEntrySize"):
        raise RuntimeError("Full iteration FSDP3 needs the current persistent NCCL Plan library")
    lib.ncclMultimemPlanRecord.argtypes = [
        ptr, ptr, ct.c_int, u32, ct.POINTER(_PlanTask), u32, ptr, ptr, ct.c_size_t, ptr
    ]
    lib.ncclMultimemPlanRecord.restype = ct.c_int
    if launch_first:
        if not hasattr(lib, "ncclMultimemPlanRecordFirst"):
            raise RuntimeError("Rebuild persistent NCCL with ncclMultimemPlanRecordFirst for graph launch waits")
        lib.ncclMultimemPlanRecordFirst.argtypes = [
            *lib.ncclMultimemPlanRecord.argtypes, u32, u32, ptr
        ]
        lib.ncclMultimemPlanRecordFirst.restype = ct.c_int
    lib.ncclMultimemPlanEntrySize.argtypes = []
    lib.ncclMultimemPlanEntrySize.restype = ct.c_size_t
    size = lib.ncclMultimemPlanEntrySize()
    if not size:
        raise RuntimeError("Invalid NCCL Plan entry size")
    return size
