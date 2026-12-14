# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stream-ordered FSDP-3 communication for GPU-resident, eager training."""

from __future__ import annotations

import ctypes as ct
import os
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist


class _CollConfig(ct.Structure):
    """NCCL 2.32 ncclCollConfig_t, including its launch-completion event."""

    _fields_ = [
        ("size", ct.c_size_t),
        ("magic", ct.c_uint),
        ("version", ct.c_uint),
        ("ext", ct.c_void_p),
        ("minCTAs", ct.c_int),
        ("maxCTAs", ct.c_int),
        ("nvlsCTAs", ct.c_int),
        ("cgaClusterSize", ct.c_int),
        ("algSelection", ct.c_void_p),
        ("forceAlgSelection", ct.c_int),
        ("CTAPolicy", ct.c_int),
        ("userProfilerTag", ct.c_uint64),
        ("launchCompletionEvent", ct.c_void_p),
    ]

    def __init__(self, event: int | None) -> None:
        unset = -(2**31)
        super().__init__(
            size=ct.sizeof(type(self)),
            magic=0xCAFEBEEF,
            version=23200,
            minCTAs=unset,
            maxCTAs=unset,
            nvlsCTAs=unset,
            cgaClusterSize=unset,
            forceAlgSelection=1,
            CTAPolicy=unset,
            launchCompletionEvent=event,
        )


def _loaded_nccl() -> ct.CDLL:
    # A ProcessGroupNCCL pointer belongs exclusively to the library which created it.
    libraries = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and os.path.basename(fields[5]).startswith("libnccl.so"):
            libraries.add(os.path.realpath(fields[5]))
    if len(libraries) != 1:
        raise RuntimeError(f"FSDP3 expected one loaded libnccl, found {sorted(libraries)}")
    return ct.CDLL(libraries.pop(), mode=os.RTLD_NOLOAD | os.RTLD_NOW)


class _NativeCollectives:
    """Borrow PyTorch communicators and their existing symmetric memory registrations."""

    def __init__(self, *, persistent: bool, launch_first: bool) -> None:
        lib = self.lib = _loaded_nccl()
        self.ctas = int(os.environ.get("NCCL_SYM_CTAS", "2")) if persistent else None
        if persistent and self.ctas not in (1, 2, 4, 8):
            raise ValueError("Persistent FSDP3 requires NCCL_SYM_CTAS in {1, 2, 4, 8}")
        version = ct.c_int()
        if lib.ncclGetVersion(ct.byref(version)) or version.value < 23200:
            raise RuntimeError("FSDP3 launch events require NCCL 2.32 or newer")
        if launch_first:
            driver = ct.c_int()
            if ct.CDLL("libcuda.so.1").cuDriverGetVersion(ct.byref(driver)) or driver.value < 12030:
                raise RuntimeError("FSDP3 launch completion events require CUDA driver >= 12.3")
        ptr = ct.c_void_p
        ag = [ptr, ptr, ct.c_size_t, ct.c_int]
        rs = [*ag, ct.c_int]
        lib.ncclGetErrorString.argtypes = [ct.c_int]
        lib.ncclGetErrorString.restype = ct.c_char_p
        lib.ncclAllGatherConfig.argtypes = [*ag, ptr, ptr, ct.POINTER(_CollConfig)]
        lib.ncclReduceScatterConfig.argtypes = [*rs, ptr, ptr, ct.POINTER(_CollConfig)]
        if persistent:
            if not hasattr(lib, "ncclPersistentReduceScatterAllGather"):
                raise RuntimeError(
                    "FSDP3 persistent fusion requires the NCCL 2.32.3 persistent-multimem-ag-rs build"
                )
            lib.ncclPersistentReduceScatterAllGather.argtypes = [*rs, *ag, ct.c_int, ptr, ptr, ptr]
        self._comms = {}

    def _comm(self, group: dist.ProcessGroup, device: torch.device) -> int:
        key = (group, device)
        if key not in self._comms:
            backend = group._get_backend(device)
            comm = backend._comm_ptr()
            if not comm:
                backend.eager_connect_single_device(device)
                comm = backend._comm_ptr()
            if not comm:
                raise RuntimeError("FSDP3 needs an initialized ProcessGroupNCCL communicator")
            self._comms[key] = comm
        return self._comms[key]

    def launch(self, group, stream, event, *, ag=None, rs=None) -> None:
        """Submit exactly one operation, without opening a PyTorch coalescing group."""
        lib = self.lib
        ag_args, rs_args = (), ()
        if ag is not None:
            shard, full = ag
            if full.numel() != shard.numel() * group.size() or full.dtype != shard.dtype:
                raise ValueError("Invalid FSDP3 AG shard")
            # AllGather is a byte copy, including uint8 FP8 storage and transpose buffers.
            ag_args = (shard.data_ptr(), full.data_ptr(), shard.numel() * shard.element_size(), 1)
        if rs is not None:
            full, shard, op = rs
            if full.numel() != shard.numel() * group.size() or full.dtype != shard.dtype:
                raise ValueError("Invalid FSDP3 RS shard")
            dtype = {torch.float16: 6, torch.float32: 7, torch.bfloat16: 9}[full.dtype]
            reduce = {dist.ReduceOp.SUM: 0, dist.ReduceOp.AVG: 4}[op]
            rs_args = (full.data_ptr(), shard.data_ptr(), shard.numel(), dtype, reduce)
        tensors = [*(ag or ()), *(rs[:2] if rs else ())]
        if not all(t.is_contiguous() and t.device == stream.device for t in tensors):
            raise ValueError("FSDP3 requires contiguous tensors on the communication device")
        for tensor in tensors:
            tensor.record_stream(stream)
        comm = self._comm(group, stream.device)
        handle = event.cuda_event if event is not None else None
        if ag_args and rs_args:
            result = lib.ncclPersistentReduceScatterAllGather(
                *rs_args, *ag_args, self.ctas, comm, stream.cuda_stream, handle
            )
        else:
            fn = lib.ncclAllGatherConfig if ag_args else lib.ncclReduceScatterConfig
            result = fn(
                *(ag_args or rs_args), comm, stream.cuda_stream, ct.byref(_CollConfig(handle))
            )
        if result:
            raise RuntimeError(
                f"FSDP3 NCCL submission failed ({result}): {lib.ncclGetErrorString(result)!r}"
            )


@dataclass(eq=False)
class _Reduction:
    """Keep the full gradient bucket live until its final add has completed."""

    owner: FSDP3Communication
    group: dist.ProcessGroup
    source: torch.Tensor
    shard: torch.Tensor
    target: torch.Tensor
    op: dist.ReduceOp
    label: str
    done: torch.cuda.Event | None = None

    def wait(self) -> None:
        """Drain unpaired work before double-buffer reuse or at the backward tail."""
        if self.done is None:
            self.owner.flush()
        assert self.done is not None
        self.done.wait()


class FSDP3Communication:
    """Match the previous layer's pending RS with this hook's backward AG prefetch."""

    def __init__(self, buffer) -> None:
        self.buffer = buffer
        cfg = buffer.ddp_config
        self.persistent = cfg.fsdp3_persistent_kernel_rs_ag
        self.launch_first = cfg.fsdp3_launch_comm_first
        if (
            cfg.data_parallel_sharding_strategy != "optim_grads_params"
            or cfg.fsdp_cpu_offload
            or cfg.megatron_fsdp_cuda_graph_mode
            or buffer.dist_index.use_hybrid_fsdp
        ):
            raise ValueError(
                "Native FSDP3 communication requires eager, GPU-resident, non-hybrid FSDP3"
            )
        if self.persistent and (not cfg.nccl_ub or cfg.disable_symmetric_registration):
            raise ValueError("Persistent FSDP3 requires symmetric NCCL user buffers")
        if self.persistent and (
            cfg.fsdp3_all_gather_after_previous_layer_gradient_accumulation
            or getattr(cfg, "fsdp3_all_gather_before_previous_layer_gradient_accumulation", False)
        ):
            raise ValueError(
                "Persistent RS/AG owns gradient accumulation order. Disable separate gather ordering."
            )
        self.native = _NativeCollectives(persistent=self.persistent, launch_first=self.launch_first)
        self.stream = torch.cuda.Stream(priority=torch.cuda.Stream.priority_range()[1])
        self.started = None
        if self.launch_first:
            # Materialize a timing-disabled handle once. Each NCCL call re-records it
            # at the grid launch boundary before the consumer enqueues its wait.
            self.started = torch.cuda.Event(enable_timing=False)
            self.started.record(self.stream)
        self.pending: list[_Reduction] = []

    @property
    def can_fuse(self) -> bool:
        """Manual user-buffer registration happens after the warm-up training step."""
        return self.persistent and (
            not self.buffer.ddp_config.fsdp_manual_registration or self.buffer.already_registered
        )

    @property
    def active(self) -> bool:
        """Launch-event mode also applies to standalone operations during warm-up."""
        return self.launch_first or self.can_fuse

    def _submit(self, group, compute, *, ag=None, rs=None):
        self.native.launch(group, self.stream, self.started, ag=ag, rs=rs)
        if self.started is not None:
            compute.wait_event(self.started)

    def reduce(self, group, source, shard, target, op, label, *, defer: bool) -> _Reduction:
        """Queue RS only while a following backward prefetch can consume it."""
        work = _Reduction(self, group, source, shard, target, op, label)
        self.pending.append(work)
        if not defer:
            self.flush()
        return work

    def _reduce(self, work, compute, ag=None):
        # Stock RS uses its own slice in-place. Fused LDMC needs a disjoint result
        # so no rank can overwrite a peer's input during the paired operation.
        output = torch.empty_like(work.shard) if ag is not None else work.shard
        self._submit(work.group, compute, ag=ag, rs=(work.source, output, work.op))
        return output

    def _accumulate(self, work, output):
        # All launches in this hook have been submitted on this stream. Keep
        # the parameter completion separate from the later bucket release.
        work.target.add_(output)
        work.done = self.stream.record_event()

    def flush(self) -> None:
        """Submit remaining reductions in FIFO order without requiring another AG."""
        if not self.pending:
            return
        compute = torch.cuda.current_stream()
        with torch.cuda.stream(self.stream):
            while self.pending:
                work = self.pending.pop(0)
                with torch.cuda.nvtx.range(work.label):
                    self._accumulate(work, self._reduce(work, compute))

    def gather(self, pipeline, bucket_ids, requested, *, bwd: bool) -> None:
        """Install completion events separately from the launch-only compute waits."""
        compute = torch.cuda.current_stream()
        self.stream.wait_stream(compute)
        reduced = []
        with torch.cuda.stream(self.stream):
            for bucket_id in bucket_ids:
                key = pipeline.get_bucket_key(bucket_id, bwd)
                pipeline.bucket_can_be_released[key] = False
                pipeline.recycle_unused_buckets()
                weights = pipeline.get_fsdp_buffer(bucket_id, bwd)
                group = weights.data_parallel_group
                full = weights.fetch_bucket(set_param_data=True).data
                ag = (weights.get_shard_from_local_buffer(), full)
                work = None
                if bwd and bucket_id not in requested:
                    work = next((r for r in self.pending if r.group is group), None)
                label = pipeline.all_gather_nvtx_label([bucket_id], requested, bwd)
                if work is not None:
                    self.pending.remove(work)
                    with torch.cuda.nvtx.range(f"FSDP Persistent {work.label} | {label}"):
                        reduced.append((work, self._reduce(work, compute, ag)))
                else:
                    with torch.cuda.nvtx.range(label):
                        self._submit(group, compute, ag=ag)
                pipeline._track_bucket_gather(key, self.stream.record_event())
            if bwd:
                while self.pending:
                    work = self.pending.pop(0)
                    with torch.cuda.nvtx.range(work.label):
                        reduced.append((work, self._reduce(work, compute)))
                for work, output in reduced:
                    self._accumulate(work, output)
