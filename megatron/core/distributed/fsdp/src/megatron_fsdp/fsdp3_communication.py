# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stream-ordered FSDP-3 communication for GPU-resident training."""

from __future__ import annotations

import atexit
import ctypes as ct
import os
from dataclasses import dataclass, replace
from itertools import groupby
from pathlib import Path

import torch
import torch.distributed as dist

from .multimem import (
    MultimemGraphBatch,
    MultimemOptions,
    MultimemQueue,
    MultimemTask,
    bind_multimem,
    bind_multimem_plan,
    enable_tp_qos,
)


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


def _ce_proxy_directory(lib, capability):
    """Choose the proxy only on Hopper. Keep explicit direct mode for A/B runs."""
    mode = os.environ.get("FSDP3_CE_BACKEND", "auto")
    if mode not in ("auto", "direct", "proxy"):
        raise ValueError("FSDP3_CE_BACKEND must be auto, direct or proxy")
    if mode == "direct" or (mode == "auto" and capability != (9, 0)):
        return None
    default = Path(lib._name).resolve().parent.parent / "ce-proxy"
    directory = Path(os.environ.get("FSDP3_CE_PROXY_DIR", default)).resolve()
    if not (directory / "libnccl_ce_proxy.so").is_file() or not os.access(directory / "nccl-ce-worker", os.X_OK):
        raise RuntimeError(f"Missing persistent CE companion in {directory}. Build it or set FSDP3_CE_PROXY_DIR.")
    return directory


class _CeProxy:
    """One static single-node DP group. Only rank zero delegates to a child."""

    def __init__(self, lib, group, directory):
        size, rank = group.size(), group.rank()
        if (
            size not in (4, 8)
            or size != dist.get_world_size()
            or size != torch.cuda.device_count()
            or rank != dist.get_rank()
            or rank != torch.cuda.current_device()
        ):
            raise RuntimeError("CE proxy requires one node, TP=PP=CP=1 and identity DP rank mapping")
        self.group = group
        self.api = api = ct.CDLL(str(Path(directory) / "libnccl_ce_proxy.so"))
        ptr, word = ct.c_void_p, ct.c_size_t
        api.ncclCeProxyCreate.argtypes = [ct.c_int, ct.c_int, ptr, ct.c_char_p]
        api.ncclCeProxyCreate.restype = ptr
        self.slots = {}
        api.ncclCeProxyAllocate.argtypes = [ptr, word]
        api.ncclCeProxyAllocate.restype = ptr
        api.ncclCeProxyGather.argtypes = [ptr, ptr, ptr, word, word, ptr, ct.c_bool]
        api.ncclCeProxyGraph.argtypes = [ptr, ct.c_int, word]
        api.ncclCeProxyDestroy.argtypes = [ptr]
        for fn in (api.ncclCeProxyGather, api.ncclCeProxyGraph, api.ncclCeProxyDestroy):
            fn.restype = None
        # Rendezvous through the run-scoped store, without copying tensors to CPU.
        store = dist.distributed_c10d._get_default_store()
        key = "fsdp3-ce-proxy-v4-unique-id"
        uid = ct.create_string_buffer(128)
        if rank == 0:
            if lib.ncclGetUniqueId(ct.byref(uid)):
                raise RuntimeError("ncclGetUniqueId failed for CE proxy")
            store.set(key, uid.raw)
        else:
            uid.raw = store.get(key)
        self.handle = api.ncclCeProxyCreate(size, rank, uid, os.fsencode(Path(directory) / "nccl-ce-worker"))
        atexit.register(api.ncclCeProxyDestroy, self.handle)

    def get_tensor(self, tensor_shape, dtype, name, mem_alloc_context=None):
        """Supply MaxPool with a stable zero-copy view of a B-owned receive slot."""
        # Do not allocate through the training NCCL pool. Only B registers this
        # memory. The native session retains both mappings until all graphs drain.
        size = torch.Size(tensor_shape).numel()
        key = (name, dtype)
        tensor = self.slots.get(key)
        if tensor is None or tensor.numel() < size:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"CE slot {name} must be warmed up before capture")
            device = torch.device("cuda", torch.cuda.current_device())
            nbytes = size * dtype.itemsize
            address = self.api.ncclCeProxyAllocate(self.handle, nbytes)
            if not address:
                raise RuntimeError(f"Failed to allocate CE output {name}")
            storage = torch._C._construct_storage_from_data_pointer(address, device, nbytes)
            tensor = torch.empty(0, dtype=dtype, device=device).set_(storage, 0, (size,), (1,))
            if tensor.data_ptr() != address:
                raise RuntimeError("Megatron CE output must alias the native receive window")
            self.slots[key] = tensor
        return tensor[:size].view(*tensor_shape)

    def gather(self, group, stream, src, dst, size, chunk):
        from megatron.core.full_cuda_graph import FullCudaGraphWrapper

        if group is not self.group:
            raise RuntimeError("CE proxy cannot switch process groups")
        storage = FullCudaGraphWrapper.active_plan_storage
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing:
            if storage is None or storage.graph is None:
                raise RuntimeError("CE proxy supports only full iteration capture")
            storage.streams.add(stream)
            if not hasattr(storage.graph, "_ce_proxy"):
                storage.graph._ce_proxy = self
                self.api.ncclCeProxyGraph(self.handle, 0, id(storage.graph))
        self.api.ncclCeProxyGather(self.handle, src, dst, size, chunk, stream.cuda_stream, capturing)

    def finish_capture(self, graph):
        self.api.ncclCeProxyGraph(self.handle, 1, id(graph))

    def replay(self, graph):
        self.api.ncclCeProxyGraph(self.handle, 2, id(graph))


class _NativeCollectives:
    """Borrow PyTorch communicators and their existing symmetric memory registrations."""

    options = MultimemOptions()
    backward_options: MultimemOptions | None = None
    forward_options: MultimemOptions | None = None
    forward_ctas: int | None = None
    plan_entry_size = 0
    overlap_specification = None
    graph_launch_first = False
    ce_ag = False
    ce_multicast = False
    proxy_dir = None
    proxy = None

    def __init__(
        self, *, persistent: bool, launch_first: bool, overlap: bool = False, qos: bool = False,
        ag_warps: int = 0, rs_warps: int = 0,
        ce_multicast: bool = False, ce_bytes: int = 0,
    ) -> None:
        lib = self.lib = _loaded_nccl()
        override = None
        if persistent:
            # Unlike NCCL_SYM_CTAS, this setting cannot constrain a stock edge collective.
            override = os.environ.get("MCORE_FSDP_PERSISTENT_CTAS", os.environ.get("NCCL_SYM_CTAS"))
        self.ctas = int(override) if override is not None else None
        if self.ctas is not None and self.ctas not in (1, 2, 4, 6, 8):
            raise ValueError("Persistent FSDP3 requires a CTA count in {1, 2, 4, 6, 8}")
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
        if not 0 <= ce_bytes < 2**63 or (ce_bytes and not ce_multicast):
            raise ValueError("Invalid CE multicast granularity")
        self.ce_multicast = ce_multicast
        self.ce_bytes = ce_bytes
        self.ce_ag = ce_multicast or os.environ.get("FSDP3_CE_AG") == "1"
        if ce_multicast:
            self.proxy_dir = _ce_proxy_directory(lib, torch.cuda.get_device_capability())
            if os.environ.get("NCCL_CE_MC_SELF_IMPORT") != "1":
                raise RuntimeError("Enable NCCL_CE_MC_SELF_IMPORT=1 before communicator creation")
            if not hasattr(lib, "ncclMultimemCeAllGather"):
                raise RuntimeError("CE multicast requires persistent NCCL v4")
            lib.ncclMultimemCeAllGather.argtypes = [ptr, ptr, ct.c_size_t, ct.c_size_t, ptr, ptr]
            lib.ncclMultimemCeAllGather.restype = ct.c_int
        if self.ce_ag and (not persistent or launch_first or overlap or qos):
            raise ValueError("CE AG requires serial persistent RS without launch events or QoS")
        if persistent:
            self.options = MultimemOptions(
                overlap=overlap,
                ag_warps=ag_warps,
                rs_warps=rs_warps,
                qos=qos,
                ag_cycles=int(os.environ.get("NCCL_SYM_AG_STMC_PAUSE_CYCLES", "0")),
                rs_cycles=int(os.environ.get("NCCL_SYM_RS_LDMC_PAUSE_CYCLES", "0")),
            )
            if overlap and self.ctas == 8:
                raise ValueError("AG/RS overlap supports up to six CTAs per direction")
            bind_multimem(lib, self.options)
            lib.ncclAllGather.argtypes = [*ag, ptr, ptr]
            lib.ncclReduceScatter.argtypes = [*rs, ptr, ptr]
            forward_ctas = os.environ.get("MCORE_FSDP_FWD_CTAS")
            forward_pause = os.environ.get("MCORE_FSDP_FWD_AG_PAUSE_CYCLES")
            if forward_ctas is not None or forward_pause is not None:
                if not overlap or ag_warps or rs_warps:
                    raise ValueError("Forward overrides require split CTA overlap")
                if forward_ctas is not None:
                    self.forward_ctas = int(forward_ctas)
                    if self.forward_ctas not in (1, 2, 4, 6):
                        raise ValueError("MCORE_FSDP_FWD_CTAS must be 1, 2, 4 or 6")
                if forward_pause is not None:
                    # Only pure forward AG uses this single-direction plan. Overlap
                    # otherwise suppresses the pause on batches without an RS prefix.
                    self.forward_options = replace(
                        self.options, overlap=False, ag_cycles=int(forward_pause)
                    )
            backward_pause = os.environ.get("MCORE_FSDP_BWD_AG_PAUSE_CYCLES")
            if backward_pause is not None:
                self.backward_options = replace(self.options, ag_cycles=int(backward_pause))
                if self.backward_options.extended and not self.options.extended:
                    bind_multimem(lib, self.backward_options)
            if qos:
                enable_tp_qos(lib)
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

    def enqueue(self, group, stream, event, tasks: list[MultimemTask], *, bwd: bool = False) -> MultimemQueue:
        """Use an HBM plan during full capture and a dynamic queue for eager calls."""
        # Size the grid for this communicator. Eight GPUs with TP=2 have two
        # independent four-rank FSDP groups. Preserve explicit tuning overrides.
        options = self.backward_options if bwd and self.backward_options is not None else self.options
        ctas = self.ctas
        # A standalone RS flush can arrive with bwd=False. Keep its RS resources.
        if not bwd and (self.forward_ctas is not None or self.forward_options is not None):
            if all(task.op is None for task in tasks):
                ctas = self.forward_ctas or ctas
                options = self.forward_options or options
        if ctas is None:
            ctas = 2
            if group.size() == 4:
                capability = torch.cuda.get_device_capability(stream.device)
                if capability == (9, 0):
                    ctas = 4
                elif capability == (10, 0) and not self.options.overlap:
                    # One serial grid for both STMC (4) and LDMC (6).
                    ctas = 6
        if self.plan_entry_size:
            from megatron.core.full_cuda_graph import FullCudaGraphWrapper

            storage = FullCudaGraphWrapper.active_plan_storage
            if storage is not None:
                if self.overlap_specification and storage.training:
                    if not options.ag_warps and any(task.op is not None for task in tasks):
                        raise ValueError("AG-only capture received an RS task")
                    storage.register_overlap(
                        self.overlap_specification, self.lib, self._comm(group, stream.device),
                        group.size(), ctas, options.ag_warps,
                    )
                size = self.plan_entry_size * len(tasks)
                addresses = storage.reserve(size, stream)
                if addresses is not None:
                    # Backward may submit from an autograd worker. Bind NCCL's
                    # thread-local policy only around the actual record call.
                    controller = getattr(storage, "controller", None)
                    if controller is not None:
                        controller.bind(controller.requests)
                    try:
                        return MultimemGraphBatch(
                            self.lib, ctas, options, storage.streams, (*addresses, size),
                            stream, tasks, group,
                            self._comm(group, stream.device),
                            started=event if self.graph_launch_first else None,
                        )
                    finally:
                        if controller is not None:
                            controller.bind(None)
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("FSDP3 Plan capture requires FullCudaGraphWrapper")
        queue = MultimemQueue(self.lib, ctas, len(tasks), stream.device, options=options)
        queue.launch(self._comm(group, stream.device), group, stream, event, tasks)
        return queue

    def launch_standard(self, group: dist.ProcessGroup, stream: torch.cuda.Stream, task: MultimemTask) -> None:
        """Issue an ordinary NCCL collective without a persistent plan or launch policy."""
        if self.plan_entry_size:
            from megatron.core.full_cuda_graph import FullCudaGraphWrapper

            storage = FullCudaGraphWrapper.active_plan_storage
            if storage is not None:
                # Rejoin even when there is no inner plan, without reserving a
                # descriptor that the replay tuning code could subsequently edit.
                storage.streams.add(stream)
        desc = task.descriptor(group, stream)
        comm = self._comm(group, stream.device)
        args = (desc.send, desc.recv, desc.count, desc.dtype)
        if task.op is None:
            result = self.lib.ncclAllGather(*args, comm, stream.cuda_stream)
        else:
            result = self.lib.ncclReduceScatter(*args, desc.op, comm, stream.cuda_stream)
        if result:
            raise RuntimeError(f"FSDP edge collective failed ({result}): {self.lib.ncclGetErrorString(result)!r}")

    def launch(self, group, stream, event, *, ag=None, rs=None) -> None:
        """Submit exactly one operation, without opening a PyTorch coalescing group."""
        if (ag is None) == (rs is None):
            raise ValueError("Expected exactly one standalone operation")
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
        fn = lib.ncclAllGatherConfig if ag_args else lib.ncclReduceScatterConfig
        config = _CollConfig(handle)
        if ag_args and self.ce_ag:
            config.CTAPolicy = 0x02  # NCCL_CTA_POLICY_ZERO, verify CE eligibility in the trace.
        if ag_args and self.proxy_dir and self.ce_multicast:
            if self.proxy is None:
                raise RuntimeError("CE proxy output allocator was not installed before gather")
            self.proxy.gather(group, stream, *ag_args[:3], self.ce_bytes)
            return
        if ag_args and self.ce_multicast:
            result = lib.ncclMultimemCeAllGather(*ag_args[:3], self.ce_bytes, comm, stream.cuda_stream)
        else:
            result = fn(*(ag_args or rs_args), comm, stream.cuda_stream, ct.byref(config))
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
    """Schedule FSDP3 RS, AG and independent gradient accumulation."""

    def __init__(self, buffer) -> None:
        self.buffer = buffer
        cfg = buffer.ddp_config
        self.persistent = cfg.fsdp3_persistent_kernel_rs_ag
        self.launch_first = cfg.fsdp3_launch_comm_first
        self.no_overlap = cfg.fsdp3_no_overlap
        if self.no_overlap and (
            not self.persistent
            or cfg.data_parallel_sharding_strategy != "optim_grads_params"
            or cfg.fsdp3_ag_rs_overlap
            or cfg.fsdp3_ag_warps
            or cfg.fsdp3_rs_warps
            or cfg.fsdp3_enable_copy_engine_multimem_allgather
        ):
            raise ValueError("fsdp3_no_overlap requires a serial persistent multimem plan")
        if (
            cfg.data_parallel_sharding_strategy not in ("optim_grads_params", "optim_grads")
            or cfg.fsdp_cpu_offload
            or buffer.dist_index.use_hybrid_fsdp
        ):
            raise ValueError(
                "Native FSDP3 communication requires GPU-resident, non-hybrid FSDP2/3"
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
        specification = getattr(cfg, "fsdp_overlap_specification", None)
        if specification is not None and not (
            specification and cfg.megatron_fsdp_cuda_graph_mode and self.persistent
            and self.launch_first and cfg.fsdp3_strong_sync
            and (cfg.fsdp3_ag_warps == cfg.fsdp3_rs_warps in (4, 6, 8)
                 or (cfg.fsdp_all_gather_only and not cfg.fsdp3_ag_warps and not cfg.fsdp3_rs_warps))
            and not cfg.fsdp3_enable_qos_tensor_parallel_awareness
        ):
            raise ValueError("Overlap specification requires a synchronized paired persistent graph")
        if cfg.megatron_fsdp_cuda_graph_mode and not self.persistent:
            raise ValueError("Full iteration FSDP3 requires persistent mode")
        self.native = _NativeCollectives(
            persistent=self.persistent,
            launch_first=self.launch_first,
            overlap=bool(cfg.fsdp3_ag_rs_overlap or cfg.fsdp3_ag_warps or cfg.fsdp3_rs_warps),
            ag_warps=cfg.fsdp3_ag_warps,
            rs_warps=cfg.fsdp3_rs_warps,
            qos=cfg.fsdp3_enable_qos_tensor_parallel_awareness,
            ce_multicast=cfg.fsdp3_enable_copy_engine_multimem_allgather,
            ce_bytes=cfg.fsdp3_enable_copy_engine_multimem_allgather_granularity,
        )
        if cfg.megatron_fsdp_cuda_graph_mode:
            self.native.overlap_specification = specification
            self.native.graph_launch_first = self.launch_first
            self.native.plan_entry_size = bind_multimem_plan(
                self.native.lib, launch_first=self.launch_first
            )
        self.stream = torch.cuda.Stream(priority=torch.cuda.Stream.priority_range()[1])
        self.accumulation_stream = torch.cuda.Stream() if self.persistent else None
        self.started = None
        if self.launch_first or self.persistent:
            # Materialize a timing-disabled handle once. Each NCCL call re-records it
            # at the grid launch boundary before the consumer enqueues its wait.
            self.started = torch.cuda.Event(enable_timing=False)
            self.started.record(self.stream)
        self.pending: list[_Reduction] = []
        # Unit ids follow module order. Each unit can span several buckets.
        units = [g.fsdp_unit_id for g in buffer.parameter_groups if g.fsdp_unit_id is not None]
        self._entry_unit = (min(units, default=None), max(units, default=None))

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
        self.native.launch(
            group, self.stream, self.started if self.launch_first else None, ag=ag, rs=rs
        )
        if self.launch_first:
            compute.wait_event(self.started)

    def reduce(self, group, source, shard, target, op, label, *, defer: bool, tail: bool = False) -> _Reduction:
        """Defer inner reductions and issue the backward drain on the ordinary NCCL path."""
        work = _Reduction(self, group, source, shard, target, op, label)
        if getattr(self.native, "overlap_specification", None) and group.size() == 1:
            # EP can consume the whole world. Preprocessing has already applied
            # the gradient scale, and a singleton SUM/AVG is the identity.
            with torch.cuda.stream(self.stream):
                self._accumulate(work, source.view_as(shard), self.stream)
            return work
        if tail and self.can_fuse:
            # No subsequent layer can cover this RS. Retire earlier work in order.
            self.flush()
            compute = torch.cuda.current_stream()
            with torch.cuda.stream(self.stream), torch.cuda.nvtx.range("FSDP standard " + label):
                # Keep the full gradient unchanged until its bucket can be recycled.
                output = torch.empty_like(shard)
                self.native.launch_standard(group, self.stream, MultimemTask(source, output, op, label))
                self._accumulate(work, output, self.stream)
            if self.no_overlap and compute is not self.stream:
                compute.wait_stream(self.stream)
            return work
        self.pending.append(work)
        if not defer:
            self.flush()
        return work

    def _accumulate(self, work, output, stream) -> None:
        # The output is allocated on the communication stream. Its storage must
        # remain live until the independent accumulation stream has consumed it.
        if stream is not self.stream:
            output.record_stream(stream)
            work.target.record_stream(stream)
        work.target.add_(output)
        work.done = stream.record_event()

    def _dispatch(self, compute, gathers, pipeline=None, *, bwd: bool = False) -> None:
        """Submit a hook's reductions, then its gathers, in stable rank order."""
        pending, self.pending = self.pending, []
        if not self.can_fuse:
            # Launch-only mode or user-buffer registration warm-up.
            for work in pending:
                with torch.cuda.nvtx.range(work.label):
                    self._submit(work.group, compute, rs=(work.source, work.shard, work.op))
                    self._accumulate(work, work.shard, self.stream)
            for group, key, ag, label in gathers:
                with torch.cuda.nvtx.range(label):
                    self._submit(group, compute, ag=ag)
                pipeline._track_bucket_gather(key, self.stream.record_event())
            if self.no_overlap and compute is not self.stream:
                compute.wait_stream(self.stream)
            return

        # Stage allocations and descriptors before a resident grid can block an
        # allocator sync. RS always writes a disjoint shard, even at the tail.
        requests = []
        for work in pending:
            task = MultimemTask(work.source, torch.empty_like(work.shard), work.op, work.label)
            requests.append((work.group, task, work, None))
        ce_gathers = gathers if self.native.ce_ag else ()
        for group, key, ag, label in (() if self.native.ce_ag else gathers):
            requests.append((group, MultimemTask(*ag, None, label), None, key))

        # A FIFO borrows one communicator's windows and barrier slots. Never
        # reorder requests to coalesce disjoint runs of the same communicator.
        gate = self.launch_first
        for group, run in groupby(requests, key=lambda request: request[0]):
            batch = list(run)
            tasks = [entry[1] for entry in batch]
            with torch.cuda.nvtx.range("FSDP Multimem " + " | ".join(t.label for t in tasks)):
                queue = self.native.enqueue(group, self.stream, self.started, tasks, bwd=bwd)
            if gate:
                compute.wait_event(self.started)
                gate = False
            for ticket, (_, task, work, key) in enumerate(batch, 1):
                if work is not None:
                    with torch.cuda.stream(self.accumulation_stream):
                        queue.wait(ticket, self.accumulation_stream)
                        self._accumulate(work, task.recv, self.accumulation_stream)
                        queue.retain_until(work.done)
                else:
                    # Consumers retain their per-bucket wait. The event follows
                    # the grid on the communication stream, independent of add_.
                    pipeline._track_bucket_gather(key, queue.finished)

        # The communication stream orders every RS grid before the CE copies.
        # Keep per-bucket readiness after AG, independent of gradient accumulation.
        for group, key, ag, label in ce_gathers:
            with torch.cuda.nvtx.range(label):
                self._submit(group, compute, ag=ag)
            pipeline._track_bucket_gather(key, self.stream.record_event())

        if self.no_overlap:
            # A ticket can precede grid completion, and the add runs independently.
            # Join both on the caller's stream, including AG-only and RS-only hooks.
            if requests and compute is not self.stream:
                compute.wait_stream(self.stream)
            if pending:
                compute.wait_stream(self.accumulation_stream)

    def flush(self) -> None:
        """Submit RS-only work at the backward tail or before buffer reuse."""
        if self.pending:
            compute = torch.cuda.current_stream()
            if (self.no_overlap or self.buffer.ddp_config.fsdp3_strong_sync) and compute is not self.stream:
                # Eviction can flush a deferred RS after more compute was queued.
                self.stream.wait_stream(compute)
            with torch.cuda.stream(self.stream):
                self._dispatch(compute, [])

    def gather(self, pipeline, bucket_ids, requested, *, bwd: bool) -> None:
        """Batch mixed-precision prefetches without waiting for each grid launch."""
        compute = torch.cuda.current_stream()
        self.stream.wait_stream(compute)
        with torch.cuda.stream(self.stream):
            gathers = []
            entry = []
            for bucket_id in bucket_ids:
                key = pipeline.get_bucket_key(bucket_id, bwd)
                pipeline.bucket_can_be_released[key] = False
                pipeline.recycle_unused_buckets()
                weights = pipeline.get_fsdp_buffer(bucket_id, bwd)
                if self.can_fuse and getattr(self.native, "proxy_dir", None):
                    allocator = weights.temporary_bucket_allocator
                    if not hasattr(allocator, "memory_buffer") or not allocator.fallback_to_persistent_buffer:
                        raise RuntimeError("Hopper CE proxy requires MaxPool with persistent fallback slots")
                    if self.native.proxy is None:
                        if torch.cuda.is_current_stream_capturing():
                            raise RuntimeError("Warm up CE proxy before graph capture")
                        self.native.proxy = _CeProxy(
                            self.native.lib, weights.data_parallel_group, self.native.proxy_dir
                        )
                    if weights.data_parallel_group is not self.native.proxy.group:
                        raise RuntimeError("CE proxy supports only one DP group")
                    if allocator.memory_buffer not in (None, self.native.proxy):
                        raise RuntimeError("Cannot replace an existing custom FSDP memory buffer")
                    allocator.memory_buffer = self.native.proxy
                full = weights.fetch_bucket(set_param_data=True).data
                ag = (weights.get_shard_from_local_buffer(), full)
                if getattr(self.native, "overlap_specification", None) and weights.data_parallel_group.size() == 1:
                    # Keep local experts out of the dense communicator's NVLS
                    # plan while retaining the per-bucket readiness event.
                    full.copy_(ag[0].view_as(full))
                    pipeline._track_bucket_gather(key, self.stream.record_event())
                    continue
                label = pipeline.all_gather_nvtx_label([bucket_id], requested, bwd)
                # Match the actual entry unit even if an earlier hook prefetched
                # it. Other units in this hook retain their own tuning and event.
                unit = self.buffer.parameter_groups[bucket_id].fsdp_unit_id
                if self.can_fuse and unit is not None and unit == self._entry_unit[bwd]:
                    entry.append((weights.data_parallel_group, key, ag, label))
                else:
                    gathers.append((weights.data_parallel_group, key, ag, label))
            if entry:
                if self.pending:
                    self._dispatch(compute, [], bwd=bwd)
                for group, key, ag, label in entry:
                    with torch.cuda.nvtx.range("FSDP standard " + label):
                        self.native.launch_standard(group, self.stream, MultimemTask(*ag, None, label))
                    pipeline._track_bucket_gather(key, self.stream.record_event())
                if self.no_overlap and compute is not self.stream:
                    compute.wait_stream(self.stream)
            self._dispatch(compute, gathers, pipeline, bwd=bwd)
