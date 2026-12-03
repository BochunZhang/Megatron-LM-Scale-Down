# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CUDA Graph replay for the layer-by-layer schedule."""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils._pytree import tree_flatten, tree_map


def _tensor_signature(value: torch.Tensor) -> tuple:
    return value.shape, value.dtype, value.device


@torch.no_grad()
def _copy_static_inputs(inputs, cached):
    leaves, spec = tree_flatten(inputs)
    destinations, target_spec = tree_flatten(cached)
    if spec != target_spec:
        raise ValueError("Layer-by-layer CUDA graph input structure changed.")
    for src, dst in zip(leaves, destinations, strict=True):
        if isinstance(src, torch.Tensor):
            if not isinstance(dst, torch.Tensor) or (src.shape, src.dtype) != (
                dst.shape,
                dst.dtype,
            ):
                raise ValueError("Layer-by-layer CUDA graph input shape or dtype changed.")
            dst.copy_(src, non_blocking=True)
        elif type(src) is not type(dst) or src != dst:
            raise ValueError("Layer-by-layer CUDA graph input metadata changed.")


class _HostNodes:
    """Keep CUDA host callbacks and their first error alive for each replay."""

    def __init__(self) -> None:
        # Resolve the runtime linked into the PyTorch CUDA build.
        library = Path(torch.__file__).parent / "lib" / "libtorch_cuda.so"
        runtime = ctypes.CDLL(str(library))
        self._callback_type = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
        self._launch = runtime.cudaLaunchHostFunc
        self._launch.argtypes = (ctypes.c_void_p, self._callback_type, ctypes.c_void_p)
        self._launch.restype = ctypes.c_int
        self._callbacks = []
        self.error: BaseException | None = None

    def add(self, operation: Callable[[], None]) -> None:
        def invoke(_):
            if self.error is None:
                try:
                    operation()
                except BaseException as error:
                    self.error = error

        callback = self._callback_type(invoke)
        self._callbacks.append(callback)
        error = self._launch(torch.cuda.current_stream().cuda_stream, callback, None)
        if error:
            raise torch.cuda.CudaError(error)


@dataclass
class _Stage:
    graph: torch.cuda.CUDAGraph
    inputs: tuple
    outputs: tuple[torch.Tensor, ...]
    weight_addresses: tuple[int, ...]


class LayerByLayerCudaGraphs:
    """Own the graphs and reusable buffers for one layer-by-layer model chunk."""

    def __init__(self, *, level: int, warmup_steps: int, nvme: bool) -> None:
        if level not in (1, 2, 3) or warmup_steps < 1:
            raise ValueError(
                "Layer-by-layer graphs require level 1, 2 or 3 and at least one warmup step."
            )
        self.level = level
        self.warmup_steps = warmup_steps
        self.steps = 0
        self.replay_steps = 0
        self.replays = 0
        self.stream = torch.cuda.Stream()
        self.pool = torch.cuda.graph_pool_handle()
        self.host_nodes = _HostNodes() if level == 1 and nvme else None
        self.activation_store = None
        self.gradient_checkpoints = None
        self.gradient_checkpoint_config = None
        self.recording_iteration = False
        self._iteration_graph = None
        self._result = None
        self._batches = None
        self._stages: dict[tuple, _Stage] = {}
        self._inputs: dict[tuple, tuple] = {}
        self._outputs: dict[tuple, tuple[torch.Tensor, ...]] = {}
        self._gradients: dict[tuple, tuple[torch.Tensor, ...]] = {}
        self._last_replay = torch.cuda.Event(blocking=True)
        self._step_replays = 0

    def microbatch_groups(
        self, count: int, *, backward: bool = False
    ) -> tuple[tuple[int, ...], ...]:
        """Return capture groups in the schedule's traversal order."""
        order = tuple(reversed(range(count)) if backward else range(count))
        return (order,) if self.level == 2 else tuple((mb,) for mb in order)

    def gradient_buffers(
        self, params: tuple[torch.nn.Parameter, ...], *, dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, ...]:
        """Reuse cleared stage gradients across layers or groups with matching geometry."""
        key = (dtype, tuple(_tensor_signature(param) for param in params))
        if key not in self._gradients:
            self._gradients[key] = tuple(torch.empty_like(param, dtype=dtype) for param in params)
        buffers = self._gradients[key]
        torch._foreach_zero_(list(buffers))
        return buffers

    @contextmanager
    def _capture(self, graph: torch.cuda.CUDAGraph):
        from megatron.core.tensor_parallel.random import get_all_rng_states, get_cuda_rng_tracker

        get_cuda_rng_tracker()
        for generator in get_all_rng_states().values():
            if not isinstance(generator, torch.Generator):
                raise RuntimeError(
                    "Layer-by-layer CUDA graphs require a graph-safe Megatron RNG tracker."
                )
            graph.register_generator_state(generator)
        override = getattr(torch.autograd.graph, "set_override_stale_capture_stream", None)
        if self.level == 1 and override is not None:
            override(True)
        try:
            with torch.cuda.graph(
                graph, pool=self.pool, stream=self.stream, capture_error_mode="thread_local"
            ):
                yield
        finally:
            if self.level == 1 and override is not None:
                override(False)

    def _replay(self, graph: torch.cuda.CUDAGraph) -> None:
        graph.replay()
        self._step_replays += 1

    def finish_step(self) -> None:
        """Record an iteration after submission of all its work."""
        self.steps += 1
        if self._step_replays:
            self._last_replay.record()
            self.replay_steps += 1
            self.replays += self._step_replays
            self._step_replays = 0

    def run_iteration(
        self, data_iterator, make_plans, run, *, config, num_microbatches: int, dp_group=None
    ):
        """Replay one complete forward/backward schedule on new static inputs."""
        if self.steps < self.warmup_steps:
            caller = torch.cuda.current_stream()
            self.stream.wait_stream(caller)
            with torch.cuda.stream(self.stream):
                result = run(make_plans(data_iterator))
            caller.wait_stream(self.stream)
            self.finish_step()
            return result

        batches = tuple(next(data_iterator) for _ in range(num_microbatches))
        if self._batches is None:
            device = torch.device("cuda", torch.cuda.current_device())
            self._batches = tree_map(
                lambda leaf: (
                    leaf.detach().to(device, non_blocking=True, copy=True)
                    if isinstance(leaf, torch.Tensor)
                    else leaf
                ),
                batches,
            )
        else:
            _copy_static_inputs(batches, self._batches)

        plans = make_plans(iter(self._batches))
        if self._iteration_graph is None:
            graph = torch.cuda.CUDAGraph()
            timers = config.timers
            self.recording_iteration = True
            config.timers = None
            try:
                with self._capture(graph):
                    self._result = run(plans)
            finally:
                self.recording_iteration = False
                config.timers = timers
            self._iteration_graph = graph

        with torch.cuda.nvtx.range("layer_by_layer.cuda_graph level=1"):
            self._replay(self._iteration_graph)
        self.finish_step()
        if self.host_nodes is not None:
            # Callbacks run asynchronously. Surface I/O errors before any optimizer update.
            self._last_replay.synchronize()
            failed = self.host_nodes.error is not None
            if dp_group is not None and dp_group.size() > 1:
                status = torch.tensor(int(failed), device="cuda")
                torch.distributed.all_reduce(
                    status, op=torch.distributed.ReduceOp.MAX, group=dp_group
                )
                failed = bool(status.item())
            if failed:
                raise RuntimeError(
                    "Layer-by-layer CUDA graph activation I/O failed."
                ) from self.host_nodes.error
        return self._result

    def has_stage(self, key: tuple) -> bool:
        """Return whether a stage can replay without a new capture."""
        return key in self._stages

    def run_stage(self, key: tuple, inputs: tuple, params, operation) -> tuple[torch.Tensor, ...]:
        """Run a layer or microbatch phase and return independently owned outputs."""
        if self.steps < self.warmup_steps:
            return operation(inputs)

        addresses = tuple(param.data_ptr() for param in params)
        entry = self._stages.get(key)
        if entry is None:
            leaves, spec = tree_flatten(inputs)
            input_key = (
                key[0],
                spec,
                tuple(_tensor_signature(v) if isinstance(v, torch.Tensor) else v for v in leaves),
            )
            # Temporary input/output buffers have the same lifetime for every serial stage.
            if input_key not in self._inputs:
                self._inputs[input_key] = tree_map(
                    lambda v: torch.empty_like(v) if isinstance(v, torch.Tensor) else v, inputs
                )
            static_inputs = self._inputs[input_key]
            _copy_static_inputs(inputs, static_inputs)
            graph = torch.cuda.CUDAGraph()
            with self._capture(graph), torch.no_grad():
                outputs = operation(static_inputs)
                output_key = (key[0], tuple(_tensor_signature(value) for value in outputs))
                if output_key not in self._outputs:
                    self._outputs[output_key] = tuple(torch.empty_like(value) for value in outputs)
                static_outputs = self._outputs[output_key]
                torch._foreach_copy_(list(static_outputs), list(outputs))
                del outputs
            entry = self._stages[key] = _Stage(graph, static_inputs, static_outputs, addresses)
        else:
            if addresses != entry.weight_addresses:
                raise RuntimeError("FSDP weights moved after layer-by-layer CUDA graph capture.")
            _copy_static_inputs(inputs, entry.inputs)

        with torch.cuda.nvtx.range(f"layer_by_layer.cuda_graph level={self.level} {key}"):
            self._replay(entry.graph)
        outputs = tuple(torch.empty_like(value) for value in entry.outputs)
        torch._foreach_copy_(list(outputs), list(entry.outputs))
        return outputs

    def close(self) -> None:
        """Drain submitted work before releasing captured addresses and host callbacks."""
        if self._step_replays:
            self._last_replay.record()
        if self.replays or self._step_replays:
            self._last_replay.synchronize()
        self._stages.clear()
        self._iteration_graph = None
        self._inputs.clear()
        self._outputs.clear()
        self._gradients.clear()
        self._batches = None
        self._result = None
        if self.gradient_checkpoints is not None:
            checkpoints, self.gradient_checkpoints = self.gradient_checkpoints, None
            self.gradient_checkpoint_config = None
            checkpoints.close()
        if self.activation_store is not None:
            self.activation_store.close()
            self.activation_store = None
        self.host_nodes = None
