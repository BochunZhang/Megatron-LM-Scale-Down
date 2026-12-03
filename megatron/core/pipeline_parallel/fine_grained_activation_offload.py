# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import os
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, Iterator, Literal, NamedTuple, Optional, Tuple
from weakref import WeakKeyDictionary, WeakValueDictionary, finalize

import torch
from torch.autograd.graph import saved_tensors_hooks

# CPU offload implementation for pipeline parallelism
DEBUG = False
DEBUG_RANK = 0

from megatron.core.transformer.cuda_graphs import is_graph_capturing
from megatron.core.utils import nvtx_range_pop, nvtx_range_push


def debug_rank(message):
    """Print debug message for a specific rank when DEBUG is enabled."""
    # pylint: disable=bad-builtin
    if not DEBUG:
        return
    assert torch.distributed.is_initialized()
    if torch.distributed.get_rank() == DEBUG_RANK:
        print(message)


def _te_do_not_offload(tensor):
    """Return whether TE marked a tensor-like object as non-offloadable."""
    if getattr(tensor, "_TE_do_not_offload", False):
        return True
    if not hasattr(tensor, "get_data_tensors"):
        return False
    try:
        data_tensors = tensor.get_data_tensors()
    except Exception:  # pragma: no cover - best effort for third-party tensor wrappers
        return False
    return any(
        data_tensor is not None and getattr(data_tensor, "_TE_do_not_offload", False)
        for data_tensor in data_tensors
    )


def print_offload_summary_table(total_offload_bytes: Dict[str, int]):
    """
    Print an ASCII table summarizing offload bytes across all ranks.

    Gathers offload data from all ranks and prints a formatted table on rank 0,
    with rows representing ranks and columns representing groups.

    Args:
        total_offload_bytes: Dict mapping group names to offload bytes for this rank.
    """
    # pylint: disable=bad-builtin
    assert torch.distributed.is_initialized()
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()

    # Gather all group names across ranks
    local_names = list(total_offload_bytes.keys())
    all_names_list = [None] * world_size
    torch.distributed.all_gather_object(all_names_list, local_names)
    all_group_names = sorted(set(name for names in all_names_list for name in names))

    # Gather offload bytes from all ranks: each rank sends a list of bytes per group
    local_bytes = [total_offload_bytes.get(name, 0) for name in all_group_names]
    all_bytes_list = [None] * world_size
    torch.distributed.all_gather_object(all_bytes_list, local_bytes)

    # Print ASCII table on rank 0
    if rank == 0:
        # Calculate column widths
        col_width = max(12, max((len(name) for name in all_group_names), default=8) + 2)
        rank_col_width = max(6, len(f"Rank {world_size - 1}") + 2)

        # Build header
        header = "Rank".ljust(rank_col_width)
        header += "".join(name.rjust(col_width) for name in all_group_names)
        header += "Total".rjust(col_width)
        separator = "-" * len(header)

        print("\n" + "=" * len(header))
        print("Activation Offload Summary (MB)".center(len(header)))
        print("=" * len(header))
        print(header)
        print(separator)

        # Build rows for each rank
        grand_total = 0
        col_totals = [0] * len(all_group_names)
        for r in range(world_size):
            row_bytes = all_bytes_list[r]
            row_total = sum(row_bytes)
            grand_total += row_total
            for i, b in enumerate(row_bytes):
                col_totals[i] += b
            row_str = f"Rank {r}".ljust(rank_col_width)
            for b in row_bytes:
                row_str += f"{b / (1024 * 1024):.2f}".rjust(col_width)
            row_str += f"{row_total / (1024 * 1024):.2f}".rjust(col_width)
            print(row_str)

        # Print totals row
        print(separator)
        totals_row = "Total".ljust(rank_col_width)
        for ct in col_totals:
            totals_row += f"{ct / (1024 * 1024):.2f}".rjust(col_width)
        totals_row += f"{grand_total / (1024 * 1024):.2f}".rjust(col_width)
        print(totals_row)
        print("=" * len(header) + "\n")

    torch.distributed.barrier()


class OffloadTensorPool:
    """
    Memory pool for efficient allocation and deallocation of tensors.

    Features:
    - Supports multiple tensor shapes and dtypes, each with its own pool
    - Dynamic allocation: tensors are created on-demand during allocation
    - Efficient reuse: freed tensors are returned to the pool for reuse
    - Uses queue-based management for O(1) allocation and deallocation

    Example:
        pool = OffloadTensorPool(device='cuda:0')
        tensor = pool.allocate((128, 512), dtype=torch.float32)
        # ... use tensor ...
        pool.free(tensor, (128, 512), dtype=torch.float32)
    """

    def __init__(self, device: str = 'cuda', pin_memory: bool = False):
        """
        Initialize offload tensor pool.

        Args:
            device: Device, default 'cuda'
            pin_memory: Whether to use pinned memory (mainly for CPU tensors)
        """
        self.device = torch.device(device)
        self.pin_memory = pin_memory

        # Maintain a separate pool for each (shape, dtype) combination
        # Structure: {(shape, dtype): {'free': deque, 'all': list, 'allocated_count': int}}
        self._pools: Dict[Tuple, Dict[str, Any]] = {}

        # Statistics
        self._stats = {
            'total_allocated': 0,  # Total number of tensors ever allocated
            'current_in_use': 0,  # Number of tensors currently in use
            'allocation_requests': 0,  # Number of allocation requests
            'free_requests': 0,  # Number of free requests
            'pool_hits': 0,  # Number of times a tensor was reused from pool
            'pool_misses': 0,  # Number of times a new tensor was created
        }

        debug_rank("OffloadTensorPool: Initialized with dynamic allocation")

    def _get_pool_key(self, shape: Tuple, dtype: torch.dtype) -> Tuple:
        """Generate a unique key for the pool based on shape and dtype."""
        return (shape, dtype)

    @staticmethod
    def _calculate_memory_size(shape: Tuple, dtype: torch.dtype) -> int:
        """Calculate memory size in bytes."""
        element_size = torch.tensor([], dtype=dtype).element_size()
        numel = 1
        for dim in shape:
            numel *= dim
        return numel * element_size

    def allocate(self, shape: Tuple, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """
        Allocate a tensor with the specified shape and dtype.

        Args:
            shape: Shape of the tensor
            dtype: Data type of the tensor, default torch.float32

        Returns:
            Allocated tensor
        """
        self._stats['allocation_requests'] += 1

        pool_key = self._get_pool_key(shape, dtype)

        # Create pool for this (shape, dtype) if it doesn't exist
        if pool_key not in self._pools:
            self._pools[pool_key] = {
                'free': deque(),  # Queue of available tensors
                'all': [],  # List of all tensors (for tracking)
                'allocated_count': 0,  # Number of allocated tensors
            }

        pool = self._pools[pool_key]

        # Try to reuse a tensor from the pool
        if len(pool['free']) > 0:
            tensor = pool['free'].popleft()
            self._stats['pool_hits'] += 1
            debug_rank(
                f"OffloadTensorPool.allocate: Reused tensor from pool, "
                f"shape={shape}, dtype={dtype}, "
                f"remaining in pool={len(pool['free'])}"
            )
        else:
            # Allocate a new tensor
            tensor = torch.empty(shape, dtype=dtype, device=self.device, pin_memory=self.pin_memory)
            pool['all'].append(tensor)
            self._stats['total_allocated'] += 1
            self._stats['pool_misses'] += 1

            memory_mb = self._calculate_memory_size(shape, dtype) / (1024**2)
            debug_rank(
                f"OffloadTensorPool.allocate: Created new tensor, "
                f"shape={shape}, dtype={dtype}, "
                f"memory={memory_mb:.2f} MB, "
                f"total_created={len(pool['all'])}"
            )

        pool['allocated_count'] += 1
        self._stats['current_in_use'] += 1

        return tensor

    def free(self, tensor: torch.Tensor):
        """
        Return a tensor to the pool for reuse.

        Args:
            tensor: Tensor to free

        Raises:
            ValueError: If tensor doesn't belong to this pool
        """
        self._stats['free_requests'] += 1

        shape = tensor.shape
        dtype = tensor.dtype

        pool_key = self._get_pool_key(shape, dtype)

        if pool_key not in self._pools:
            raise ValueError(
                f"No pool exists for shape={shape}, dtype={dtype}. "
                f"Available pools: {list(self._pools.keys())}"
            )

        pool = self._pools[pool_key]

        # Verify tensor belongs to this pool (use identity check, not value comparison)
        tensor_found = any(tensor is t for t in pool['all'])
        if not tensor_found:
            raise ValueError(
                f"Attempting to free a tensor that doesn't belong to this pool "
                f"(shape={shape}, dtype={dtype})"
            )

        # Return tensor to the free queue
        pool['free'].append(tensor)
        pool['allocated_count'] -= 1
        self._stats['current_in_use'] -= 1

        debug_rank(
            f"OffloadTensorPool.free: shape={shape}, dtype={dtype}, "
            f"available in pool={len(pool['free'])}"
        )

    def get_pool_status(self, shape: Tuple = None, dtype: torch.dtype = None) -> Dict[str, Any]:
        """
        Get the status of the memory pool.

        Args:
            shape: If specified along with dtype, return status for that specific pool
            dtype: Data type (required if shape is specified)

        Returns:
            Dictionary containing status information
        """
        if shape is not None:
            if dtype is None:
                raise ValueError("dtype must be specified when shape is provided")

            pool_key = self._get_pool_key(shape, dtype)

            if pool_key not in self._pools:
                raise ValueError(f"No pool exists for shape={shape}, dtype={dtype}")

            pool = self._pools[pool_key]
            total_count = len(pool['all'])

            return {
                'shape': shape,
                'dtype': dtype,
                'total_count': total_count,
                'allocated_count': pool['allocated_count'],
                'free_count': len(pool['free']),
                'utilization': (
                    pool['allocated_count'] / total_count * 100 if total_count > 0 else 0
                ),
            }
        else:
            # Return status for all pools
            status = {'global_stats': self._stats.copy(), 'pools': {}}

            for pool_key in self._pools:
                shape, dtype = pool_key
                status['pools'][pool_key] = self.get_pool_status(shape, dtype)

            return status

    def reset(self):
        """Reset the pool, marking all tensors as available."""
        debug_rank("OffloadTensorPool: Resetting pool...")

        for pool_key, pool in self._pools.items():
            # Clear and refill the free queue
            pool['free'].clear()
            for tensor in pool['all']:
                pool['free'].append(tensor)
            pool['allocated_count'] = 0

        self._stats['current_in_use'] = 0
        debug_rank("OffloadTensorPool: Reset complete")

    def clear(self):
        """Clear the pool and release all GPU memory."""
        debug_rank("OffloadTensorPool: Clearing pool...")

        for pool_key, pool in self._pools.items():
            # Clear all references, allowing PyTorch GC to reclaim memory
            pool['free'].clear()
            pool['all'].clear()

        self._pools.clear()
        self._stats['current_in_use'] = 0

        # Trigger GPU cache cleanup
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        debug_rank("OffloadTensorPool: Clear complete")

    def __del__(self):
        """Destructor to ensure resources are released."""
        self.clear()


class OffloadTensorGroup:
    """
    A group of tensors to be offloaded together.
    """

    def __init__(self, name):
        self._name = name
        self._tensors = {}
        self._offload_event = torch.cuda.Event()
        self._reload_event = torch.cuda.Event()
        self.offload = True
        self.total_offload_bytes = 0
        self.total_tensor_count = 0
        # Using memory pool is for the compatibility with cuda graph.
        # Shapes of tensors for MoE activation offload groups are not known in advance,
        # so we do not use CPU pool for them.
        if name in ("expert_fc1", "moe_act", "fused_group_mlp"):
            self.use_cpu_pool = False
        else:
            self.use_cpu_pool = True

    def push_tensor(self, tag, tensor):
        """Push a tensor to the group."""
        self._tensors[tag] = tensor

    def pop_tensor(self, tag):
        """Pop a tensor from the group."""
        return self._tensors.pop(tag)

    def record_offload_event(self, stream):
        """Record the offload event."""
        self._offload_event.record(stream)

    def wait_offload_event(self, stream):
        """Wait for the offload event."""
        stream.wait_event(self._offload_event)

    def record_reload_event(self, stream):
        """Record the reload event."""
        self._reload_event.record(stream)

    def wait_reload_event(self, stream):
        """Wait for the reload event."""
        stream.wait_event(self._reload_event)

    def update_offload_info(self, tensor):
        """Update the offload information."""
        self.total_offload_bytes += tensor.numel() * tensor.element_size()
        self.total_tensor_count += 1


class PipelineOffloadManager:
    """
    Singleton manager for coordinating activation offloading across pipeline stages.
    Manages chunk handlers, synchronizes GPU-CPU transfers,
    and handles virtual pipeline parallelism.
    """

    OFFLOAD_MGR = None

    @classmethod
    def get_instance(cls):
        """Get the singleton instance of PipelineOffloadManager."""
        if cls.OFFLOAD_MGR is None:
            cls.OFFLOAD_MGR = PipelineOffloadManager()
        return cls.OFFLOAD_MGR

    @classmethod
    def reset_instance(cls):
        """Reset the singleton instance of PipelineOffloadManager."""
        cls.OFFLOAD_MGR = None
        cls.OFFLOAD_MGR = PipelineOffloadManager()

    def __init__(self):
        """Initialize the manager with queues and dedicated CUDA streams."""
        # Queue to store chunk handlers for backward pass
        self._queue = deque()
        # Cache chunk handlers for each virtual pipeline stage
        self._stages = None
        # allocate streams and events for synchronization
        self._d2h_stream = torch.cuda.Stream()
        self._h2d_stream = torch.cuda.Stream()
        # TE CUDA graph offload paths need a stream/event pair that lives outside
        # individual layer objects so capture, replay, and backward hooks order
        # the same D2H/H2D work with the same synchronization primitives.
        self._cuda_graph_stream = torch.cuda.Stream()
        self._cuda_graph_event = torch.cuda.Event(external=True)
        # Shared CPU tensor pool for all chunks to improve reuse efficiency
        self._cpu_tensor_pool = OffloadTensorPool(device="cpu", pin_memory=True)

        # Whether the manager is in warmup phase.
        self._is_warmup = True
        # Whether the manager is in CUDA graph replay phase.
        self._in_replay = False
        # Cache OffloadChunkHandler objects for each virtual pipeline stage and each forward pass.
        self._cached_chunks_forward = []
        # Cache OffloadChunkHandler objects for each virtual pipeline stage and each backward pass.
        self._cached_chunks_backward = []
        # Index of the current backward chunk in the cached chunks backward.
        self._cached_chunks_index_backward = 0
        # Index of the current forward chunk in the cached chunks forward.
        self._cached_chunks_index_forward = 0

        self.do_offload = True

        # Do not offload the last X groups so that the reloading won't block the computing stream.
        self._offload_margin = 0
        # Sometimes we need to delay the offloading and launch it later.
        # The delayed offload groups are stored in a queue.
        self._delayed_offload_groups = []
        self.reset()

        # Keep the hook context object around so each offload scope can enter/exit
        # the same autograd saved-tensor hooks without touching private torch APIs.
        self._saved_tensors_hooks = saved_tensors_hooks(
            self.on_save_for_backward, self.on_get_saved_tensor
        )

    @property
    def d2h_stream(self):
        """Get the device-to-host (GPU to CPU) transfer stream."""
        return self._d2h_stream

    @property
    def h2d_stream(self):
        """Get the host-to-device (CPU to GPU) transfer stream."""
        return self._h2d_stream

    @property
    def cuda_graph_stream(self):
        """Get the CUDA graph stream."""
        return self._cuda_graph_stream

    @property
    def cuda_graph_event(self):
        """Get the CUDA graph event."""
        return self._cuda_graph_event

    @property
    def cpu_tensor_pool(self):
        """Get the shared CPU tensor pool."""
        return self._cpu_tensor_pool

    def push_offload_groups(self, group_hook, name, forced_released_tensors):
        """Push the offload groups to the delayed queue."""
        debug_rank(f"pushing offload groups to the delayed queue")
        # Store the group name because delayed CUDA graph replay flushes later,
        # after the original group-start site has already moved on.
        self._delayed_offload_groups.append((group_hook, name, forced_released_tensors))

    def flush_delayed_groups(self):
        """Flush the delayed groups."""
        debug_rank("flushing delayed groups")
        # Preserve the original forward commit order; reload scheduling still
        # relies on the same group order discovered during warmup.
        for group_hook, name, forced_released_tensors in self._delayed_offload_groups:
            group_hook(name, forced_released_tensors)
        self._delayed_offload_groups = []

    def reset(self):
        """Reset manager state for a new training iteration."""
        self._inside_context = False
        self._cur_forward_chunk = None
        self._cur_backward_chunk = None
        # Reset CPU tensor pool to reuse all CPU tensors for next iteration
        if hasattr(self, '_cpu_tensor_pool'):
            self._cpu_tensor_pool.reset()

        # Call post_warmup_callback after warmup to collect the offload information.
        if self._is_warmup and len(self._cached_chunks_forward) > 0:
            self.post_warmup_callback()
        self._cached_chunks_index_backward = 0
        self._cached_chunks_index_forward = 0

        for chunk in self._cached_chunks_forward:
            chunk.reset()
        self._delayed_offload_groups = []

    @property
    def offload_summary_bytes(self) -> Dict[str, int]:
        """Offload summary bytes per group collected after warmup."""
        return self._offload_summary_bytes

    @property
    def offload_summary_total_bytes(self) -> int:
        """Total offloaded bytes collected after warmup."""
        return self._offload_summary_total_bytes

    def flush(self):
        """Flush all staged chunks to the backward queue in reverse order."""
        # Ensure all virtual pipeline stages have the same number of chunks
        if len(self._stages[0]) == len(self._stages[-1]):
            lens = [len(e) for e in self._stages]
            assert min(lens) == max(lens), "All stages must have same chunk count"
            # Clear the last stage and push all chunks in reverse order for backward
            self._stages[-1] = []
            for chunks in reversed(self._stages):
                for chunk in chunks:
                    self.push(chunk)
            # Clear all stages after flushing
            for i in range(self._vpp):
                self._stages[i] = []

    def disable_offload(self):
        """Disable the offload."""
        debug_rank("disable_offload")
        self.do_offload = False
        for chunk in self._cached_chunks_forward:
            chunk.do_offload = False

    def enable_offload(self):
        """Enable the offload."""
        debug_rank("enable_offload")
        self.do_offload = True
        for chunk in self._cached_chunks_forward:
            chunk.do_offload = True

    def post_warmup_callback(self):
        """Callback after warmup."""
        # pylint: disable=bad-builtin
        debug_rank("post_warmup_callback")
        self._is_warmup = False
        assert len(self._cached_chunks_forward) == len(
            self._cached_chunks_backward
        ), "Cached chunks forward and backward must have the same length"
        for chunk in self._cached_chunks_forward:
            chunk.is_warmup = False
            assert (
                chunk in self._cached_chunks_backward
            ), "Chunk not found in cached chunks backward"
            # Update the offload margin to the maximum number of deduplicated groups
            self._offload_margin = max(self._offload_margin, chunk.get_max_deduplicated_groups())
            debug_rank(f"offload margin {self._offload_margin}")
        # Find the last group with the same name in the cached chunks backward
        last_group_with_same_name = {}
        for chunk_idx, chunk in enumerate(reversed(self._cached_chunks_backward)):
            for group in chunk.offload_groups:
                last_group_with_same_name[group._name] = group
        # Mark the last group with the same name as not offloadable to make sure
        # the reloading won't block the main stream.
        for name, group in last_group_with_same_name.items():
            if self._offload_margin > 0:
                group.offload = False
                self._offload_margin -= 1
                debug_rank(f"setting offload to false for group {name} at chunk index {chunk_idx}")
            else:
                break
        assert self._offload_margin == 0, "Offload margin is not 0"
        # Disable the groups to meet the delta offload bytes across PP ranks.
        keep_on_gpu_bytes = self._pp_rank * self._delta_offload_bytes_across_pp_ranks
        for chunk in self._cached_chunks_backward:
            for group in chunk.offload_groups:
                if group.offload and keep_on_gpu_bytes > 0:
                    debug_rank(
                        f"group {group._name} offload {group.offload} \
                        keep_on_gpu_bytes {keep_on_gpu_bytes}"
                    )
                    keep_on_gpu_bytes -= group.total_offload_bytes
                    group.offload = False
        # Disable the later groups to meet the activation offload fraction.
        for chunk in self._cached_chunks_backward:
            eligible_offload_groups = [
                group
                for group in chunk.offload_groups
                if group.offload and group.total_offload_bytes > 0
            ]
            offloaded_groups_count = len(eligible_offload_groups)
            disabled_groups_count = int(
                offloaded_groups_count * (1 - self._activation_offload_fraction)
            )
            debug_rank(f"Disabled {disabled_groups_count}/{offloaded_groups_count} groups")
            # Prefer keeping earlier forward groups offloaded because releasing
            # those activations sooner gives the longest memory-pressure relief.
            for group in reversed(eligible_offload_groups):
                if disabled_groups_count > 0:
                    disabled_groups_count -= 1
                    group.offload = False
                else:
                    break
        # Dump the offload information
        total_tensor_count = {}
        total_offload_bytes = {}
        for chunk in self._cached_chunks_forward:
            for group in chunk.offload_groups:
                debug_rank(f"chunk {chunk} group {group} offload {group.offload}")
                if group.offload:
                    if group._name not in total_tensor_count:
                        total_tensor_count[group._name] = 0
                    total_tensor_count[group._name] += group.total_tensor_count
                    if group._name not in total_offload_bytes:
                        total_offload_bytes[group._name] = 0
                    total_offload_bytes[group._name] += group.total_offload_bytes
            # Stop statistics at the first backward chunk after which 1F1B is running,
            # where the memory cost will not increase anymore.
            if chunk is self._cached_chunks_backward[0]:
                break
        debug_rank(f"total_tensor_count {total_tensor_count}")
        debug_rank(f"total_offload_bytes {total_offload_bytes}")
        # Cache summary for downstream consumers (e.g., unit tests).
        self._offload_summary_bytes = dict(total_offload_bytes)
        self._offload_summary_total_bytes = int(sum(total_offload_bytes.values()))
        print_offload_summary_table(total_offload_bytes)

    def push(self, handler):
        """Add a chunk handler to the backward queue."""
        debug_rank(f"pushing handler {handler}")
        self._queue.append(handler)
        if self._is_warmup:
            self._cached_chunks_backward.append(handler)

    def pop_backward_chunk(self, name=None):
        """Get the next non-empty backward chunk containing the group with the given name."""
        self._cur_backward_chunk = None
        debug_rank(f"popping backward chunk {self._cached_chunks_index_backward}")
        debug_rank(f"cached chunks backward {self._cached_chunks_backward}")
        for idx, handler in enumerate(
            self._cached_chunks_backward[self._cached_chunks_index_backward :]
        ):
            self._cached_chunks_index_backward += 1
            if not handler.is_empty_chunk(name):
                self._cur_backward_chunk = (
                    handler  # set the first non-empty chunk as the current backward chunk
                )
                debug_rank(f"handler {handler} at index {idx} is not empty")
                break
        assert self._cur_backward_chunk is not None, "No non-empty chunk found"

    def front_backward_chunk(self, name=None):
        """Get the first non-empty backward chunk containing the group with the given name."""
        for idx, handler in enumerate(
            self._cached_chunks_backward[self._cached_chunks_index_backward :]
        ):
            if not handler.is_empty_chunk(name):
                debug_rank(f"front handler {handler} at index {idx}")
                return handler
        return None

    def init_model_chunk_offload_handler(
        self,
        pp_rank,
        vp_size,
        vp_stage,
        min_offloaded_tensor_size=1024 * 1024,
        delta_offload_bytes_across_pp_ranks=0,
        activation_offload_fraction: float = 1.0,
        max_inflight_offloads: Optional[int] = None,
    ):
        """
        Initialize a chunk offload handler for a model chunk (microbatch).

        Args:
            pp_rank: Pipeline parallel rank
            vp_size: Virtual pipeline size
            vp_stage: Virtual pipeline stage index (None means stage 0)
            min_offloaded_tensor_size: Minimum tensor size (in elements) to offload
            delta_offload_bytes_across_pp_ranks:
                Difference of offload bytes across PP ranks to balance the offload load.
            activation_offload_fraction: Fraction of eligible groups to offload, in range [0, 1].
            max_inflight_offloads: If set, cap pending offloads per group name before main
                wait_event; see ``fine_grained_offloading_max_inflight_offloads`` on
                ``TransformerConfig``.
        """
        if not self._is_warmup:
            return

        vp_size = 1 if vp_size is None else vp_size
        if self._stages is None:
            self._vpp = vp_size
            self._stages = [[] for _ in range(vp_size)]

        self._delta_offload_bytes_across_pp_ranks = delta_offload_bytes_across_pp_ranks
        self._pp_rank = pp_rank
        self._activation_offload_fraction = activation_offload_fraction

        if vp_stage is None:
            cur_vpp_rank = 0
        else:
            cur_vpp_rank = vp_stage

        # Flush staged chunks when reaching the last virtual pipeline stage
        if cur_vpp_rank == self._vpp - 1:
            self.flush()

        # Use shared CPU tensor pool for better reuse across chunks
        cur_chunk = ChunkOffloadHandler(
            min_offloaded_tensor_size,
            self._cpu_tensor_pool,
            max_inflight_offloads=max_inflight_offloads,
        )
        debug_rank(f"init_model_chunk_offload_handler {cur_chunk}")
        self._stages[cur_vpp_rank].append(cur_chunk)
        # For the last stage, push immediately and flush
        if cur_vpp_rank == self._vpp - 1:
            self.push(cur_chunk)
            self.flush()
        self._cur_forward_chunk = cur_chunk
        cur_chunk.vpp_rank = cur_vpp_rank
        self._cached_chunks_forward.append(cur_chunk)

    def pop_forward_chunk(self, name=None):
        """Get the next forward pass chunk handler."""
        debug_rank(f"pop_forward_chunk {self._cur_forward_chunk}")
        if not self.do_offload:
            return self._cur_forward_chunk
        while not self._is_warmup and (
            self._cur_forward_chunk is None or self._cur_forward_chunk.finish_all_groups(name)
        ):
            if self._cached_chunks_index_forward >= len(self._cached_chunks_forward):
                self._cur_forward_chunk = None
                break
            self._cur_forward_chunk = self._cached_chunks_forward[self._cached_chunks_index_forward]
            self._cached_chunks_index_forward += 1
            debug_rank(f"new cur_forward_chunk {self._cur_forward_chunk}")
        return self._cur_forward_chunk

    def cur_forward_chunk(self):
        """Get the current forward pass chunk handler."""
        return self._cur_forward_chunk

    def cur_backward_chunk(self):
        """Get the current backward pass chunk handler."""
        return self._cur_backward_chunk

    def mark_not_offload(self, tensor: torch.Tensor):
        """Mark the current forward chunk as not offloadable."""
        if tensor is not None:
            # TE marks some tensors with _TE_do_not_offload; this local flag
            # gives Megatron-owned tensors the same opt-out path.
            tensor._do_not_offload = True

    def __enter__(self):
        """Enter context manager to enable activation offloading hooks."""
        debug_rank("----__enter__")
        if self._cur_forward_chunk is None or not self.cur_forward_chunk().do_offload:
            return
        from megatron.core.extensions.transformer_engine import cpu_offload

        if cpu_offload is not None:
            cpu_offload.CPUOffloadEnabled = True
        else:
            raise RuntimeError("TE CPU offload is not available")
        self.inside_context = True
        self._saved_tensors_hooks.__enter__()

    def __exit__(self, *args: Any):
        """Exit context manager and restore original tensor saving behavior."""
        debug_rank("----__exit__")
        if self._cur_forward_chunk is None or not self.cur_forward_chunk().do_offload:
            return
        from megatron.core.extensions.transformer_engine import cpu_offload

        if cpu_offload is not None:
            cpu_offload.CPUOffloadEnabled = False
        else:
            raise RuntimeError("TE CPU offload is not available")
        self.inside_context = False
        self._saved_tensors_hooks.__exit__()

    def on_save_for_backward(self, tensor: torch.Tensor) -> Any:
        """
        Hook called when autograd saves a tensor for backward pass.
        Returns a tag to identify the tensor later.
        """
        debug_rank(f"------on_save_for_backward {tensor.shape}")
        assert self.inside_context, "Must be inside offload context"
        return self.cur_forward_chunk().tensor_push(tensor)

    def on_get_saved_tensor(self, saved_state: Any) -> torch.Tensor:
        """
        Hook called when autograd retrieves a saved tensor during backward pass.
        Returns the actual tensor (potentially reloading from CPU).
        """
        debug_rank("----on_get_saved_tensor")
        return self.cur_backward_chunk().tensor_pop(saved_state)


def _copy_tensor_to_cpu(
    src_tensor: torch.Tensor, *, pin_memory: bool, cpu_tensor_pool: OffloadTensorPool | None = None
) -> torch.Tensor:
    if not src_tensor.is_contiguous():
        src_tensor = src_tensor.contiguous()
    if cpu_tensor_pool is not None:
        cpu_backup = cpu_tensor_pool.allocate(src_tensor.shape, dtype=src_tensor.dtype)
    else:
        cpu_backup = torch.empty(
            src_tensor.shape, dtype=src_tensor.dtype, device="cpu", pin_memory=pin_memory
        )
    cpu_backup.copy_(src_tensor, non_blocking=pin_memory)
    return cpu_backup


def _copy_tensor_to_device(
    device: torch.device, cpu_backup: torch.Tensor, *, non_blocking: bool
) -> torch.Tensor:
    gpu_tensor = torch.empty(
        cpu_backup.size(), dtype=cpu_backup.dtype, layout=cpu_backup.layout, device=device
    )
    gpu_tensor.copy_(cpu_backup, non_blocking=non_blocking)
    return gpu_tensor


class _NVMeActivation(NamedTuple):
    key: str
    device: torch.device
    shape: torch.Size
    dtype: torch.dtype
    offset: int


class _NativeActivationAIOHandle:
    """Expose native or emulated swap through the same async interface."""

    def __init__(self, queue=None, *, region=None) -> None:
        self._queue = queue
        self._region = region
        self._request = None

    def _transfer(self, buffer, filename, offset, *, write):
        from megatron.core.distributed.fsdp.src.megatron_fsdp.storage_queue import StoragePriority

        priority = StoragePriority.ACTIVATION_WRITE if write else StoragePriority.ACTIVATION_READ
        if self._region is not None:
            transfer = self._region.pwrite if write else self._region.pread
            self._request = transfer(buffer, offset, priority=priority)
        else:
            self._request = self._queue.transfer(
                memoryview(buffer.numpy()), filename, write=write, offset=offset, priority=priority
            )
        return 0

    def async_pwrite(self, buffer: torch.Tensor, filename: str, offset: int) -> int:
        return self._transfer(buffer, filename, offset, write=True)

    def async_pread(self, buffer: torch.Tensor, filename: str, offset: int) -> int:
        return self._transfer(buffer, filename, offset, write=False)

    def wait(self) -> int:
        request, self._request = self._request, None
        request.result()
        return 1


class _ActivationAIO:
    """Swap activations into aligned regions of a reusable file."""

    def __init__(self, root: Path, *, backend: Literal["native", "deepspeed", "rdma"]) -> None:
        self._backend = backend
        self._label = {"deepspeed": "DeepSpeed", "native": "native", "rdma": "RDMA"}[backend]
        self._region = None
        self._release_region = None
        self._native_queue = None
        self._directory = None
        self._filename = ""
        if backend != "rdma":
            root.mkdir(parents=True, exist_ok=True)
            self._directory = TemporaryDirectory(
                dir=root, prefix=f"mfsdp-rank{torch.distributed.get_rank()}-"
            )
            self._filename = str(Path(self._directory.name) / "activations.bin")
        if backend == "deepspeed":
            from deepspeed.ops.op_builder import AsyncIOBuilder

            aio_handle = AsyncIOBuilder().load().aio_handle
            options = dict(
                block_size=128 * 1024,
                queue_depth=64,
                single_submit=False,
                overlap_events=True,
                intra_op_parallelism=1,
            )
            self._reader = aio_handle(**options)
            self._writer = aio_handle(**options)
        elif backend == "rdma":
            from megatron.core.pipeline_parallel.rdma_ssd import rdma_ssd_client

            self._region = rdma_ssd_client().allocate(0)
            # An idle swap is cached under a weak model key. Eviction must return
            # the extent even if a caller never reaches explicit train teardown.
            self._release_region = finalize(self, self._region.close)
            self._reader = _NativeActivationAIOHandle(region=self._region)
            self._writer = _NativeActivationAIOHandle(region=self._region)
        else:
            from megatron.core.distributed.fsdp.src.megatron_fsdp.storage_queue import (
                NativeStorageQueue,
            )

            queue = NativeStorageQueue.for_device(root.stat().st_dev)
            self._native_queue = queue
            self._reader = _NativeActivationAIOHandle(queue)
            self._writer = _NativeActivationAIOHandle(queue)
        self._capacity = 0
        self._next_offset = 0
        self.pending_write: str | None = None
        self._pending_read: str | None = None

    def reserve(self, size: int) -> None:
        if size <= self._capacity:
            return
        with torch.cuda.nvtx.range(f"activation {self._label} AIO preallocate bytes={size}"):
            if self._region is not None:
                self._region.reserve(size)
            else:
                fd = os.open(self._filename, os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    os.posix_fallocate(fd, self._capacity, size - self._capacity)
                finally:
                    os.close(fd)
        self._capacity = size

    def wait_write(self) -> None:
        key = self.pending_write
        if key is not None:
            self.pending_write = None
            label = f"activation {self._label} AIO wait write {key}"
            if self._backend == "deepspeed":
                _, group_id, microbatch, index = key.removesuffix(".bin").split("-")
                label = (
                    f"DeepSpeed AIO wait activation write micro-batch {microbatch} "
                    f"transformer {group_id} tensor {index}"
                )
            with torch.cuda.nvtx.range(label):
                if self._writer.wait() != 1:
                    raise RuntimeError(f"{self._label} AIO did not complete the write for {key}")

    def wait_read(self) -> None:
        key = self._pending_read
        if key is not None:
            self._pending_read = None
            with torch.cuda.nvtx.range(f"activation {self._label} AIO wait read {key}"):
                if self._reader.wait() != 1:
                    raise RuntimeError(f"{self._label} AIO did not complete the read for {key}")

    def submit_write(self, key: str, buffer: torch.Tensor) -> int:
        offset = self._next_offset
        end = offset + buffer.numel()
        if end > self._capacity:
            self.reserve(end)
        with torch.cuda.nvtx.range(
            f"activation {self._label} AIO submit write {key} bytes={buffer.numel()}"
        ):
            if self._writer.async_pwrite(buffer, self._filename, offset) != 0:
                raise RuntimeError(f"{self._label} AIO could not submit a write for {key}")
            self.pending_write = key
        self._next_offset = end
        return offset

    def submit_read(self, saved: _NVMeActivation, buffer: torch.Tensor) -> None:
        key = saved.key
        if self.pending_write == key:
            self.wait_write()
        with torch.cuda.nvtx.range(
            f"activation {self._label} AIO submit read {key} bytes={buffer.numel()}"
        ):
            if self._reader.async_pread(buffer, self._filename, saved.offset) != 0:
                raise RuntimeError(f"{self._label} AIO could not submit a read for {key}")
            self._pending_read = key

    def prefetch_native_read(self, saved: _NVMeActivation, buffer: torch.Tensor) -> Future[None]:
        """Submit an independently owned read after its write future has completed."""
        from megatron.core.distributed.fsdp.src.megatron_fsdp.storage_queue import StoragePriority

        if self._native_queue is None:
            raise ValueError("Checkpoint group read-ahead requires native NVMe.")
        with torch.cuda.nvtx.range(f"activation native AIO prefetch group {saved.key}"):
            return self._native_queue.transfer(
                memoryview(buffer.numpy()),
                self._filename,
                write=False,
                offset=saved.offset,
                priority=StoragePriority.ACTIVATION_READ,
            )

    def drain(self) -> None:
        try:
            self.wait_write()
        finally:
            self.wait_read()
        self._next_offset = 0

    def close(self) -> None:
        try:
            self.drain()
        finally:
            self._reader = self._writer = None
            self._native_queue = None
            if self._release_region is not None:
                self._release_region()
            if self._directory is not None:
                self._directory.cleanup()


class _LayerByLayerNVMeActivations:
    """Swap saved boundaries through reusable pinned buffers."""

    # A running schedule owns its swap exclusively. Only drained swaps are cached.
    _idle_swaps: WeakKeyDictionary[torch.nn.Module, "_LayerByLayerNVMeActivations"] = (
        WeakKeyDictionary()
    )

    def __init__(self, path: str | Path, *, backend: Literal["native", "deepspeed", "rdma"] = "native"):
        from megatron.core.distributed.fsdp.src.megatron_fsdp.offload import NVMeOffload

        self._root = Path(path).absolute()
        self._backend = backend
        self.swap = _ActivationAIO(self._root, backend=backend)
        self._io_alignment = NVMeOffload.io_alignment
        self._buffer_alignment = NVMeOffload.buffer_alignment
        self._slots: dict[str, torch.Tensor] = {}
        self._prefetched: tuple[str, torch.Tensor] | None = None
        self._group_reads: dict[str, tuple[torch.Tensor, Future[None]]] = {}
        self._writer_pool: ThreadPoolExecutor | None = None
        self._queued_writes: deque[Future[_NVMeActivation]] = deque()
        self._reloads: dict[int, Any] = {}
        self._group_write_pending: list[Any] = [None, None]
        self._next_group_write = 0
        self._next_group_read = 0

    @classmethod
    def for_step(
        cls, path: str, *, backend: Literal["native", "deepspeed", "rdma"], model: torch.nn.Module | None
    ) -> "_LayerByLayerNVMeActivations":
        root = Path(path).absolute()
        swap = cls._idle_swaps.pop(model, None) if model is not None else None
        if swap is not None:
            if swap._root == root and swap._backend == backend:
                return swap
            swap.close()
        return cls(root, backend=backend)

    def reload_group_input(
        self, saved: Future[_NVMeActivation], copy_to_device
    ) -> "_DeviceActivation":
        """Read the boundary into one of two pinned slots, then queue H2D."""
        saved = saved.result()
        size = saved.shape.numel() * saved.dtype.itemsize
        index = self._next_group_read
        self._next_group_read = 1 - index
        staging = self._stage(size, direction=f"group-read:{index}")
        self.swap.prefetch_native_read(saved, staging).result()
        host = staging[:size].view(saved.dtype).view(saved.shape)
        loaded = copy_to_device(_HostActivation(saved.device, host, None))
        self._reloads[staging.data_ptr()] = loaded.ready
        return loaded

    def _aligned_size(self, size: int) -> int:
        alignment = self._io_alignment
        return ((size + alignment - 1) // alignment) * alignment

    def _stage(
        self,
        size: int,
        *,
        direction: str,
        allow_resize: bool = True,
    ) -> torch.Tensor:
        alignment = self._buffer_alignment
        size = self._aligned_size(size)
        slot = self._slots.get(direction)
        if slot is not None:
            ready = self._reloads.pop(slot.data_ptr(), None)
            if ready is not None:
                ready.synchronize()
        if slot is None or slot.numel() < size:
            if not allow_resize:
                raise RuntimeError("NVMe activation staging changed after CUDA graph warmup.")
            allocation = torch.empty(
                size + alignment - 1, dtype=torch.uint8, device="cpu", pin_memory=True
            )
            offset = -allocation.data_ptr() % alignment
            slot = allocation[offset : offset + size]
            self._slots[direction] = slot
        return slot[:size]

    def offload(
        self,
        tag: tuple[int, int, int],
        tensor: torch.Tensor,
        *,
        source_device: torch.device | None = None,
    ) -> _NVMeActivation:
        """Stage the boundary and start writing it to disk."""
        microbatch, group_id, index = tag
        key = f"activation-{group_id}-{microbatch}-{index}.bin"
        size = tensor.shape.numel() * tensor.dtype.itemsize
        # The preceding write owns the pinned slot until this reuse.
        self.swap.wait_write()
        staging = self._stage(size, direction="forward")
        host = staging[:size].view(tensor.dtype).view(tensor.shape)
        host.copy_(tensor, non_blocking=False)
        staging[size:].zero_()
        offset = self.swap.submit_write(key, staging)
        return _NVMeActivation(key, source_device or tensor.device, tensor.shape, tensor.dtype, offset)

    def queue_group_write(
        self, tag: tuple[int, int, int], tensor: torch.Tensor, copy_to_host, *, max_pending: int
    ) -> Future[_NVMeActivation]:
        """Stage a group checkpoint in two bounded D2H/write slots."""
        index = self._next_group_write
        self._next_group_write = 1 - index
        size = tensor.shape.numel() * tensor.dtype.itemsize
        storage = self._stage(size, direction=f"group-write:{index}")
        host = storage[:size].view(tensor.dtype).view(tensor.shape)
        pending = self._group_write_pending[index]
        saved = copy_to_host(host, (pending,) if pending is not None else ())
        self._group_write_pending[index] = saved.ready
        write = self.queue_write(tag, saved, max_pending=max_pending, storage=storage)
        self._group_write_pending[index] = write
        return write

    def queue_write(
        self,
        tag: tuple[int, int, int],
        saved: "_HostActivation",
        *,
        max_pending: int = 2,
        storage: torch.Tensor | None = None,
    ) -> Future[_NVMeActivation]:
        """Write a completed D2H on a worker with bounded checkpoint staging."""
        if self._writer_pool is None:
            self._writer_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="activation-swap")
        if len(self._queued_writes) >= max_pending:
            self._queued_writes.popleft().result()

        def write():
            saved.ready.synchronize()
            if storage is None:
                result = self.offload(tag, saved.tensor, source_device=saved.device)
            else:
                microbatch, group_id, index = tag
                key = f"activation-{group_id}-{microbatch}-{index}.bin"
                tensor = saved.tensor
                storage[tensor.numel() * tensor.element_size() :].zero_()
                offset = self.swap.submit_write(key, storage)
                result = _NVMeActivation(key, saved.device, tensor.shape, tensor.dtype, offset)
            self.swap.wait_write()
            return result

        request = self._writer_pool.submit(write)
        self._queued_writes.append(request)
        return request

    def prefetch_group(self, stage: dict[int, OffloadTensorGroup]) -> None:
        """Stage one group of checkpoint inputs while the previous group runs."""
        if self._group_reads:
            raise RuntimeError("NVMe checkpoint read-ahead already has an unconsumed group.")
        slots = (
            saved
            for microbatch in sorted(stage, reverse=True)
            for saved in stage[microbatch]._tensors.values()
        )
        for index, saved in enumerate(slots):
            if isinstance(saved, Future):
                if not saved.done():
                    continue
                saved = saved.result()
            if self.swap.pending_write == saved.key:
                continue
            size = saved.shape.numel() * saved.dtype.itemsize
            buffer = self._stage(size, direction=f"group:{index}")
            self._group_reads[saved.key] = (buffer, self.swap.prefetch_native_read(saved, buffer))

    def prefetch(self, stage: dict[int, OffloadTensorGroup]) -> None:
        """Read ahead by one saved activation during layer backward."""
        if self._prefetched is not None:
            return
        for microbatch in sorted(stage, reverse=True):
            group = stage[microbatch]
            if group._tensors:
                saved = next(iter(group._tensors.values()))
                if isinstance(saved, Future):
                    if not saved.done():
                        return
                    saved = saved.result()
                if self.swap.pending_write != saved.key and saved.key not in self._group_reads:
                    size = saved.shape.numel() * saved.dtype.itemsize
                    buffer = self._stage(size, direction="prefetch")
                    self.swap.submit_read(saved, buffer)
                    self._prefetched = (saved.key, buffer)
                return

    def reload(self, saved: _NVMeActivation | Future, *, copy_to_device=None) -> torch.Tensor:
        """Wait for disk and publish the matching device transfer."""
        if isinstance(saved, Future):
            saved = saved.result()
        size = saved.shape.numel() * saved.dtype.itemsize
        group_read = self._group_reads.pop(saved.key, None)
        if group_read is not None:
            staging, request = group_read
            request.result()
        elif self._prefetched is not None and self._prefetched[0] == saved.key:
            self.swap.wait_read()
            _, staging = self._prefetched
            self._prefetched = None
        else:
            # Autograd may ask for a different microbatch. Keep the ready
            # prefetch in its own slot while serving that demand read.
            self.swap.wait_read()
            staging = self._stage(size, direction="backward")
            self.swap.submit_read(saved, staging)
            self.swap.wait_read()
        host = staging[:size].view(saved.dtype).view(saved.shape)
        # The blocking copy runs on the requesting autograd stream. Backward
        # can use the result and the host slot can be reused once it returns.
        if copy_to_device is None:
            return _copy_tensor_to_device(saved.device, host, non_blocking=False)
        copied = copy_to_device(saved.device, host)
        if isinstance(copied, _DeviceActivation):
            self._reloads[staging.data_ptr()] = copied.ready
            return copied.tensor
        return copied

    def finish_group(self) -> None:
        """Drop read-ahead requests unneeded by this backward graph."""
        self.swap.wait_read()
        self._prefetched = None

    def close(self) -> None:
        try:
            try:
                self._drain_copies()
            finally:
                self.swap.close()
        finally:
            if self._writer_pool is not None:
                self._writer_pool.shutdown()
                self._writer_pool = None
            self._prefetched = None
            self._slots.clear()

    def _drain_copies(self) -> None:
        failure = None
        requests = list(self._queued_writes)
        requests.extend(request for _, request in self._group_reads.values())
        self._queued_writes.clear()
        self._group_reads.clear()
        for pending in self._group_write_pending:
            if isinstance(pending, Future):
                requests.append(pending)
            elif pending is not None:
                try:
                    pending.synchronize()
                except Exception as error:
                    if failure is None:
                        failure = error
        self._group_write_pending = [None, None]
        for request in requests:
            try:
                request.result()
            except Exception as error:
                if failure is None:
                    failure = error
        for ready in self._reloads.values():
            ready.synchronize()
        self._reloads.clear()
        if failure is not None:
            raise failure

    def finish_step(self, model: torch.nn.Module | None) -> None:
        if model is None:
            self.close()
            return
        try:
            self._drain_copies()
            self.swap.drain()
        except BaseException:
            self.close()
            raise
        self._prefetched = None
        self._idle_swaps[model] = self


def release_layer_by_layer_activation_aio(model: torch.nn.Module) -> None:
    """Release a model's drained activation swap file and AIO handles after training.

    Args:
        model: The model chunk passed to the layer-by-layer schedule on this rank.
    """
    swap = _LayerByLayerNVMeActivations._idle_swaps.pop(model, None)
    if swap is not None:
        swap.close()


class _HostActivation(NamedTuple):
    device: torch.device
    tensor: torch.Tensor
    ready: Any


class _DeviceActivation(NamedTuple):
    tensor: torch.Tensor
    ready: Any


class _SharedCPUForwardActivation(NamedTuple):
    source: _HostActivation
    gradient_checkpoints: Any
    microbatch: int


class _NVMeForwardActivation(NamedTuple):
    checkpoint: Future[_NVMeActivation]


class _CapturedNVMeActivation(NamedTuple):
    shape: torch.Size
    dtype: torch.dtype
    device: torch.device
    location: list[_NVMeActivation]


class LayerByLayerCapturedActivations:
    """Fixed CPU staging for activation copies in a full-iteration CUDA graph."""

    def __init__(self, graphs, *, nvme_path, nvme_backend, policy):
        self._graphs = graphs
        self._nvme = (
            _LayerByLayerNVMeActivations(nvme_path, backend=nvme_backend) if nvme_path else None
        )
        self._host: dict[tuple[int, int, int], torch.Tensor] = {}
        self._primed = {}
        self._greedy = policy == "greedy"

    def _save(self, key, tensor):
        nvme = self._nvme
        if nvme is None:
            if key not in self._host:
                if self._graphs.recording_iteration:
                    raise RuntimeError("Activation checkpoint changed after CUDA graph warmup.")
                self._host[key] = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
            host = self._host[key]
            if (host.shape, host.dtype) != (tensor.shape, tensor.dtype):
                raise RuntimeError("Activation checkpoint shape or dtype changed after warmup.")
            host.copy_(tensor, non_blocking=True)
            return host, tensor.device
        if not self._graphs.recording_iteration:
            return nvme.offload(key, tensor)

        size = tensor.numel() * tensor.element_size()
        staging = nvme._stage(size, direction="forward", allow_resize=False)
        saved = _CapturedNVMeActivation(tensor.shape, tensor.dtype, tensor.device, [])
        microbatch, group_id, index = key
        name = f"activation-{group_id}-{microbatch}-{index}.bin"

        def write():
            staging[size:].zero_()
            offset = nvme.swap.submit_write(name, staging)
            saved.location[:] = [_NVMeActivation(name, saved.device, saved.shape, saved.dtype, offset)]

        nodes = self._graphs.host_nodes
        nodes.add(nvme.swap.wait_write)
        staging[:size].view(tensor.dtype).view(tensor.shape).copy_(tensor, non_blocking=True)
        nodes.add(write)
        return saved

    def restore(self, saved):
        """Resume computation after the checkpoint has been copied to the device."""
        if isinstance(saved, torch.Tensor):
            return saved
        nvme = self._nvme
        if nvme is None:
            host, device = saved
            return host.to(device, non_blocking=True)
        if not self._graphs.recording_iteration:
            return nvme.reload(saved)

        size = saved.shape.numel() * saved.dtype.itemsize
        staging = nvme._stage(size, direction="backward", allow_resize=False)

        def read():
            nvme.swap.submit_read(saved.location[0], staging)
            nvme.swap.wait_read()

        self._graphs.host_nodes.add(read)
        return staging[:size].view(saved.dtype).view(saved.shape).to(saved.device, non_blocking=True)

    def prime(self, group_id: int, name: str, *, microbatch: int, tensor: torch.Tensor) -> None:
        """Save a boundary at production when greedy activation offload is enabled."""
        if self._greedy and tensor.numel():
            key = (microbatch, group_id, 0)
            self._primed[group_id, microbatch] = (tensor.detach(), self._save(key, tensor.detach()))

    @contextmanager
    def checkpoint(self, group_id: int, name: str, *, microbatch: int):
        """Record checkpoint copies and expose saved-tensor hooks for the output head."""
        primed = self._primed.pop((group_id, microbatch), None)
        index = int(primed is not None)

        def pack(tensor):
            nonlocal index, primed
            if not tensor.is_cuda or not tensor.numel():
                return tensor.detach()
            if primed is not None and tensor.is_set_to(primed[0]):
                _, saved = primed
                primed = None
                return saved
            key = (microbatch, group_id, index)
            index += 1
            return self._save(key, tensor.detach())

        with saved_tensors_hooks(pack, self.restore):
            yield pack

    def finish_step(self) -> None:
        """Drain activation requests and reset offsets after the graph's last reload."""
        self._primed.clear()
        if self._nvme is not None:
            drain = self._nvme.swap.drain
            if self._graphs.recording_iteration:
                self._graphs.host_nodes.add(drain)
            else:
                drain()

    def close(self) -> None:
        """Release pinned memory and the drained activation swap."""
        self._host.clear()
        self._primed.clear()
        if self._nvme is not None:
            self._nvme.close()
            self._nvme = None


class LayerByLayerActivationOffload:
    """Manage saved checkpoint boundaries for one eager layer-major schedule."""

    def __init__(
        self,
        *,
        nvme_path: str | None = None,
        nvme_backend: Literal["native", "deepspeed", "rdma"] = "native",
        model: torch.nn.Module | None = None,
        policy: Literal["lazy", "greedy"] = "lazy",
        copy_scheduler: Any = None,
        async_nvme: bool = False,
        nvme_pending_writes: int = 2,
    ) -> None:
        self._nvme = (
            _LayerByLayerNVMeActivations.for_step(nvme_path, backend=nvme_backend, model=model)
            if nvme_path is not None
            else None
        )
        self._model = model if self._nvme is not None else None
        self._greedy = policy == "greedy"
        self._copy_scheduler = copy_scheduler
        self._async_nvme = async_nvme and self._nvme is not None
        self._nvme_pending_writes = nvme_pending_writes
        if self._nvme is None or self._greedy or copy_scheduler is not None or self._async_nvme:
            manager = PipelineOffloadManager.get_instance()
            self.d2h_stream = manager.d2h_stream
            self.h2d_stream = manager.h2d_stream
        self._groups: dict[int, dict[int, OffloadTensorGroup]] = {}
        self._primed: dict[tuple[int, int], tuple[torch.Tensor, _HostActivation]] = {}
        self._active_group: int | None = None
        self._pending: deque[int] = deque()
        self._reuse_loaded = False
        self._loaded: WeakValueDictionary[tuple[int, int, int], torch.Tensor] = (
            WeakValueDictionary()
        )
        self._backward_sources: dict[tuple[int, int, int], _HostActivation | _NVMeActivation] = {}
        self._reload_events: dict[tuple[int, int, int], Any] = {}

        self._group_inputs: dict[
            tuple[int, int], torch.Tensor | _HostActivation | Future[_NVMeActivation]
        ] = {}
        self._shared_group_inputs: dict[tuple[int, int], Any] = {}
        self._group_reader: ThreadPoolExecutor | None = None
        self._group_reads: set[Future[_DeviceActivation]] = set()
        self._group_copy_events: list[Any] = []
        self._head_groups: set[int] = set()
        self._head_reload: dict[
            tuple[int, int], torch.Tensor | _DeviceActivation | Future[_DeviceActivation]
        ] = {}

    def reserve_nvme(self, inputs: tuple[torch.Tensor, ...], *, num_groups: int) -> None:
        """Preallocate space for the layer-major checkpoint inputs on NVMe."""
        nvme = self._nvme
        if nvme is not None:
            bytes_per_group = sum(
                nvme._aligned_size(tensor.shape.numel() * tensor.dtype.itemsize)
                for tensor in inputs
                if tensor.is_cuda
            )
            nvme.swap.reserve(num_groups * bytes_per_group)

    def save_group_activation(
        self,
        group_id: int,
        microbatch: int,
        tensor: torch.Tensor,
        *,
        gradient_checkpoints: Any,
        gradient_tier: Literal["cpu", "gpu", "nvme"],
        final: bool = False,
    ) -> torch.Tensor | _SharedCPUForwardActivation | _NVMeForwardActivation:
        """Save a checkpoint and return the source for its next forward consumer."""
        key = (group_id, microbatch)
        if key in self._group_inputs:
            raise RuntimeError(f"Duplicate activation checkpoint for group {group_id}, microbatch {microbatch}.")
        if self._nvme is not None and self._nvme._backend != "native":
            raise ValueError("Grouped activation offload requires the native NVMe backend.")
        if not tensor.is_cuda or not tensor.numel():
            self._group_inputs[key] = tensor.detach()
            return tensor
        label = f"group.x.{group_id} microbatch={microbatch}"
        tag = (microbatch, group_id, 0)
        nvme = self._nvme
        if gradient_tier == "cpu" and (nvme is not None or final):
            host, dependencies = gradient_checkpoints.acquire_activation_slot(microbatch, tensor)
            saved = self._offload_group_to_slot(tensor, label, host, dependencies)
            self._group_copy_events.append(saved.ready)
            gradient_checkpoints.mark_activation_slot(microbatch, saved.ready)
            if final:
                self._shared_group_inputs[key] = gradient_checkpoints
                self._group_inputs[key] = saved
            else:
                assert nvme is not None
                write = nvme.queue_write(tag, saved, max_pending=self._nvme_pending_writes)
                self._group_inputs[key] = write
                gradient_checkpoints.mark_activation_slot(microbatch, write)
            return _SharedCPUForwardActivation(saved, gradient_checkpoints, microbatch)
        elif nvme is not None:
            write = nvme.queue_group_write(
                tag,
                tensor,
                lambda host, deps: self._offload_group_to_slot(tensor, label, host, deps),
                max_pending=self._nvme_pending_writes,
            )
            self._group_inputs[key] = write
            if gradient_tier == "nvme":
                return _NVMeForwardActivation(write)
        else:
            saved = self._offload_to_host(tensor.detach(), label)
            self._group_inputs[key] = saved
            self._group_copy_events.append(saved.ready)
        return tensor

    def prefetch_group_forward_input(
        self, handle: torch.Tensor | _SharedCPUForwardActivation | _NVMeForwardActivation
    ) -> torch.Tensor | _DeviceActivation | Future[_DeviceActivation]:
        """Prefetch the input without consuming its saved backward checkpoint."""
        label = "activation.reload.group.x.forward"
        if isinstance(handle, _SharedCPUForwardActivation):
            loaded = self._schedule_host_reload(handle.source, label, allocation_stream=self.h2d_stream)
            self._group_copy_events.append(loaded.ready)
            # A later activation or dx may overwrite the slot only after both
            # this H2D and any checkpoint write have finished reading it.
            handle.gradient_checkpoints.mark_activation_slot(handle.microbatch, loaded.ready)
            return loaded
        if isinstance(handle, _NVMeForwardActivation):
            return self._queue_group_read(handle.checkpoint, label)
        return handle

    def prefetch_group_backward_input(
        self, group_id: int, microbatch: int
    ) -> torch.Tensor | _DeviceActivation | Future[_DeviceActivation]:
        """Consume one checkpoint and start its reload without waiting for NVMe."""
        key = (group_id, microbatch)
        source = self._group_inputs.pop(key)
        if isinstance(source, torch.Tensor):
            return source
        label = "activation.reload.group.x.backward"
        if isinstance(source, _HostActivation):
            loaded = self._schedule_host_reload(source, label, allocation_stream=self.h2d_stream)
            self._group_copy_events.append(loaded.ready)
            shared_slot = self._shared_group_inputs.pop(key, None)
            if shared_slot is not None:
                shared_slot.mark_activation_slot(microbatch, loaded.ready)
            return loaded
        return self._queue_group_read(source, label)

    def _queue_group_read(
        self, source: Future[_NVMeActivation], label: str
    ) -> Future[_DeviceActivation]:
        if self._group_reader is None:
            self._group_reader = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="activation-group-read"
            )
        assert self._nvme is not None
        request = self._group_reader.submit(
            self._nvme.reload_group_input,
            source,
            lambda host: self._schedule_host_reload(host, label, allocation_stream=self.h2d_stream),
        )
        self._group_reads.add(request)
        return request

    def _offload_group_to_slot(
        self, tensor: torch.Tensor, name: str, host: torch.Tensor, dependencies: tuple
    ) -> _HostActivation:
        value = tensor.detach().contiguous()
        producer = torch.cuda.current_stream(value.device)
        label = f"activation.offload.{name}"
        if self._copy_scheduler is not None and self._copy_scheduler.can_copy(host, value):
            ready = self._submit_copy(host, value, label, (producer.record_event(), *dependencies))
        else:
            self.d2h_stream.wait_stream(producer)
            with torch.cuda.stream(self.d2h_stream):
                for pending in dependencies:
                    if isinstance(pending, Future):
                        pending.result()
                    else:
                        self._wait_copy(pending, self.d2h_stream)
                with torch.cuda.nvtx.range(label):
                    host.copy_(value, non_blocking=True)
                value.record_stream(self.d2h_stream)
                ready = self.d2h_stream.record_event()
        return _HostActivation(value.device, host, ready)

    def take_group_input(
        self, handle: torch.Tensor | _DeviceActivation | Future[_DeviceActivation]
    ) -> torch.Tensor:
        """Order the current CUDA stream after the input's H2D transfer."""
        if isinstance(handle, Future):
            request = handle
            handle = request.result()
            self._group_reads.discard(request)
        if isinstance(handle, _DeviceActivation):
            tensor, ready = handle
            stream = torch.cuda.current_stream(tensor.device)
            self._wait_copy(ready, stream)
            tensor.record_stream(stream)
            return tensor
        return handle

    def _prefetch_head_input(self, group_id: int) -> None:
        key = max((key for key in self._group_inputs if key[0] == group_id), default=None)
        if key is not None:
            self._head_reload[key] = self.prefetch_group_backward_input(*key)

    @contextmanager
    def group_head_checkpoint(
        self, group_id: int, microbatch: int, tensor: torch.Tensor
    ) -> Iterator[None]:
        """Point a head checkpoint at the saved boundary instead of offloading it again."""
        key = (group_id, microbatch)
        if key not in self._group_inputs:
            raise RuntimeError(f"Missing activation checkpoint for head microbatch {microbatch}.")
        self._head_groups.add(group_id)
        address, shape, stride = tensor.data_ptr(), tensor.shape, tensor.stride()

        def pack(value):
            if value.data_ptr() == address and value.shape == shape and value.stride() == stride:
                return key
            return value.detach()

        def unpack(value):
            if isinstance(value, torch.Tensor):
                return value
            if self._active_group != group_id:
                raise RuntimeError("Head activation reloaded outside its backward group.")
            handle = self._head_reload.pop(value, None)
            if handle is None:
                handle = self.prefetch_group_backward_input(*value)
            if not self._head_reload:
                self._prefetch_head_input(group_id)
            return self.take_group_input(handle)

        with saved_tensors_hooks(pack, unpack):
            yield

    def _offload_to_host(self, tensor: torch.Tensor, name: str) -> _HostActivation:
        with torch.cuda.nvtx.range(f"activation offloading {name}"):
            producer = torch.cuda.current_stream()
            if self._copy_scheduler is not None and tensor.is_contiguous():
                host = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
                if self._copy_scheduler.can_copy(host, tensor):
                    ready = self._submit_copy(
                        host, tensor, f"activation.offload.{name}", (producer.record_event(),)
                    )
                    return _HostActivation(tensor.device, host, ready)
            self.d2h_stream.wait_stream(producer)
            with torch.cuda.stream(self.d2h_stream):
                host = _copy_tensor_to_cpu(tensor, pin_memory=True)
                tensor.record_stream(self.d2h_stream)
                ready = torch.cuda.Event()
                ready.record(self.d2h_stream)
        return _HostActivation(tensor.device, host, ready)

    def _submit_copy(self, destination, source, name, dependencies=()):
        from megatron.core.distributed.fsdp.src.megatron_fsdp.priority_copy import CopyPriority

        return self._copy_scheduler.submit(
            destination,
            source,
            priority=CopyPriority.ACTIVATION,
            dependencies=dependencies,
            label=name,
        )

    @staticmethod
    def _wait_copy(ready, stream):
        if isinstance(ready, torch.cuda.Event):
            stream.wait_event(ready)
        else:
            ready.wait(stream)

    def _reload_storage_to_device(self, device, host):
        compute = torch.cuda.current_stream(device)
        allocation_stream = self.h2d_stream if self._async_nvme else compute
        with torch.cuda.stream(allocation_stream):
            tensor = torch.empty(host.shape, dtype=host.dtype, device=device)
        if self._copy_scheduler is not None and self._copy_scheduler.can_copy(tensor, host):
            allocation = allocation_stream.record_event()
            ready = self._submit_copy(tensor, host, "activation.reload.storage", (allocation,))
        elif self._async_nvme:
            with torch.cuda.stream(self.h2d_stream):
                tensor.copy_(host, non_blocking=True)
                ready = self.h2d_stream.record_event()
        else:
            return _copy_tensor_to_device(device, host, non_blocking=False)
        # Storage staging slots are reused by the read-ahead backend.
        if self._async_nvme:
            self._wait_copy(ready, compute)
            tensor.record_stream(compute)
            return _DeviceActivation(tensor, ready)
        ready.synchronize()
        tensor.record_stream(compute)
        return tensor

    def stash_gradient(
        self, grad: torch.Tensor | None
    ) -> torch.Tensor | _HostActivation | None:
        """Queue a boundary gradient's D2H on the producer's autograd stream."""
        if self._copy_scheduler is None or grad is None or not grad.is_cuda or not grad.numel():
            return grad
        return self._offload_to_host(grad.detach(), "dx")

    def prefetch_gradients(
        self, gradients: tuple[torch.Tensor | _HostActivation | None, ...]
    ) -> tuple[torch.Tensor | _DeviceActivation | None, ...]:
        """Start dy reloads before gathering the receiving layer's weights."""
        return tuple(
            self._schedule_host_reload(grad, "activation.reload.dy")
            if isinstance(grad, _HostActivation)
            else grad
            for grad in gradients
        )

    def restore_gradients(
        self, gradients: tuple[torch.Tensor | _DeviceActivation | None, ...]
    ) -> tuple[torch.Tensor | None, ...]:
        """Order the consuming autograd call after its boundary gradient reloads."""
        restored = []
        for grad in gradients:
            if isinstance(grad, _DeviceActivation):
                tensor, ready = grad
                stream = torch.cuda.current_stream(tensor.device)
                self._wait_copy(ready, stream)
                tensor.record_stream(stream)
                restored.append(tensor)
            else:
                restored.append(grad)
        return tuple(restored)

    def prime(self, group_id: int, name: str, *, microbatch: int, tensor: torch.Tensor) -> None:
        """Start the outgoing boundary copy immediately on its producer stream."""
        if self._greedy and tensor.is_cuda and tensor.numel():
            self._primed[group_id, microbatch] = (
                tensor.detach(), self._offload_to_host(tensor.detach(), name)
            )

    @contextmanager
    def checkpoint(self, group_id: int, name: str, *, microbatch: int, pack_other=None):
        """Save a microbatch's checkpoint tensors with the configured copy policy."""
        group = None
        primed = self._primed.pop((group_id, microbatch), None)

        def pack(tensor: torch.Tensor):
            nonlocal group, primed
            if pack_other is not None and (other := pack_other(tensor)) is not None:
                return other
            if not tensor.is_cuda or not tensor.numel():
                return tensor.detach()
            if group is None:
                group = OffloadTensorGroup(f"{name} microbatch={microbatch}")
            tag = (microbatch, group_id, len(group._tensors))
            if primed is not None and tensor.is_set_to(primed[0]):
                saved = primed[1]
                primed = None
            elif self._greedy:
                saved = self._offload_to_host(tensor.detach(), group._name)
            else:
                saved = tensor.detach()
            group.push_tensor(tag, saved)
            return tag

        with saved_tensors_hooks(pack, self.restore):
            yield pack
        if group is None:
            return

        stage = self._groups.setdefault(group_id, {})
        if microbatch in stage:
            raise RuntimeError(f"Activation checkpoints for group {group_id} overlap.")
        for tag, saved in group._tensors.items():
            if self._nvme is None:
                if not isinstance(saved, _HostActivation):
                    saved = self._offload_to_host(saved, group._name)
            elif self._async_nvme:
                if not isinstance(saved, _HostActivation):
                    saved = self._offload_to_host(saved, group._name)
                saved = self._nvme.queue_write(tag, saved, max_pending=self._nvme_pending_writes)
            elif isinstance(saved, _HostActivation):
                saved.ready.synchronize()
                saved = self._nvme.offload(tag, saved.tensor, source_device=saved.device)
            elif self._copy_scheduler is not None and saved.is_cuda:
                saved = self._offload_to_host(saved, group._name)
                saved.ready.synchronize()
                saved = self._nvme.offload(tag, saved.tensor, source_device=saved.device)
            else:
                with torch.cuda.nvtx.range(f"activation offloading {group._name}"):
                    saved = self._nvme.offload(tag, saved)
            group.push_tensor(tag, saved)
        stage[microbatch] = group

    @contextmanager
    def backward_group(self, group_id: int, *, reuse_loaded: bool = False) -> Iterator[None]:
        """Allow reloads only for the current backward group."""
        if self._active_group is not None:
            raise RuntimeError("Activation backward groups cannot overlap.")
        stage = self._groups.get(group_id, {})
        self._active_group = group_id
        self._reuse_loaded = reuse_loaded
        if reuse_loaded:
            self._backward_sources = {
                tag: source for group in stage.values() for tag, source in group._tensors.items()
            }
        try:
            if group_id in self._head_groups:
                self._prefetch_head_input(group_id)
            elif self._nvme is not None:
                self._nvme.prefetch(stage)
            elif stage:
                self._pending = deque(sorted(stage, reverse=True))
                self._reload_through(self._pending[0])
            yield
            # Selective recomputation can leave saved tensors unused (for
            # example a gradient path that doesn't need its saved activation).
            if not reuse_loaded and any(group._tensors for group in stage.values()):
                raise RuntimeError(f"Activation backward group {group_id} has unconsumed tensors.")
            if self._nvme is not None and reuse_loaded:
                self._nvme.finish_group()
        finally:
            if group_id in self._head_groups:
                self._head_groups.remove(group_id)
                self._head_reload.clear()
            self._groups.pop(group_id, None)
            self._pending.clear()
            self._loaded.clear()
            self._backward_sources.clear()
            self._reload_events.clear()
            self._reuse_loaded = False
            self._active_group = None

    def prefetch_nvme_group(self, group_id: int) -> None:
        """Queue the next decoder boundary group on the native storage worker."""
        assert self._nvme is not None
        self._nvme.prefetch_group(self._groups[group_id])

    def _schedule_host_reload(
        self, source: _HostActivation, label: str, *, allocation_stream=None
    ) -> _DeviceActivation:
        device, host, d2h_ready = source
        if self._copy_scheduler is not None:
            context = torch.cuda.stream(allocation_stream) if allocation_stream is not None else nullcontext()
            with context:
                tensor = torch.empty_like(host, device=device, pin_memory=False)
            if self._copy_scheduler.can_copy(tensor, host):
                stream = allocation_stream or torch.cuda.current_stream(device)
                allocation = stream.record_event()
                deps = (d2h_ready, allocation) if d2h_ready is not None else (allocation,)
                ready = self._submit_copy(tensor, host, label, deps)
                return _DeviceActivation(tensor, ready)
        with torch.cuda.stream(self.h2d_stream):
            if d2h_ready is not None:
                self._wait_copy(d2h_ready, self.h2d_stream)
            tensor = _copy_tensor_to_device(device, host, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record(self.h2d_stream)
        return _DeviceActivation(tensor, ready)

    def _reload_through(self, microbatch: int) -> None:
        assert self._active_group is not None
        stage = self._groups[self._active_group]
        while self._pending and self._pending[0] >= microbatch:
            group = stage[self._pending.popleft()]
            with torch.cuda.nvtx.range(f"activation reloading {group._name}"):
                for tag, source in group._tensors.items():
                    group.push_tensor(
                        tag, self._schedule_host_reload(source, f"activation.reload.{group._name}")
                    )

    def restore(self, saved):
        """Reload one saved boundary on the requesting compute stream."""
        if isinstance(saved, torch.Tensor):
            return saved
        if callable(saved):
            return saved()
        mb, group_id, _ = saved
        if group_id != self._active_group:
            raise RuntimeError(
                f"Attempted to reload activation group {group_id} outside its backward."
            )
        if (tensor := self._loaded.get(saved)) is not None:
            stream = torch.cuda.current_stream()
            if (ready := self._reload_events.get(saved)) is not None:
                self._wait_copy(ready, stream)
            tensor.record_stream(stream)
            return tensor
        group = self._groups[group_id][mb]
        if self._nvme is not None:
            with torch.cuda.nvtx.range(f"activation reloading {group._name}"):
                entry = (
                    group.pop_tensor(saved)
                    if saved in group._tensors
                    else self._backward_sources[saved]
                )
                if self._copy_scheduler is None and not self._async_nvme:
                    tensor = self._nvme.reload(entry)
                else:
                    tensor = self._nvme.reload(entry, copy_to_device=self._reload_storage_to_device)
            self._nvme.prefetch(self._groups[group_id])
        else:
            # Stage the preceding microbatch while this one runs.
            self._reload_through(mb - 1)
            compute_stream = torch.cuda.current_stream()
            if saved in group._tensors:
                tensor, ready = group.pop_tensor(saved)
            else:
                tensor, ready = self._schedule_host_reload(
                    self._backward_sources[saved], f"activation.reload.{group._name}"
                )
            self._wait_copy(ready, compute_stream)
            tensor.record_stream(compute_stream)
            if self._reuse_loaded:
                self._reload_events[saved] = ready
        if self._reuse_loaded:
            self._loaded[saved] = tensor
        return tensor

    def close(self) -> None:
        """Drain storage I/O and release any outstanding boundary references."""
        failure = None
        if self._group_reader is not None:
            self._group_reader.shutdown()
            self._group_reader = None
        for request in self._group_reads:
            try:
                request.result()
            except Exception as error:
                if failure is None:
                    failure = error
        for ready in self._group_copy_events:
            try:
                ready.synchronize()
            except Exception as error:
                if failure is None:
                    failure = error
        self._group_copy_events.clear()
        self._group_reads.clear()
        self._head_reload.clear()
        self._head_groups.clear()
        self._group_inputs.clear()
        self._shared_group_inputs.clear()
        self._primed.clear()
        self._groups.clear()
        nvme, self._nvme = self._nvme, None
        model, self._model = self._model, None
        if nvme is not None:
            nvme.finish_step(model)
        if failure is not None:
            raise failure


class ChunkOffloadHandler:
    """
    Handles activation offloading and reloading for a single pipeline chunk (microbatch).
    Manages tensor groups, coordinates asynchronous GPU-CPU transfers, and handles synchronization.
    """

    def offload(self, src_tensor, pin_memory=True, use_cpu_pool=True):
        """Offload."""
        debug_rank("--------offload")
        cpu_backup = _copy_tensor_to_cpu(
            src_tensor,
            pin_memory=pin_memory,
            cpu_tensor_pool=self.cpu_tensor_pool if use_cpu_pool else None,
        )
        state = (src_tensor.device, cpu_backup, use_cpu_pool)
        return state

    def reload(self, state, non_blocking=None):
        """Reload."""
        debug_rank("------reload")
        dev, cpu_backup, use_cpu_pool = state
        if non_blocking is None:
            non_blocking = cpu_backup.is_pinned()
        gpu_tensor = _copy_tensor_to_device(dev, cpu_backup, non_blocking=non_blocking)
        if use_cpu_pool:
            self.cpu_tensor_pool.free(cpu_backup)
        return gpu_tensor

    def __init__(
        self,
        min_offloaded_tensor_size,
        cpu_tensor_pool,
        max_inflight_offloads: Optional[int] = None,
    ):
        self.do_offload = True

        # Group management for batching offload/reload operations
        self.offload_groups = []
        self._offloaded_group_index = 0
        # Groups to be offloaded.
        self._groups_to_offload = []
        # Groups to be reloaded.
        self._groups_to_reload = []
        # Tensor count for the current group.
        self._tensor_count_current_group = 0
        # Maximum number of groups to offload or reload.
        self._max_group_size = 0
        # Groups being reloaded.
        self._reloading_group = []
        # Counter for special torch tensor types (FakeTensor, FunctionalTensor)
        self.torch_tensor_count = 0
        self.d2h_stream = PipelineOffloadManager.get_instance().d2h_stream
        self.h2d_stream = PipelineOffloadManager.get_instance().h2d_stream
        self.min_offloaded_tensor_size = min_offloaded_tensor_size
        self.cpu_tensor_pool = cpu_tensor_pool
        self.is_warmup = True
        # Max per-group-name inflight offloads not yet joined on the main stream (None = off).
        self._max_inflight_offloads = max_inflight_offloads
        # group_name -> FIFO of offload events for that name (same cap for every name).
        self._offload_pending_by_name: Dict[str, deque] = defaultdict(deque)

    def reset(self):
        """Reset the chunk offload handler."""
        self._offloaded_group_index = 0
        self._groups_to_offload = []
        self._groups_to_reload = []
        self._tensor_count_current_group = 0
        self._reloading_group = []
        # Clear the pending-event FIFO at iter boundary so we never wait on
        # an event recorded in a previous (non-captured) iteration.
        self._offload_pending_by_name.clear()

    def find_group_with_name(
        self, groups: list[OffloadTensorGroup], name: str, start_index: int = 0
    ):
        """Find the group with the given name starting from the given index."""
        return next((group for group in groups[start_index:] if group._name == name), None)

    def is_empty_chunk(self, name=None):
        """Check if this chunk has no tensors to manage."""
        debug_rank(f"------is_empty_chunk {self._max_group_size}")
        if name is not None:
            return self.find_group_with_name(self.offload_groups, name) is None
        return self._max_group_size == 0

    def finish_all_groups(self, name=None) -> bool:
        """Finish all groups."""
        debug_rank(
            f"------finish_all_groups {self} {self._max_group_size} {self._offloaded_group_index}"
        )
        # TODO: check if this is correct
        # Mark it as finished when there are no groups to offload or reload
        if (
            len(self._groups_to_reload) == 0
            and len(self._groups_to_offload) == 0
            and self._offloaded_group_index > 0
        ):
            return True
        assert name is not None, "Name is required"
        return (
            self.find_group_with_name(self.offload_groups, name, self._offloaded_group_index)
            is None
        )

    def find_next_group(self, name=None):
        """Find the next group with the given name."""
        assert name is not None, "Name is required"
        return self.find_group_with_name(self.offload_groups, name, self._offloaded_group_index)

    @staticmethod
    def _can_manage_tensor_for_offload(tensor):
        """Return whether the tensor can be managed by activation offload hooks."""
        torch_stray_tensor = isinstance(
            tensor,
            (
                torch._subclasses.fake_tensor.FakeTensor,
                torch._subclasses.functional_tensor.FunctionalTensor,
            ),
        )
        return (
            not isinstance(tensor, torch.nn.Parameter)
            and not torch_stray_tensor
            and tensor.device.type == "cuda"
        )

    def tensor_push(self, tensor):
        """Push tensor to the offload handler."""
        if not self._can_manage_tensor_for_offload(tensor):
            return tensor

        # Assign unique tag based on group index and position within group
        tensor_tag = (self._offloaded_group_index, self._tensor_count_current_group)
        self._tensor_count_current_group += 1
        self.offload_groups[self._offloaded_group_index - 1].push_tensor(tensor_tag, tensor)
        debug_rank(f"--------tensor_push {tensor_tag}")
        return tensor_tag

    def tensor_pop(self, tensor_tag):
        """Pop tensor from the offload handler."""
        if isinstance(tensor_tag, torch.Tensor):
            debug_rank(f"--------tensor_pop passthrough tensor {tensor_tag.shape}")
            return tensor_tag
        debug_rank(f"--------tensor_pop {tensor_tag}")
        group_id, idx = tensor_tag
        tensor = self.offload_groups[group_id - 1].pop_tensor(tensor_tag)
        # If tensor is offloaded (stored as tuple), reload it
        if isinstance(tensor, tuple):
            tensor = self.reload(tensor)
        debug_rank(f"--------tensor_pop {tensor.shape}")
        return tensor

    def tensor_need_offloading_checker(self, tensor):
        """Check if the tensor needs to be offloaded."""
        debug_rank("tensor_need_offloading_checker")
        if not self._can_manage_tensor_for_offload(tensor):
            return False
        if _te_do_not_offload(tensor):
            return False
        if tensor.numel() < self.min_offloaded_tensor_size:
            return False
        # Respect tensor's offload preference if specified
        if getattr(tensor, "_TE_do_not_offload", False) or getattr(
            tensor, "_do_not_offload", False
        ):
            return False
        return True

    def bulk_offload_group(self, group_to_offload):
        """offload a group of tensors recorded in tensor_push()."""
        debug_rank("------bulk_offload_group")
        nvtx_msg = "activation offloading " + group_to_offload._name
        nvtx_range_push(nvtx_msg)
        with torch.cuda.stream(self.d2h_stream):
            for tensor_tag, tensor_on_device in group_to_offload._tensors.items():
                if self.tensor_need_offloading_checker(tensor_on_device):
                    state = self.offload(
                        tensor_on_device, use_cpu_pool=group_to_offload.use_cpu_pool
                    )
                    if self.is_warmup:
                        group_to_offload.update_offload_info(tensor_on_device)
                    tensor_on_device.record_stream(self.d2h_stream)
                    group_to_offload.push_tensor(tensor_tag, state)
            group_to_offload.record_offload_event(self.d2h_stream)
        nvtx_range_pop(nvtx_msg)
        # Under full-iteration CG capture, the main stream may not wait on d2h
        # events; optional max-inflight enqueues each group's offload event and
        # has main wait on older events for this group name when its pending
        # count exceeds the cap (each name is tracked separately).
        if self._max_inflight_offloads is not None:
            gname = group_to_offload._name
            self._offload_pending_by_name[gname].append(group_to_offload._offload_event)
            self._drain_offload_pending(gname)

    def get_max_deduplicated_groups(self):
        """Get the maximum number of deduplicated groups."""
        count_modules = []
        for group in self.offload_groups:
            if group._name not in count_modules:
                count_modules.append(group._name)
        return len(count_modules)

    def bulk_reload_group(self):
        """Bulk reload group."""
        debug_rank("----bulk_reload_group")
        group_to_reload = self._groups_to_reload[-1]
        nvtx_msg = "activation reloading " + group_to_reload._name
        nvtx_range_push(nvtx_msg)
        with torch.cuda.stream(self.h2d_stream):
            # Wait for offload to complete before reloading
            if not is_graph_capturing():
                group_to_reload.wait_offload_event(self.h2d_stream)
            for tensor_tag, state in group_to_reload._tensors.items():
                # Only reload if tensor was offloaded (stored as tuple)
                if isinstance(state, tuple):
                    recovered_tensor = self.reload(state)
                    debug_rank(f"----recovered_tensor {recovered_tensor.shape}")
                    group_to_reload.push_tensor(tensor_tag, recovered_tensor)
            group_to_reload.record_reload_event(self.h2d_stream)
        self._groups_to_reload.pop()
        # Add the group to the reloading group to wait for the reload event.
        self._reloading_group.append(group_to_reload)
        nvtx_range_pop(nvtx_msg)

    def pre_reload_last_layer(self):
        """Pre-reload the last layer of this chunk to hide reload latency."""
        debug_rank("pre_reload_last_layer")
        debug_rank(f"len(self._groups_to_reload) {len(self._groups_to_reload)}")
        if len(self._groups_to_reload) > 0:
            # Reload the last group (last layer) early
            self.bulk_reload_group()

    def should_bulk_offload(self, group):
        """Determine if the current group should be offloaded."""
        assert group in self._groups_to_offload, f"Group {group} is not pending offload"
        debug_rank(f"should_bulk_offload {self.is_warmup} {group.offload}")
        # Don't offload if the chunk is not in warmup stage
        if self.is_warmup:
            return True
        # Don't offload if the group is marked as not offloadable
        if not group.offload:
            return False

        # Check if next backward chunk is this chunk (for last pipeline stage)
        next_backward_chunk = PipelineOffloadManager.get_instance().front_backward_chunk(
            group._name
        )
        if next_backward_chunk is not None and next_backward_chunk is self:
            # Don't offload the last group with the same name if it's about to be used immediately
            if self.find_next_group(group._name) is None:
                debug_rank(f"next group {group._name} is not found")
                return False

        return True

    def bulk_offload(self, name, forced_released_tensors):
        """Offload a group of tensors and optionally release their GPU memory."""
        debug_rank("----bulk_offload")
        # CUDA graph scoped modules can create several pending groups before a
        # commit runs, so match by name instead of assuming LIFO order.
        group_to_offload = self.find_group_with_name(self._groups_to_offload, name)
        assert group_to_offload is not None, f"Group {name} not found in {self._groups_to_offload}"
        if self.should_bulk_offload(group_to_offload):
            self._groups_to_reload.append(group_to_offload)
            self.bulk_offload_group(group_to_offload)
            # Manually release tensors not auto-freed by torch GC
            if len(forced_released_tensors) > 0:
                cur_stream = torch.cuda.current_stream()
                for release_tensor in forced_released_tensors:
                    if self.tensor_need_offloading_checker(release_tensor):
                        # Ensure tensor is not in use before freeing
                        release_tensor.record_stream(cur_stream)
                        release_tensor.untyped_storage().resize_(0)
        # A group commit is consumed even when policy keeps its tensors on GPU.
        self._groups_to_offload.remove(group_to_offload)

    def _drain_offload_pending(self, group_name: str) -> None:
        """For ``group_name``, have the main stream wait on older D2H events
        when that name's pending count exceeds ``_max_inflight_offloads``
        (same cap for every name; 0 = wait on each commit for that name)."""
        if self._max_inflight_offloads is None:
            return
        cur = torch.cuda.current_stream()
        q = self._offload_pending_by_name[group_name]
        while len(q) > self._max_inflight_offloads:
            old_evt = q.popleft()
            cur.wait_event(old_evt)

    def on_group_commit_forward(self, name, forced_released_tensors):
        """Called at the end of a layer group's forward pass to trigger offloading."""
        if not self.do_offload:
            return
        debug_rank(f"--on_group_commit_forward {name}")
        # Wait for compute to finish before starting offload
        self.d2h_stream.wait_stream(torch.cuda.current_stream())
        self.bulk_offload(name, forced_released_tensors)

    def bulk_reload(self):
        """Reload the next group of tensors from CPU to GPU."""
        debug_rank("--bulk_reload")
        if len(self._groups_to_reload) > 0:
            # Reload the next layer group
            self.bulk_reload_group()
        else:
            # Pre-load the last layer of the next backward chunk to hide latency
            next_backward_chunk = PipelineOffloadManager.get_instance().front_backward_chunk()
            # Don't pre-reload the last layer if the next backward chunk hasn't finished fprop yet.
            if (
                next_backward_chunk is not None
                and next_backward_chunk._offloaded_group_index
                == next_backward_chunk._max_group_size
            ):
                next_backward_chunk.pre_reload_last_layer()

    def on_group_commit_backward(self, name):
        """
        Called at the end of a layer group's backward pass.
        Ensures correct chunk is active and synchronizes reloads.
        """
        if not self.do_offload:
            return
        debug_rank("--on_group_commit_backward")
        cur_backward_chunk = PipelineOffloadManager.get_instance().cur_backward_chunk()
        # Switch to this chunk if it's not already current
        if cur_backward_chunk is not self:
            PipelineOffloadManager.get_instance().pop_backward_chunk(name)
        cur_backward_chunk = PipelineOffloadManager.get_instance().cur_backward_chunk()
        assert cur_backward_chunk is self, f"Chunk mismatch {cur_backward_chunk} {self}"
        # Wait for reload to complete before using tensors
        if not is_graph_capturing() and len(self._reloading_group) > 0:
            for reloading_group in self._reloading_group:
                if reloading_group._name == name:
                    reloading_group.wait_reload_event(torch.cuda.current_stream())
                    self._reloading_group.remove(reloading_group)
                    break

    def on_group_start_forward(self, name):
        """
        Called at the start of a layer group's forward pass.
        Increments group index and prepares for offloading.
        """
        if not self.do_offload:
            return
        debug_rank(f"--on_group_start_forward {name}")
        self._offloaded_group_index = self._offloaded_group_index + 1
        if self.is_warmup:
            self.offload_groups.append(OffloadTensorGroup(name))
            self._max_group_size = max(self._max_group_size, self._offloaded_group_index)
            debug_rank(f"max group size {self._max_group_size}")
        else:
            for group in self.offload_groups[self._offloaded_group_index - 1 :]:
                if group._name == name:
                    break
                self._offloaded_group_index = self._offloaded_group_index + 1
        self._tensor_count_current_group = 0
        self._groups_to_offload.append(self.offload_groups[self._offloaded_group_index - 1])
        debug_rank(f"groups to offload {self._groups_to_offload}")

    def on_group_start_backward(self):
        """
        Called at the start of a layer group's backward pass.
        Triggers reloading of tensors from CPU.
        """
        if not self.do_offload:
            return
        debug_rank(f"--on_group_start_backward {self}")
        # Wait for compute to finish before starting reload
        self.h2d_stream.wait_stream(torch.cuda.current_stream())
        self.bulk_reload()


def fine_grained_offloading_disable_offload():
    """Disable the offload."""
    debug_rank("fine_grained_offloading_disable_offload")
    PipelineOffloadManager.get_instance().disable_offload()


def fine_grained_offloading_enable_offload():
    """Enable the offload."""
    debug_rank("fine_grained_offloading_enable_offload")
    PipelineOffloadManager.get_instance().enable_offload()


class FineGrainedOffloadingGroupCommitFunction(torch.autograd.Function):
    """
    Identity operation that marks the end of a layer group for offload synchronization.
    Triggers offload during forward and synchronizes reload during backward.
    """

    @staticmethod
    def forward(ctx, tensor, cur_forward_chunk, name, forced_released_tensors, delay_offload):
        # pylint: disable=missing-function-docstring
        debug_rank("FineGrainedOffloadingGroupCommitFunction forward")

        if delay_offload and PipelineOffloadManager.get_instance()._in_replay:
            # During TE CUDA graph replay, queue D2H work and launch it after
            # replay returns, where CPU scheduling can overlap with graph/comm gaps.
            PipelineOffloadManager.get_instance().push_offload_groups(
                cur_forward_chunk.on_group_commit_forward, name, forced_released_tensors
            )
        else:
            cur_forward_chunk.on_group_commit_forward(name, forced_released_tensors)
        ctx.cpu_offload_handler = cur_forward_chunk
        ctx.name = name
        return tensor

    @staticmethod
    def backward(ctx, *grad_output):
        # pylint: disable=missing-function-docstring
        debug_rank("FineGrainedOffloadingGroupCommitFunction backward")

        cpu_offload_handler = ctx.cpu_offload_handler
        cpu_offload_handler.on_group_commit_backward(ctx.name)
        return grad_output + (None, None, None, None)


def fine_grained_offloading_group_offload(
    tensor, name, forced_released_tensors=None, delay_offload=False
):
    """
    Specify the tensors to be released after offloading.
    forced_released_tensors is a list of tensors to be released after offloading.
    The tensors will be untyped_storage().resize_(0) after offloading.
    Note: specify the tensors only when they are not automatically released by torch gc.
    """
    # Be permissive: callers may pass a tuple/list of outputs (e.g., (q, k, v)).
    # We only need to insert a single identity op into the autograd graph; applying
    # it to the first tensor output is sufficient and keeps callers' code minimal.
    if forced_released_tensors is None:
        forced_released_tensors = []
    if isinstance(tensor, tuple):
        if len(tensor) == 0:
            return tensor
        offloaded0 = fine_grained_offloading_group_offload(
            tensor[0],
            name=name,
            forced_released_tensors=forced_released_tensors,
            delay_offload=delay_offload,
        )
        return (offloaded0,) + tensor[1:]
    if isinstance(tensor, list):
        if len(tensor) == 0:
            return tensor
        offloaded0 = fine_grained_offloading_group_offload(
            tensor[0],
            name=name,
            forced_released_tensors=forced_released_tensors,
            delay_offload=delay_offload,
        )
        return [offloaded0] + tensor[1:]

    cur_forward_chunk = PipelineOffloadManager.get_instance().cur_forward_chunk()
    if cur_forward_chunk is None:
        return tensor
    return FineGrainedOffloadingGroupCommitFunction.apply(
        tensor, cur_forward_chunk, name, forced_released_tensors, delay_offload
    )


def fine_grained_offloading_group_flush_delayed_groups():
    """Flush the delayed groups."""
    debug_rank("fine_grained_offloading_group_flush_delayed_groups")
    PipelineOffloadManager.get_instance().flush_delayed_groups()


class FineGrainedOffloadingGroupStartFunction(torch.autograd.Function):
    """
    Identity operation that marks the start of a layer group for offload/reload.
    Prepares for offload during forward and triggers reload during backward.
    """

    @staticmethod
    def forward(ctx, tensor, cpu_offload_handler, name):
        # pylint: disable=missing-function-docstring
        ctx.cpu_offload_handler = cpu_offload_handler
        debug_rank("FineGrainedOffloadingGroupStartFunction forward")

        cpu_offload_handler.on_group_start_forward(name)
        # return the identical tensor
        return tensor

    @staticmethod
    def backward(ctx, grad_output):
        # pylint: disable=missing-function-docstring
        debug_rank("FineGrainedOffloadingGroupStartFunction backward")
        cpu_offload_handler = ctx.cpu_offload_handler
        cpu_offload_handler.on_group_start_backward()
        return grad_output, None, None, None


def fine_grained_offloading_group_start(tensor, name=None):
    """Mark the start of a layer group and prepare for offload/reload."""
    cur_forward_chunk = PipelineOffloadManager.get_instance().pop_forward_chunk(name=name)
    if cur_forward_chunk is None:
        return tensor
    return FineGrainedOffloadingGroupStartFunction.apply(tensor, cur_forward_chunk, name)


class FineGrainedOffloadingBackwardRecordFunction(torch.autograd.Function):
    """
    Identity operation that marks the end of a layer group for offload synchronization.
    Triggers offload during forward and synchronizes reload during backward.
    """

    @staticmethod
    def forward(ctx, tensor) -> torch.Tensor:
        """Forward pass for cuda graph capture."""
        debug_rank("FineGrainedOffloadingBackwardRecordFunction forward")
        return tensor

    @staticmethod
    def backward(ctx, grad_output):
        """Record the backward event and wait for the h2d stream on cuda graph stream."""
        debug_rank("FineGrainedOffloadingBackwardRecordFunction backward")
        mgr = PipelineOffloadManager.get_instance()
        # This event connects TE's graph stream with the reload stream so
        # backward consumers do not race H2D reloads launched outside the graph.
        torch.cuda.current_stream().record_event(mgr.cuda_graph_event)
        torch.cuda.current_stream().wait_stream(mgr.h2d_stream)
        return (grad_output,)


class FineGrainedActivationOffloadingInterface:
    """Interface for fine-grained activation offloading."""

    def __init__(self, offload: bool, tensor: torch.Tensor, name: str):
        self.offload = offload
        self.tensor = tensor
        self.name = name

    def __enter__(self):
        """Enter context manager to enable activation offloading hooks."""
        if self.offload:
            self.tensor = fine_grained_offloading_group_start(self.tensor, self.name)
            PipelineOffloadManager.get_instance().__enter__()
        return self.tensor

    def __exit__(self, *args: Any):
        """Exit context manager to disable activation offloading hooks."""
        if self.offload:
            PipelineOffloadManager.get_instance().__exit__()

    @staticmethod
    def cuda_graph_stream():
        """Get the CUDA graph stream."""
        return PipelineOffloadManager.get_instance().cuda_graph_stream

    @staticmethod
    def cuda_graph_event():
        """Get the CUDA graph event."""
        return PipelineOffloadManager.get_instance().cuda_graph_event

    @staticmethod
    def init_chunk_handler(
        pp_rank,
        vp_size,
        vp_stage,
        min_offloaded_tensor_size,
        delta_offload_bytes_across_pp_ranks,
        activation_offload_fraction,
        max_inflight_offloads: Optional[int] = None,
    ):
        """Initialize the chunk handler, called at the start of a microbatch forward pass."""
        PipelineOffloadManager.get_instance().init_model_chunk_offload_handler(
            pp_rank,
            vp_size,
            vp_stage,
            min_offloaded_tensor_size,
            delta_offload_bytes_across_pp_ranks,
            activation_offload_fraction,
            max_inflight_offloads=max_inflight_offloads,
        )

    @staticmethod
    def get_context(flag):
        """Get the fine-grained offload context"""
        return PipelineOffloadManager.get_instance() if flag else nullcontext()

    def group_offload(self, tensor, forced_released_tensors=None, delay_offload=False):
        """Group offload the tensors."""
        if self.offload:
            return fine_grained_offloading_group_offload(
                tensor, self.name, forced_released_tensors, delay_offload
            )
        return tensor

    @staticmethod
    def mark_not_offload(tensor: torch.Tensor):
        """Mark the tensor as not offloadable."""
        PipelineOffloadManager.get_instance().mark_not_offload(tensor)

    @staticmethod
    def forward_record() -> None:
        """Record the forward event for cuda graph capture."""
        mgr = PipelineOffloadManager.get_instance()
        torch.cuda.current_stream().record_event(mgr.cuda_graph_event)
        torch.cuda.current_stream().wait_stream(mgr.d2h_stream)

    @staticmethod
    def backward_record(tensor) -> torch.Tensor:
        """Record the backward event for cuda graph capture."""
        return FineGrainedOffloadingBackwardRecordFunction.apply(tensor)

    @staticmethod
    def reset():
        """Reset the chunk handler."""
        PipelineOffloadManager.get_instance().reset()

    @staticmethod
    def reset_instance():
        """Reset the singleton instance."""
        PipelineOffloadManager.reset_instance()

    @staticmethod
    def flush_delayed_groups():
        """Flush the delayed groups."""
        PipelineOffloadManager.get_instance().flush_delayed_groups()

    @staticmethod
    def disable_offload():
        """Disable the offload."""
        PipelineOffloadManager.get_instance().disable_offload()

    @staticmethod
    def enable_offload():
        """Enable the offload."""
        PipelineOffloadManager.get_instance().enable_offload()

    @staticmethod
    def enter_replay():
        """Enter CUDA graph replay mode to enable delayed offloading."""
        PipelineOffloadManager.get_instance()._in_replay = True

    @staticmethod
    def exit_replay():
        """Exit CUDA graph replay mode."""
        PipelineOffloadManager.get_instance()._in_replay = False
