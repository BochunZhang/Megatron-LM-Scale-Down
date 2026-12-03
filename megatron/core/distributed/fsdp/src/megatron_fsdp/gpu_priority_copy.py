# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Choose among ready pinned-host DMA queues with a finite GPU kernel."""

import heapq

import torch
import triton
import triton.language as tl

from .priority_copy import CopyPriority, PriorityCopyScheduler, _Copy, _CopyDirection


@triton.jit(do_not_specialize=["ready_mask"])
def _choose_priority(winner, ready_mask, num_priorities: tl.constexpr):
    lanes = tl.arange(0, num_priorities)
    ready = ((ready_mask >> lanes) & 1) != 0
    tl.store(winner, tl.min(tl.where(ready, lanes, num_priorities), axis=0))


class _GpuCopyDirection(_CopyDirection):
    def __init__(self, device: torch.device, chunk_bytes: int) -> None:
        self._winner: torch.Tensor | None = None
        super().__init__(device, chunk_bytes)

    def submit(self, copy: _Copy) -> None:
        with torch.cuda.device(self._device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("GPU priority copies must be queued outside CUDA graph capture.")
        super().submit(copy)

    def _next_ready(self) -> tuple[int, int, _Copy] | None:
        while heads := self._take_ready_heads(len(CopyPriority)):
            if len(heads) == 1:
                return next(iter(heads.values()))

            # No queue lock is held during the election. The kernel and the
            # readback run on the worker's stream before it issues the winning
            # DMA. Neither waits for work on another CUDA stream.
            try:
                if self._winner is None:
                    self._winner = torch.empty((), dtype=torch.int32, device=self._device)
                mask = sum(1 << priority for priority in heads)
                _choose_priority[(1,)](self._winner, mask, len(CopyPriority), num_warps=1)
                selected = heads.pop(self._winner.item())
            except Exception as error:
                for _, _, copy in heads.values():
                    copy.completion._fail(error)
                continue

            with self._condition:
                for entry in heads.values():
                    heapq.heappush(self._queue, entry)
            return selected
        return None


class GpuPriorityCopyScheduler(PriorityCopyScheduler):
    """Select the highest ready priority on the GPU when DMA queues contend."""

    def _make_direction(self) -> _GpuCopyDirection:
        with torch.cuda.device(self._device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("GPU priority copies must be initialized outside graph capture.")
            return _GpuCopyDirection(self._device, self._chunk_bytes)
