# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from megatron.core.distributed.fsdp.src.megatron_fsdp.priority_copy import CopyPriority


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA copy engine")
@pytest.mark.parametrize("d2h", [False, True], ids=["h2d", "d2h"])
def test_gpu_arbiter_serves_urgent_transfer_before_bulk_tail(d2h):
    pytest.importorskip("triton")
    from megatron.core.distributed.fsdp.src.megatron_fsdp.gpu_priority_copy import (
        GpuPriorityCopyScheduler,
        _StreamMemoryOps,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    chunk_bytes = 64 * 1024
    scheduler = GpuPriorityCopyScheduler(device, chunk_bytes)
    default = torch.cuda.current_stream(device)
    gate = torch.zeros(1, dtype=torch.int32, device=device)
    start_stream = torch.cuda.Stream(device=device)
    start_stream.wait_stream(default)
    memops = _StreamMemoryOps()
    memops.wait(start_stream, gate.data_ptr(), 1)
    start = start_stream.record_event()

    def transfer(count, value, priority):
        host = torch.full((count,), value, dtype=torch.uint8, pin_memory=True)
        gpu = torch.full((count,), value, dtype=torch.uint8, device=device)
        src, dst = (gpu, host) if d2h else (host, gpu)
        dst.zero_()
        initialized = default.record_event()
        task = scheduler.submit(
            dst, src, priority=priority, dependencies=(start, initialized), label="test.gpu.copy"
        )
        assert task._recorded.is_set()
        marker = torch.cuda.Event(enable_timing=True)
        marker.record(scheduler._directions[d2h]._dma[int(priority)])
        return dst, task, marker

    # Both logical requests enter the CE streams while their producer is held.
    # The small high-priority copy can complete while bulk chunks are outstanding.
    try:
        bulk, bulk_task, bulk_marker = transfer(128 * chunk_bytes, 47, CopyPriority.BULK)
        urgent, urgent_task, urgent_marker = transfer(chunk_bytes, 19, CopyPriority.ACTIVATION)
    finally:
        memops.write(default, gate.data_ptr(), 1)
    try:
        bulk_marker.synchronize()
        urgent_marker.synchronize()
        assert urgent_marker.elapsed_time(bulk_marker) > 0
        assert bulk_task.query() and urgent_task.query()
        assert torch.all(bulk == 47)
        assert torch.all(urgent == 19)
    finally:
        scheduler.close()
