# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import Future
from functools import partial
from threading import Event
from unittest.mock import Mock

import pytest
import torch

from megatron.core.distributed.fsdp.src.megatron_fsdp.priority_copy import (
    CopyPriority,
    _CopyDirection,
)


def test_ready_heads_preserve_fifo_and_skip_unready_requests(monkeypatch):
    # Drive the queue directly so each snapshot has deterministic membership.
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(_CopyDirection, "_run", lambda self: None)
    direction = _CopyDirection(torch.device("cpu"), chunk_bytes=64)
    io = Future()
    blocked = Mock(priority=CopyPriority.ACTIVATION, dependencies=(io,))
    first = Mock(priority=CopyPriority.ACTIVATION, dependencies=())
    second = Mock(priority=CopyPriority.ACTIVATION, dependencies=())
    bulk = Mock(priority=CopyPriority.BULK, dependencies=())
    try:
        for request in (blocked, first, second, bulk):
            direction.submit(request)
        heads = direction._take_ready_heads(len(CopyPriority))
        assert {priority: entry[2] for priority, entry in heads.items()} == {
            CopyPriority.ACTIVATION: first,
            CopyPriority.BULK: bulk,
        }
        io.set_result(None)
        assert direction._next_ready()[2] is blocked
        assert direction._next_ready()[2] is second
    finally:
        direction.close()


@pytest.fixture
def scheduler():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA copy engine")
    pytest.importorskip("triton")
    from megatron.core.distributed.fsdp.src.megatron_fsdp.gpu_priority_copy import (
        GpuPriorityCopyScheduler,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    scheduler = GpuPriorityCopyScheduler(device, 64 * 1024)
    try:
        yield scheduler
    finally:
        scheduler.close()


@pytest.mark.parametrize("d2h", [False, True], ids=["h2d", "d2h"])
def test_gpu_arbiter_serves_urgent_transfer_before_bulk_tail(scheduler, d2h, monkeypatch):
    chunk_bytes = 64 * 1024
    first_chunk, resume = Event(), Event()
    order = []
    copy_chunk = _CopyDirection._copy_chunk

    def record_chunk(direction, copy, chunk_done):
        order.append(copy.label)
        final = copy_chunk(direction, copy, chunk_done)
        if len(order) == 1:
            first_chunk.set()
            assert resume.wait(timeout=30)
        return final

    monkeypatch.setattr(_CopyDirection, "_copy_chunk", record_chunk)

    def buffers(size, value):
        host = torch.full((size,), value, dtype=torch.uint8, pin_memory=True)
        gpu = torch.full((size,), value, dtype=torch.uint8, device="cuda")
        dst, src = (host, gpu) if d2h else (gpu, host)
        dst.zero_()
        return dst, src

    bulk = buffers(3 * chunk_bytes - 7, 47)
    urgent = buffers(chunk_bytes, 19)
    # Finish setup so both requests are ready at the first arbitration boundary.
    torch.cuda.current_stream().synchronize()
    try:
        bulk_task = scheduler.submit(
            *bulk, priority=CopyPriority.BULK, dependencies=(), label="bulk"
        )
        assert first_chunk.wait(timeout=30)
        urgent_task = scheduler.submit(
            *urgent, priority=CopyPriority.ACTIVATION, dependencies=(), label="urgent"
        )
    finally:
        resume.set()

    bulk_task.synchronize()
    urgent_task.synchronize()
    assert order == ["bulk", "urgent", "bulk", "bulk"]
    assert scheduler._directions[d2h]._winner.item() == CopyPriority.ACTIVATION
    assert torch.all(bulk[0] == 47)
    assert torch.all(urgent[0] == 19)


def test_blocked_activation_allows_dependent_round_trip(scheduler, monkeypatch):
    # A host I/O request is outstanding when a device producer publishes its data.
    source = torch.arange(4096, device="cuda", dtype=torch.int32)
    staging = torch.zeros(source.shape, dtype=source.dtype, pin_memory=True)
    result = torch.zeros_like(source)
    producer = torch.cuda.current_stream().record_event()
    io = Future()
    # A synchronous result() during submit must fail the test without hanging it.
    monkeypatch.setattr(io, "result", partial(io.result, timeout=0))
    try:
        blocked = scheduler.submit(
            result, staging, priority=CopyPriority.ACTIVATION, dependencies=(io,), label="blocked"
        )
        d2h = scheduler.submit(
            staging, source, priority=CopyPriority.BULK, dependencies=(producer,), label="d2h"
        )
        h2d = scheduler.submit(
            result, staging, priority=CopyPriority.WEIGHT, dependencies=(d2h, producer), label="h2d"
        )
        consumer = torch.cuda.Stream()
        h2d.wait(consumer)
        with torch.cuda.stream(consumer):
            snapshot = result.clone()
        consumer.synchronize()
        assert torch.equal(snapshot, source)
        assert not blocked.query()
    finally:
        io.set_exception(OSError("failed activation read"))

    with pytest.raises(RuntimeError) as error:
        blocked.synchronize()
    assert isinstance(error.value.__cause__, OSError)
