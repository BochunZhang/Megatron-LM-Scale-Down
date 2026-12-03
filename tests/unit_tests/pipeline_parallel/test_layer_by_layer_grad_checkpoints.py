# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import os
from concurrent.futures import Future
from contextlib import nullcontext
from queue import Queue
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from megatron.core.pipeline_parallel import layer_by_layer_grad_checkpoints as checkpoints


class _DeviceTensor:
    is_cuda = True

    def __init__(self, data):
        self.data = data
        self.shape, self.dtype, self.nbytes = data.shape, data.dtype, data.nbytes
        self.device = torch.device("cuda", 0)
        self.streams = []

    def numel(self):
        return self.data.numel()

    def detach(self):
        return self

    def contiguous(self):
        return self

    def record_stream(self, stream):
        self.streams.append(stream)


class _Copy:
    def __init__(self, dst, src, dependencies):
        self.dst, self.src, self.dependencies = dst, src, dependencies
        self.done = Event()
        self.waiting = Event()

    def is_ready(self):
        return all(
            dependency.done() if isinstance(dependency, Future) else dependency.query()
            for dependency in self.dependencies
        )

    def complete(self):
        assert self.is_ready()
        dst = self.dst.data if isinstance(self.dst, _DeviceTensor) else self.dst
        src = self.src.data if isinstance(self.src, _DeviceTensor) else self.src
        dst.copy_(src)
        self.done.set()

    def query(self):
        return self.done.is_set()

    def synchronize(self):
        self.waiting.set()
        assert self.done.wait(5), "A test left a mocked copy outstanding."

    def wait(self, stream):
        self.synchronize()
        stream.waits.append(self)


@pytest.fixture
def copy_path(monkeypatch):
    copies = []

    def submit(dst, src, *, priority, dependencies, label):
        assert priority == checkpoints.CopyPriority.ACTIVATION
        copy = _Copy(dst, src, dependencies)
        copies.append(copy)
        return copy

    producer = SimpleNamespace(record_event=lambda: SimpleNamespace(query=lambda: True), waits=[])
    allocation = SimpleNamespace(
        device=torch.device("cuda", 0), record_event=lambda: SimpleNamespace(query=lambda: True)
    )
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *args, pin_memory=False, **kwargs: empty(*args, **kwargs))
    monkeypatch.setattr(
        torch, "empty_like", lambda host, **_: _DeviceTensor(empty(host.shape, dtype=host.dtype))
    )
    monkeypatch.setattr(torch.cuda, "Stream", lambda **_: allocation)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: producer)
    return SimpleNamespace(copies=copies, scheduler=SimpleNamespace(submit=submit), producer=producer)


def _gradient(value):
    return _DeviceTensor(torch.full((3, 4), value, dtype=torch.bfloat16))


def test_gradient_checkpoint_slot_waits_for_previous_h2d(copy_path):
    transport = checkpoints.LayerByLayerGradientCheckpoints(
        tier="cpu", nvme_path=None, num_microbatches=2, copy_scheduler=copy_path.scheduler
    )
    transport.save(0, _gradient(1))
    with pytest.raises(RuntimeError, match="prefetched before reusing"):
        transport.save(0, _gradient(2))
    first = transport.prefetch(0)
    with pytest.raises(RuntimeError, match="pending reload"):
        transport.prefetch(0)
    transport.save(0, _gradient(2))
    second = transport.prefetch(0)
    store_first, reload_first, store_second, reload_second = copy_path.copies

    assert store_first.dst is reload_first.src is store_second.dst is reload_second.src
    assert reload_first in store_second.dependencies
    store_first.complete()
    assert reload_first.is_ready() and not store_second.is_ready()
    reload_first.complete()
    store_second.complete()
    reload_second.complete()
    torch.testing.assert_close(transport.take(first).data, _gradient(1).data)
    torch.testing.assert_close(transport.take(second).data, _gradient(2).data)
    assert copy_path.producer.waits == [reload_first, reload_second]
    assert second.tensor.streams == [copy_path.producer]
    transport.close()
    transport.close()


def test_cpu_gradient_and_activation_checkpoints_share_slot_across_steps(copy_path):
    transport = checkpoints.LayerByLayerGradientCheckpoints(
        tier="cpu", nvme_path=None, num_microbatches=1, copy_scheduler=copy_path.scheduler
    )
    activation = _gradient(1)
    host, waits = transport.acquire_activation_slot(0, activation)
    assert waits == ()
    with pytest.raises(RuntimeError, match="no published completion"):
        transport.save(0, _gradient(2))

    activation_d2h = _Copy(host, activation, waits)
    activation_d2h.complete()
    transport.mark_activation_slot(0, activation_d2h)
    disk_reader = Future()
    transport.mark_activation_slot(0, disk_reader)
    head = _gradient(0)
    head_h2d = _Copy(head, host, (activation_d2h,))
    transport.mark_activation_slot(0, head_h2d)

    transport.save(0, _gradient(2))
    store_gradient, = copy_path.copies
    assert store_gradient.dst is host
    assert head_h2d in store_gradient.dependencies and disk_reader in store_gradient.dependencies
    disk_reader.set_result(None)
    assert not store_gradient.is_ready()
    head_h2d.complete()
    store_gradient.complete()
    torch.testing.assert_close(head.data, activation.data)
    with pytest.raises(RuntimeError, match="prefetched before reusing"):
        transport.acquire_activation_slot(0, _gradient(3))

    reload_gradient = transport.prefetch(0)
    next_activation = _gradient(3)
    reused, waits = transport.acquire_activation_slot(0, next_activation)
    assert reused is host and waits == (reload_gradient.ready,)
    next_d2h = _Copy(reused, next_activation, waits)
    transport.mark_activation_slot(0, next_d2h)
    assert not next_d2h.is_ready()
    reload_gradient.ready.complete()
    next_d2h.complete()
    torch.testing.assert_close(transport.take(reload_gradient).data, _gradient(2).data)
    torch.testing.assert_close(host, next_activation.data)
    transport.close()


def test_gpu_gradient_checkpoints_retain_device_storage_without_copies(copy_path, monkeypatch):
    first, second = _gradient(1), _gradient(2)
    wrong_shape = _DeviceTensor(torch.zeros((2, 4), dtype=torch.bfloat16))
    events = []

    def record_event():
        event = SimpleNamespace(synchronize=lambda: None)
        event.wait = lambda stream: stream.waits.append(event)
        events.append(event)
        return event

    def reject_buffer(*args, **kwargs):
        raise AssertionError("GPU checkpoints should not allocate a copy buffer or stream.")

    monkeypatch.setattr(torch, "empty", reject_buffer)
    monkeypatch.setattr(torch, "empty_like", reject_buffer)
    monkeypatch.setattr(torch.cuda, "Stream", reject_buffer)
    copy_path.producer.record_event = record_event
    transport = checkpoints.LayerByLayerGradientCheckpoints(
        tier="gpu", nvme_path=None, num_microbatches=1, copy_scheduler=None
    )
    transport.save(0, first)
    with pytest.raises(RuntimeError, match="prefetched before reusing"):
        transport.save(0, second)
    first_handle = transport.prefetch(0)
    with pytest.raises(ValueError, match="shape, dtype or device changed"):
        transport.save(0, wrong_shape)
    transport.save(0, second)
    second_handle = transport.prefetch(0)
    with pytest.raises(RuntimeError, match="Only CPU"):
        transport.acquire_activation_slot(0, second)

    assert transport.take(first_handle) is first and transport.take(second_handle) is second
    assert copy_path.producer.waits == events
    assert first.streams == second.streams == [copy_path.producer]
    transport.close()


def test_nvme_reuses_bounded_staging_after_io_and_h2d(copy_path, tmp_path, monkeypatch):
    requests = Queue()
    disk = {}
    num_microbatches = 5

    def transfer(buffer, filename, *, write, offset, priority):
        assert len(buffer) == 4096
        assert priority == (
            checkpoints.StoragePriority.ACTIVATION_WRITE if write else checkpoints.StoragePriority.ACTIVATION_READ
        )
        assert buffer.obj.ctypes.data % checkpoints.NVMeOffload.buffer_alignment == 0
        assert os.path.getsize(filename) == num_microbatches * 4096
        done = Future()
        requests.put((buffer, filename, write, offset, done))
        return done

    def complete_request(write, offset):
        buffer, filename, request_write, request_offset, done = requests.get(timeout=5)
        assert (request_write, request_offset) == (write, offset)
        if write:
            disk[offset] = bytes(buffer)
        else:
            buffer[:] = disk[offset]
        done.set_result(None)
        return filename

    monkeypatch.setattr(
        checkpoints.NativeStorageQueue, "for_device", lambda device: SimpleNamespace(transfer=transfer)
    )
    monkeypatch.setattr(os, "posix_fallocate", lambda fd, start, size: os.ftruncate(fd, start + size), raising=False)
    transport = checkpoints.LayerByLayerGradientCheckpoints(
        tier="nvme", nvme_path=tmp_path, num_microbatches=num_microbatches, copy_scheduler=copy_path.scheduler
    )
    for microbatch in range(num_microbatches):
        transport.save(microbatch, _gradient(microbatch + 3))
    handles = [transport.prefetch(mb) for mb in range(num_microbatches)]
    writes = copy_path.copies[:num_microbatches]
    reads = copy_path.copies[num_microbatches:]
    write_slots = {copy.dst.data_ptr() for copy in writes}
    read_slots = {copy.src.data_ptr() for copy in reads}
    assert len(write_slots) == len(read_slots) == 2
    assert write_slots.isdisjoint(read_slots)

    writes[0].complete()
    assert not writes[2].is_ready()
    filename = complete_request(True, 0)
    assert writes[2].is_ready() and not reads[0].is_ready()
    complete_request(False, 0)
    assert reads[0].is_ready() and not reads[1].is_ready()

    writes[1].complete()
    complete_request(True, 4096)
    complete_request(False, 4096)
    reads[1].complete()
    writes[2].complete()
    complete_request(True, 8192)
    assert reads[0].waiting.wait(5), "Third read did not wait for the first H2D to release its slot."
    assert requests.empty()
    reads[0].complete()
    complete_request(False, 8192)
    reads[2].complete()

    for microbatch in range(3, num_microbatches):
        writes[microbatch].complete()
        complete_request(True, microbatch * 4096)
        complete_request(False, microbatch * 4096)
        reads[microbatch].complete()
    for microbatch, handle in enumerate(handles):
        torch.testing.assert_close(transport.take(handle).data, _gradient(microbatch + 3).data)

    transport.save(0, _gradient(8))
    handle = transport.prefetch(0)
    rewrite, reread = copy_path.copies[-2:]
    assert rewrite.dst.data_ptr() in write_slots and reads[0] in rewrite.dependencies
    assert reread.src.data_ptr() in read_slots
    rewrite.complete()
    assert complete_request(True, 0) == filename
    complete_request(False, 0)
    reread.complete()
    torch.testing.assert_close(transport.take(handle).data, _gradient(8).data)
    transport.close()
    assert not os.path.exists(filename)
