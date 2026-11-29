# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Bounded submission of native direct I/O for one device and process."""

import heapq
from concurrent.futures import Future, ThreadPoolExecutor
from enum import IntEnum
from itertools import count
from threading import Lock
from weakref import WeakValueDictionary


class StoragePriority(IntEnum):
    """Ordering of ready requests on each local or emulated SSD."""

    ACTIVATION_READ = 0
    ACTIVATION_WRITE = 10
    WEIGHT_DEMAND = 15
    WEIGHT = 20
    OPTIMIZER_READ = 30
    OPTIMIZER_WRITE = 40


class NativeStorageQueue:
    """Run one chunk at a time and reconsider priorities after each completion."""

    _queues = WeakValueDictionary()
    _registry_lock = Lock()
    _chunk_bytes = 8 * 1024**2

    @classmethod
    def for_device(cls, device: int) -> "NativeStorageQueue":
        """Share the queue between activation and FSDP swap on the same filesystem."""
        with cls._registry_lock:
            queue = cls._queues.get(device)
            if queue is None:
                queue = cls()
                cls._queues[device] = queue
            return queue

    def __init__(self) -> None:
        try:
            from megatron_nvme_aio import create_worker, submit, wait
        except ImportError as error:
            raise RuntimeError(
                "Native swap requires the optional megatron_nvme_aio extension "
                "built from Megatron-LM's src/nvme/deepspeed."
            ) from error
        self._worker = create_worker()
        self._submit = submit
        self._wait = wait
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fsdp-storage")
        self._lock = Lock()
        self._sequence = count()
        self._pending = []
        self._running = False

    def transfer(
        self, buffer: memoryview, path: str, *, write: bool, offset: int, priority: int
    ) -> Future[None]:
        """Queue an aligned byte buffer. Its owner must wait before reuse."""
        done = Future()
        buffer = memoryview(buffer).cast("B")
        if not buffer:
            done.set_result(None)
            return done
        # Mark it running before exposing it to callers, so a successful
        # cancellation cannot imply that an outstanding DMA is finished.
        done.set_running_or_notify_cancel()
        with self._lock:
            heapq.heappush(
                self._pending,
                (priority, next(self._sequence), done, buffer, path, write, offset, 0),
            )
            if not self._running:
                self._running = True
                self._executor.submit(self._drain)
        return done

    def _drain(self) -> None:
        while True:
            with self._lock:
                if not self._pending:
                    self._running = False
                    return
                priority, order, done, buffer, path, write, offset, start = heapq.heappop(
                    self._pending
                )
            end = min(start + self._chunk_bytes, buffer.nbytes)
            try:
                self._wait(
                    self._submit(self._worker, buffer[start:end], path, write, offset + start)
                )
            except BaseException as error:
                done.set_exception(error)
                continue
            if end == buffer.nbytes:
                done.set_result(None)
            else:
                with self._lock:
                    heapq.heappush(
                        self._pending, (priority, order, done, buffer, path, write, offset, end)
                    )
