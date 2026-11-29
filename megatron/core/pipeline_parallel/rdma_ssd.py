# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Paired RDMA-backed storage for layer-major training.

A client and its service share one registered host staging window per endpoint.
UCX moves the payload over an RDMA transport. The service stores the bytes in
committed host RAM and then HBM, with the window as a local copy buffer. The
rendezvous directory contains only endpoint metadata and lifecycle status.
"""

from __future__ import annotations

import argparse
import atexit
import base64
import ctypes
import heapq
import itertools
import json
import logging
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

import torch

logger = logging.getLogger(__name__)
_GIB = 1 << 30
_DEFAULT_CHUNK = 8 << 20
_RDMA_TLS = {"rc", "rc_x", "rc_verbs", "dc", "dc_x"}
_RENDEZVOUS = "MEGATRON_RDMA_SSD_RENDEZVOUS"
_PROTOCOL = 1
_SETUP_TIMEOUT = 600.0
_TRANSFER_TIMEOUT = 60.0


def _rdma_transports() -> str:
    tls = os.environ.setdefault("UCX_TLS", "rc,cuda_copy")
    transports = {name.strip() for name in tls.split(",")}
    if not transports & _RDMA_TLS or transports - (_RDMA_TLS | {"cuda_copy"}):
        raise ValueError("RDMA SSD requires UCX_TLS containing only RC/DC and optional cuda_copy")
    return tls


class _Rendezvous:
    def __init__(self, path: Path, pair: int) -> None:
        if pair < 0:
            raise ValueError("RDMA SSD pair must be nonnegative")
        if not path.is_dir() or path.stat().st_mode & 0o077:
            raise ValueError("RDMA SSD requires an existing private rendezvous directory (mode 0700)")
        self.path = path
        self.pair = pair

    def read(self, state: str) -> dict:
        filename = self.path / f"{self.pair}.{state}.json"
        with filename.open() as stream:
            return json.load(stream)

    def publish(self, state: str, payload: dict) -> None:
        final = self.path / f"{self.pair}.{state}.json"
        with tempfile.NamedTemporaryFile(mode="w", dir=self.path, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream)
        try:
            # Exclusive publish catches duplicate clients and stale rendezvous state.
            os.link(temporary, final)  # Both paths share the rendezvous filesystem.
        finally:
            temporary.unlink()

    def wait(self, state: str, timeout: float = _SETUP_TIMEOUT) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            try:
                error = self.read("error")["error"]
            except FileNotFoundError:
                pass
            else:
                raise RuntimeError(f"RDMA SSD service {self.pair} failed: {error}")
            try:
                return self.read(state)
            except FileNotFoundError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"RDMA SSD pair {self.pair} did not publish {state}")
                time.sleep(0.05)


class _Endpoint:
    def __init__(self, name: str, chunk_bytes: int) -> None:
        _rdma_transports()
        try:
            from nixl._api import nixl_agent, nixl_agent_config
        except ImportError as error:
            raise RuntimeError("RDMA SSD requires the optional NIXL package with UCX support") from error

        self.window = torch.empty(chunk_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
        self.agent = nixl_agent(name, nixl_agent_config(backends=["UCX"]))
        if "DRAM" not in self.agent.get_backend_mem_types("UCX"):
            raise RuntimeError("NIXL UCX backend has no host memory support")
        self.registration = self.agent.register_memory([self.window])
        if not self.registration:
            raise RuntimeError("NIXL failed to register the RDMA SSD staging window")
        self.peer = None
        self._notifs: deque[bytes] = deque()
        self._handle = None

    def metadata(self) -> str:
        return base64.b64encode(self.agent.get_agent_metadata()).decode("ascii")

    def connect(self, peer_metadata: str) -> None:
        self.peer = self.agent.add_remote_agent(base64.b64decode(peer_metadata, validate=True))
        self.agent.make_connection(self.peer)

    def send(self, message: bytes) -> None:
        self.agent.send_notif(self.peer, message)

    def receive(self, timeout: float | None = _TRANSFER_TIMEOUT) -> bytes:
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self._notifs:
            self._notifs.extend(self.agent.get_new_notifs().get(self.peer, ()))
            if not self._notifs:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("RDMA SSD notification did not arrive")
                time.sleep(0.00002)
        return self._notifs.popleft()

    def transfer(self, direction: str, peer_address: int, size: int, message: bytes = b"") -> None:
        local = self.agent.get_xfer_descs([(self.window.data_ptr(), size, 0)], "DRAM")
        remote = self.agent.get_xfer_descs([(peer_address, size, 0)], "DRAM")
        self._handle = self.agent.initialize_xfer(direction, local, remote, self.peer, notif_msg=message)
        deadline = time.monotonic() + _TRANSFER_TIMEOUT
        state = self.agent.transfer(self._handle)
        while state == "PROC":
            if time.monotonic() >= deadline:
                # Preserve the handle and the registered window. A timeout does not
                # prove that a remote DMA or a completion notification has stopped.
                raise TimeoutError(f"RDMA SSD {direction} timed out")
            time.sleep(0)
            state = self.agent.check_xfer_state(self._handle)
        self.agent.release_xfer_handle(self._handle)
        self._handle = None
        if state != "DONE":
            raise RuntimeError(f"RDMA SSD {direction} failed ({state})")

    def close(self) -> None:
        if self._handle is not None:
            if self.agent.check_xfer_state(self._handle) == "PROC":
                raise RuntimeError("RDMA SSD staging window still has an in-flight transfer")
            self.agent.release_xfer_handle(self._handle)
            self._handle = None
        if self.peer is not None:
            self.agent.remove_remote_agent(self.peer)
            self.peer = None
        if self.registration is not None:
            self.agent.deregister_memory(self.registration)
            self.registration = None


class _RdmaLink:
    def __init__(self, rendezvous: _Rendezvous) -> None:
        self.rendezvous = rendezvous
        description = rendezvous.wait("service")
        if description["version"] != _PROTOCOL:
            raise RuntimeError("RDMA SSD client and service protocol versions differ")
        self.host_bytes = description["host_bytes"]
        self.capacity = self.host_bytes + description["hbm_bytes"]
        self.chunk_bytes = description["chunk_bytes"]
        self._rates = {
            True: description["write_gib_s"] * _GIB, False: description["read_gib_s"] * _GIB
        }
        self._remote_window = description["address"]
        self._next_message = itertools.count()
        self._endpoint = _Endpoint(f"ssd-client-{rendezvous.pair}", self.chunk_bytes)
        try:
            self._endpoint.connect(description["metadata"])
            rendezvous.publish("client", {"metadata": self._endpoint.metadata()})
            rendezvous.wait("ready")
        except BaseException:
            self._endpoint.close()
            raise
        logger.info("RDMA SSD pair %d attached with capacity %d bytes", rendezvous.pair, self.capacity)

    def copy(self, write: bool, storage_offset: int, buffer_address: int, size: int) -> None:
        endpoint = self._endpoint
        sequence = next(self._next_message)
        op = "W" if write else "R"
        command = f"{op} {sequence} {storage_offset} {size}".encode("ascii")
        label = "write" if write else "read"
        start = time.monotonic()
        with torch.cuda.nvtx.range(f"RDMA SSD {label} bytes={size}"):
            if write:
                ctypes.memmove(endpoint.window.data_ptr(), buffer_address, size)
                endpoint.transfer("WRITE", self._remote_window, size, command)
            else:
                endpoint.send(command)
            if endpoint.receive() != f"K {sequence}".encode("ascii"):
                raise RuntimeError(f"Invalid RDMA SSD reply for {label} {sequence}")
            if not write:
                endpoint.transfer("READ", self._remote_window, size)
                ctypes.memmove(buffer_address, endpoint.window.data_ptr(), size)
            remaining = size / self._rates[write] - (time.monotonic() - start)
            if remaining > 0:
                time.sleep(remaining)

    def close(self, *, graceful: bool) -> None:
        try:
            if graceful:
                self._endpoint.send(b"Q")
                self.rendezvous.wait("closed", _TRANSFER_TIMEOUT)
        finally:
            self._endpoint.close()


@dataclass
class _Request:
    sequence: int
    priority: int
    region: RdmaSsdRegion
    start: int
    end: int
    spans: deque[tuple[int, int]]
    buffer: torch.Tensor
    write: bool
    future: Future[None]
    completed: int = 0

    def overlaps(self, other: _Request) -> bool:
        return (other.write or self.write) and self.start < other.end and other.start < self.end


class RdmaSsdRegion:
    """A reusable logical extent of a paired RDMA SSD, with asynchronous positional I/O."""

    def __init__(self, client: RdmaSsdClient) -> None:
        self._client = client
        self._spans: list[tuple[int, int]] = []
        self._size = 0
        self._pending: dict[int, _Request] = {}
        self._closed = False

    def reserve(self, size: int) -> None:
        """Extend this region to at least size bytes and preserve existing byte offsets."""
        if size < 0:
            raise ValueError("RDMA SSD reservation must be nonnegative")
        with self._client._ready:
            self._client._check_open()
            if self._closed:
                raise RuntimeError("RDMA SSD region is closed")
            if size > self._size:
                self._spans.extend(self._client._reserve(size - self._size))
                self._size = size

    def _slice(self, offset: int, length: int) -> deque[tuple[int, int]]:
        spans = deque()
        for start, size in self._spans:
            if offset >= size:
                offset -= size
                continue
            take = min(size - offset, length)
            if take:
                spans.append((start + offset, take))
            length -= take
            if not length:
                break
            offset = 0
        return spans

    def pwrite(self, buffer: torch.Tensor, offset: int = 0, *, priority: int = 10) -> Future[None]:
        """Enqueue a contiguous CPU tensor write. Reuse the buffer after completion."""
        return self._client._submit(self, buffer, offset, priority, write=True)

    def pread(self, buffer: torch.Tensor, offset: int = 0, *, priority: int = 10) -> Future[None]:
        """Enqueue a contiguous CPU tensor read. Consume the buffer after completion."""
        return self._client._submit(self, buffer, offset, priority, write=False)

    def close(self) -> None:
        """Drain region requests and return its extents to the client."""
        with self._client._ready:
            self._closed = True
            self._client._ready.wait_for(lambda: not self._pending)
            self._client._free.extend(self._spans)
            self._client._coalesce()
            self._spans.clear()


class RdmaSsdClient:
    """Share one priority queue and RDMA link among a training rank's stores."""

    def __init__(self, link: _RdmaLink) -> None:
        self._link = link
        self._ready = threading.Condition()
        self._queue: list[tuple[int, int, _Request]] = []
        self._free = [(0, link.capacity)]
        self._free_bytes = link.capacity
        self._sequence = itertools.count()
        self._pending = 0
        self._closed = False
        self._failure: Exception | None = None
        self._worker = threading.Thread(target=self._run, name="rdma-ssd", daemon=True)
        self._worker.start()

    def _check_open(self) -> None:
        if self._failure is not None:
            raise RuntimeError("RDMA SSD client has failed") from self._failure
        if self._closed:
            raise RuntimeError("RDMA SSD client is closed")

    def allocate(self, size: int) -> RdmaSsdRegion:
        """Allocate a region with the requested initial size in bytes."""
        region = RdmaSsdRegion(self)
        region.reserve(size)
        return region

    def _reserve(self, size: int) -> list[tuple[int, int]]:
        if size > self._free_bytes:
            raise RuntimeError(f"RDMA SSD capacity exceeded ({size} requested, {self._free_bytes} free)")
        self._free_bytes -= size
        reserved = []
        used = 0
        for start, available in self._free:
            take = min(size, available)
            reserved.append((start, take))
            size -= take
            used += 1
            if not size:
                if take != available:
                    self._free[used - 1] = (start + take, available - take)
                    used -= 1
                break
        del self._free[:used]
        return reserved

    def _coalesce(self) -> None:
        spans = []
        for start, size in sorted(self._free):
            if spans and spans[-1][0] + spans[-1][1] == start:
                previous, length = spans[-1]
                spans[-1] = (previous, length + size)
            else:
                spans.append((start, size))
        self._free = spans
        self._free_bytes = sum(size for _, size in spans)

    def _submit(
        self, region: RdmaSsdRegion, buffer: torch.Tensor, offset: int, priority: int, *, write: bool
    ) -> Future[None]:
        if buffer.device.type != "cpu" or not buffer.is_contiguous():
            raise ValueError("RDMA SSD I/O requires a contiguous CPU tensor")
        length = buffer.numel() * buffer.element_size()
        future = Future()
        with self._ready:
            self._check_open()
            if region._closed or offset < 0 or offset + length > region._size:
                raise ValueError("RDMA SSD request is outside an open region")
            if length:
                sequence = next(self._sequence)
                request = _Request(
                    sequence, priority, region, offset, offset + length, region._slice(offset, length),
                    buffer, write, future,
                )
                region._pending[sequence] = request
                self._pending += 1
                heapq.heappush(self._queue, (priority, sequence, request))
                self._ready.notify_all()
            else:
                future.set_result(None)
        return future

    def _next(self) -> _Request:
        # Overlapping operations retain submission order. Unrelated activation
        # reads may bypass a lower-priority write, including within one swap file.
        blocked = []
        while self._queue:
            item = heapq.heappop(self._queue)
            request = item[2]
            if not any(
                seq < request.sequence and request.overlaps(other)
                for seq, other in request.region._pending.items()
            ):
                break
            blocked.append(item)
        else:
            raise RuntimeError("RDMA SSD queue lost its earliest request")
        for item in blocked:
            heapq.heappush(self._queue, item)
        return request

    def _complete(self, request: _Request) -> None:
        del request.region._pending[request.sequence]
        self._pending -= 1

    def _run(self) -> None:
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._closed or self._queue)
                if not self._queue:
                    return
                request = self._next()
                if not request.completed and not request.future.set_running_or_notify_cancel():
                    self._complete(request)
                    self._ready.notify_all()
                    continue
            try:
                offset, size = request.spans.popleft()
                length = min(size, self._link.chunk_bytes)
                self._link.copy(request.write, offset, request.buffer.data_ptr() + request.completed, length)
            except Exception as error:
                with self._ready:
                    self._failure = error
                    failed = [request] + [item[2] for item in self._queue]
                    self._queue.clear()
                    for pending in failed:
                        self._complete(pending)
                    self._ready.notify_all()
                for pending in failed:
                    if pending.future.running() or pending.future.set_running_or_notify_cancel():
                        pending.future.set_exception(error)
                return
            request.completed += length
            if length != size:
                request.spans.appendleft((offset + length, size - length))
            with self._ready:
                if request.spans:
                    heapq.heappush(self._queue, (request.priority, request.sequence, request))
                    continue
                self._complete(request)
                self._ready.notify_all()
            request.future.set_result(None)

    def flush(self) -> None:
        """Wait for submitted I/O and surface any link failure."""
        with self._ready:
            self._ready.wait_for(lambda: not self._pending)
            if self._failure is not None:
                raise RuntimeError("RDMA SSD I/O failed") from self._failure

    def close(self) -> None:
        """Drain and disconnect the client and gracefully finish its paired service."""
        with self._ready:
            if self._closed:
                return
            self._closed = True
            self._ready.notify_all()
        self._worker.join()
        try:
            self.flush()
        finally:
            self._link.close(graceful=self._failure is None)


_client: RdmaSsdClient | None = None
_client_lock = threading.Lock()


def rdma_ssd_client() -> RdmaSsdClient:
    """Return this process's SSD client, paired with the service for its global rank."""
    global _client
    with _client_lock:
        if _client is None:
            root = os.environ.get(_RENDEZVOUS)
            if not root:
                raise RuntimeError(f"Set {_RENDEZVOUS} or use the RDMA SSD launch command")
            pair = int(os.environ.get("MEGATRON_RDMA_SSD_PAIR", os.environ.get("RANK", "0")))
            _client = RdmaSsdClient(_RdmaLink(_Rendezvous(Path(root), pair)))
        return _client


def close_rdma_ssd_client() -> None:
    """Drain a process's RDMA SSD link and finish the storage service, if configured."""
    with _client_lock:
        if _client is not None:
            _client.close()


def _on_exit() -> None:
    try:
        close_rdma_ssd_client()
    except Exception:
        logger.exception("RDMA SSD client shutdown failed")


atexit.register(_on_exit)


def _serve(args: argparse.Namespace) -> None:
    rendezvous = _Rendezvous(args.rendezvous_dir, args.pair)
    rendezvous.publish("owner", {"pid": os.getpid()})
    endpoint = None
    transferred = {("R", "host"): 0, ("W", "host"): 0, ("R", "hbm"): 0, ("W", "hbm"): 0}
    try:
        tls = _rdma_transports()
        torch.set_num_threads(1)
        device = torch.device("cuda", args.device)
        torch.cuda.set_device(device)
        endpoint = _Endpoint(f"ssd-service-{args.pair}", args.chunk_bytes)
        if args.hbm_bytes == "auto":
            free_hbm, _ = torch.cuda.mem_get_info(device)
            hbm_bytes = max(0, free_hbm - 2 * _GIB)
        else:
            hbm_bytes = int(args.hbm_bytes)
        if args.host_bytes + hbm_bytes <= 0:
            raise ValueError("RDMA SSD capacity must be positive")
        # Commit host RAM up front. Only the small transfer window is pinned and registered.
        host = torch.zeros(args.host_bytes, dtype=torch.uint8, device="cpu")
        hbm = torch.empty(hbm_bytes, dtype=torch.uint8, device=device) if hbm_bytes else None
        rendezvous.publish(
            "service",
            {
                "metadata": endpoint.metadata(),
                "version": _PROTOCOL,
                "address": endpoint.window.data_ptr(),
                "host_bytes": host.numel(),
                "hbm_bytes": hbm_bytes,
                "chunk_bytes": args.chunk_bytes,
                "write_gib_s": args.write_gib_s,
                "read_gib_s": args.read_gib_s,
                "ucx_tls": tls,
            },
        )
        endpoint.connect(rendezvous.wait("client")["metadata"])
        rendezvous.publish("ready", {})
        logger.info(
            "RDMA SSD pair %d ready, host=%d bytes HBM=%d bytes UCX_TLS=%s",
            args.pair, host.numel(), hbm_bytes, tls,
        )
        sequence = 0
        while (message := endpoint.receive(timeout=None)) != b"Q":
            direction, received, offset, length = message.decode("ascii").split()
            offset, length = int(offset), int(length)
            if (
                int(received) != sequence or direction not in {"W", "R"}
                or not 0 < length <= args.chunk_bytes
                or not 0 <= offset <= host.numel() + hbm_bytes - length
            ):
                raise ValueError(f"Invalid RDMA SSD request {message!r}")
            host_length = min(length, max(0, host.numel() - offset))
            if host_length:
                storage_address = host.data_ptr() + offset
                window_address = endpoint.window.data_ptr()
                if direction == "W":
                    ctypes.memmove(storage_address, window_address, host_length)
                else:
                    ctypes.memmove(window_address, storage_address, host_length)
            if host_length != length:
                start = offset + host_length - host.numel()
                gpu = hbm[start : start + length - host_length]
                staging = endpoint.window[host_length:length]
                if direction == "W":
                    gpu.copy_(staging, non_blocking=False)
                else:
                    staging.copy_(gpu, non_blocking=False)
            endpoint.send(f"K {sequence}".encode("ascii"))
            sequence += 1
            transferred[direction, "host"] += host_length
            transferred[direction, "hbm"] += length - host_length
        endpoint.close()
        endpoint = None
        stats = {
            f"{'read' if op == 'R' else 'write'}_{tier}_bytes": size
            for (op, tier), size in transferred.items()
        }
        rendezvous.publish("closed", stats)
        logger.info("RDMA SSD pair %d closed with %s", args.pair, stats)
    except Exception as error:
        rendezvous.publish("error", {"error": str(error)})
        raise
    finally:
        if endpoint is not None:
            endpoint.close()


def _device_ordinals(value: str) -> list[int]:
    try:
        slots = [int(slot) for slot in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Enter comma-separated CUDA ordinals") from error
    if len(set(slots)) != len(slots) or min(slots) < 0:
        raise argparse.ArgumentTypeError("CUDA ordinals must be distinct and nonnegative")
    return slots


def _terminate(processes: list[subprocess.Popen]) -> None:
    alive = [process for process in processes if process.poll() is None]
    for process in alive:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 5
    for process in alive:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def _check_memory_budget(required: int) -> None:
    cgroup = Path("/sys/fs/cgroup")
    try:
        limit = (cgroup / "memory.max").read_text().strip()
        if limit != "max":
            available = int(limit) - int((cgroup / "memory.current").read_text())
            if available < required:
                raise RuntimeError(
                    f"RDMA SSD needs {required} bytes of host RAM, but the cgroup has {available} available"
                )
    except FileNotFoundError:
        pass


def _launch(args: argparse.Namespace, command: list[str]) -> int:
    train, storage = args.train_devices, args.storage_devices
    if not command or len(train) != len(storage) or set(train) & set(storage):
        raise ValueError("Provide a training command and equally sized, disjoint CUDA ordinal lists")
    _rdma_transports()
    _check_memory_budget(len(storage) * (args.host_bytes + 2 * args.chunk_bytes))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    slots = [slot.strip() for slot in visible.split(",")] if visible is not None else None

    def mask(ordinals: list[int]) -> str:
        if slots is not None and max(ordinals) >= len(slots):
            raise ValueError(f"CUDA ordinal outside CUDA_VISIBLE_DEVICES={visible!r}")
        return ",".join(str(ordinal) if slots is None else slots[ordinal] for ordinal in ordinals)

    with tempfile.TemporaryDirectory(prefix="layer-by-layer-rdma-ssd-", dir=args.rendezvous_base) as root:
        common_env = {**os.environ, _RENDEZVOUS: root}
        common_env.pop("MEGATRON_RDMA_SSD_PAIR", None)
        launched = []
        services = []
        try:
            for pair, slot in enumerate(storage):
                process = subprocess.Popen(
                    [
                        sys.executable, str(Path(__file__).resolve()), "serve",
                        "--rendezvous-dir", root, "--pair", str(pair), "--device", "0",
                        "--host-bytes", str(args.host_bytes), "--hbm-bytes", args.hbm_bytes,
                        "--chunk-bytes", str(args.chunk_bytes), "--write-gib-s", str(args.write_gib_s),
                        "--read-gib-s", str(args.read_gib_s),
                    ],
                    env={**common_env, "CUDA_VISIBLE_DEVICES": mask([slot])},
                    start_new_session=True,
                )
                launched.append(process)
                services.append(process)
            training = subprocess.Popen(
                command, env={**common_env, "CUDA_VISIBLE_DEVICES": mask(train)}, start_new_session=True
            )
            launched.append(training)
            while training.poll() is None:
                if any(process.poll() not in (None, 0) for process in services):
                    raise RuntimeError("An RDMA SSD service failed while training was active")
                time.sleep(0.2)
            if training.returncode:
                return training.returncode if training.returncode > 0 else 128 - training.returncode
            for pair, process in enumerate(services):
                if process.wait(timeout=_TRANSFER_TIMEOUT) != 0:
                    raise RuntimeError(f"RDMA SSD service {pair} failed")
                stats = _Rendezvous(Path(root), pair).read("closed")
                logger.info("RDMA SSD pair %d completed %s", pair, stats)
            return 0
        finally:
            _terminate(launched)


def _smoke(size: int, *, require_hbm: bool) -> None:
    client = rdma_ssd_client()
    link = client._link
    if require_hbm and not 0 < link.host_bytes < size <= link.capacity:
        raise ValueError("Smoke must write through both host RAM and HBM; adjust storage sizes")
    region = client.allocate(size // 2)
    expected = torch.randint(0, 256, (size,), dtype=torch.uint8, device="cpu")
    target = torch.empty_like(expected)
    try:
        started = time.monotonic()
        region.pwrite(expected[: size // 2]).result()
        region.reserve(size)
        region.pwrite(expected[size // 2 :], size // 2).result()
        write_seconds = time.monotonic() - started

        started = time.monotonic()
        region.pread(target, priority=0).result()
        read_seconds = time.monotonic() - started
        torch.testing.assert_close(target, expected, atol=0, rtol=0)

        for write, seconds in ((True, write_seconds), (False, read_seconds)):
            if seconds < size / link._rates[write]:
                raise RuntimeError("RDMA SSD exceeded its configured bandwidth cap")
        try:
            region.reserve(link.capacity + 1)
        except RuntimeError as error:
            if "capacity exceeded" not in str(error):
                raise
        else:
            raise RuntimeError("RDMA SSD accepted a region larger than its capacity")
    finally:
        region.close()

    # Only metadata is allocated here. This can reuse the full remote capacity
    # after the smaller region has been returned.
    reused = client.allocate(link.capacity)
    try:
        count = min(37, size)
        end = link.capacity - count
        reused.pwrite(expected[:count], end).result()
        reused.pread(target[:count], end, priority=0).result()
        torch.testing.assert_close(target[:count], expected[:count], atol=0, rtol=0)
        client.flush()
    finally:
        reused.close()
        close_rdma_ssd_client()
    logger.info(
        "RDMA SSD round trip preserved %d bytes, reused capacity, write=%.3f GiB/s read=%.3f GiB/s",
        size, size / _GIB / write_seconds, size / _GIB / read_seconds,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    serve = modes.add_parser("serve", help="Start a storage service for one training rank")
    serve.add_argument("--rendezvous-dir", type=Path, required=True)
    serve.add_argument("--pair", type=int, required=True)
    serve.add_argument("--device", type=int, default=0)
    launch = modes.add_parser("launch", help="Partition visible GPUs and run services plus a training command")
    launch.add_argument("--train-devices", type=_device_ordinals, default="0,1,2,3")
    launch.add_argument("--storage-devices", type=_device_ordinals, default="4,5,6,7")
    launch.add_argument("--rendezvous-base", type=Path, help="Parent directory for temporary metadata")
    for mode in (serve, launch):
        mode.add_argument("--host-bytes", type=int, default=200_000_000_000)
        mode.add_argument("--hbm-bytes", default="auto", help="Bytes of HBM, or auto to leave 2 GiB free")
        mode.add_argument("--chunk-bytes", type=int, default=_DEFAULT_CHUNK)
        mode.add_argument("--write-gib-s", type=float, default=10.0)
        mode.add_argument("--read-gib-s", type=float, default=12.5)
    launch.add_argument("command", nargs=argparse.REMAINDER, help="Training command after --")
    smoke = modes.add_parser("smoke", help="Validate writes, region growth, and reads on the current pair")
    smoke.add_argument("--bytes", type=int, default=36 << 20)
    smoke.add_argument("--require-hbm", action="store_true", help="Require a round trip across both tiers")
    return parser


def _main() -> int:
    parser = _parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.mode == "smoke":
        if args.bytes < 2:
            parser.error("--bytes must be at least 2")
        _smoke(args.bytes, require_hbm=args.require_hbm)
        return 0
    rates = (args.write_gib_s, args.read_gib_s)
    if args.chunk_bytes <= 0 or args.host_bytes < 0 or any(not math.isfinite(r) or r <= 0 for r in rates):
        parser.error("Provide a positive chunk size and finite positive rates, with a nonnegative host capacity")
    if args.hbm_bytes != "auto":
        try:
            hbm_bytes = int(args.hbm_bytes)
        except ValueError:
            parser.error("--hbm-bytes must be a nonnegative integer or auto")
        if hbm_bytes < 0 or hbm_bytes + args.host_bytes <= 0:
            parser.error("Provide nonnegative HBM capacity and positive total capacity")
    if args.mode == "serve":
        _serve(args)
        return 0
    # The wrapper owns both process groups. Signals take the same cleanup path
    # as training, service, or launcher failures.
    def stop(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    return _launch(args, command)


if __name__ == "__main__":
    sys.exit(_main())
