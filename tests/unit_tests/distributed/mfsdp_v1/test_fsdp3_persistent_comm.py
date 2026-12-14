# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test FSDP3 scheduling on real CPU tensors with simulated CUDA submissions."""

import argparse
import ctypes
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.fsdp.src.megatron_fsdp import (
    distributed_data_parallel_config as config,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp import fsdp3_communication as comm
from megatron.core.distributed.fsdp.src.megatron_fsdp import param_and_grad_buffer as pipelines
from megatron.training.arguments import _add_experimental_args


def test_flags():
    parser = _add_experimental_args(argparse.ArgumentParser())
    for args in [
        parser.parse_args([]),
        DistributedDataParallelConfig(),
        config.DistributedDataParallelConfig(),
    ]:
        assert args.fsdp3_persistent_kernel_rs_ag is False
        assert args.fsdp3_launch_comm_first is False
    args = parser.parse_args(["--fsdp3-persistent-kernel-rs-ag", "--fsdp3-launch-comm-first"])
    assert args.fsdp3_persistent_kernel_rs_ag and args.fsdp3_launch_comm_first


def _setup(monkeypatch, *, persistent=True, launch=True, split=False):
    cfg = config.DistributedDataParallelConfig(
        data_parallel_sharding_strategy="optim_grads_params",
        fsdp3_persistent_kernel_rs_ag=persistent,
        fsdp3_launch_comm_first=launch,
    )
    cfg.nccl_ub = True
    cfg.fsdp_manual_registration = True
    cfg.fsdp_double_buffer = True
    cfg.gradient_reduce_div_fusion = True
    pg, compute, stream = object(), Mock(), Mock()
    timeline = []
    stack = [compute]

    @contextmanager
    def use_stream(s):
        stack.append(s)
        try:
            yield
        finally:
            stack.pop()

    factory = Mock(return_value=stream)
    factory.priority_range.return_value = (0, -1)
    monkeypatch.setattr(torch.cuda, "Stream", factory)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stack[-1])
    monkeypatch.setattr(torch.cuda, "stream", use_stream)
    monkeypatch.setattr(torch.cuda.nvtx, "range", lambda name: nullcontext())
    event = Mock()
    monkeypatch.setattr(torch.cuda, "Event", Mock(return_value=event))
    compute.wait_event.side_effect = lambda e: (
        timeline.append("launch") if e is event else pytest.fail()
    )
    params = [torch.nn.Parameter(torch.ones(1)) for _ in range(4)]
    grads = torch.full((4, 1), 3.0)
    unreduced = torch.tensor([[2.0, 6.0]] * 4)
    groups = []
    for i, p in enumerate(params):
        weight = SimpleNamespace(
            bucket_index=SimpleNamespace(size=2),
            cpu_offload=False,
            data_parallel_group=object() if split else pg,
            is_data_distributed=True,
            fetch_bucket=Mock(return_value=SimpleNamespace(data=torch.zeros(2))),
            get_shard_from_local_buffer=Mock(return_value=torch.ones(1)),
        )
        grad = SimpleNamespace(
            bucket_id=i,
            bucket_index=SimpleNamespace(size=2),
            data_parallel_group=pg,
            is_data_distributed=True,
            gradient_scaling_factor=0.5,
            cpu_offload=False,
            fetch_bucket=Mock(return_value=SimpleNamespace(data=unreduced[i])),
            get_shard_from_bucket=lambda b: b.data[:1],
            get_shard_from_local_buffer=Mock(return_value=grads[i]),
            free_bucket_storage=Mock(),
            reset_param_main_grad=Mock(),
        )
        groups.append(
            SimpleNamespace(
                fsdp_unit_id=i,
                params=[p],
                requires_grad=True,
                nvtx_label=f"L{i}",
                main_grad_buffer=grad,
                model_weight_buffer=weight,
                transpose_weight_buffer=None,
                hsdp_comm_gbuf=None,
                is_expert_param=False,
            )
        )
    buf = SimpleNamespace(
        ddp_config=cfg,
        already_registered=True,
        nvme=None,
        main_grad_alloc=None,
        mp_policy=SimpleNamespace(grad_comm_dtype=None),
        copy_scheduler=None,
        dist_index=SimpleNamespace(use_hybrid_fsdp=False, get_reduce_scatter_group=lambda _: None),
        grad_accumulation_events={},
        parameter_groups=groups,
        num_buckets=4,
        double_buf_units=set(range(4)),
        param_to_name={p: f"layer{i}.weight" for i, p in enumerate(params)},
        param_to_param_group={p: i for i, p in enumerate(params)},
        bucket_to_bucket_group={i: [i] for i in range(4)},
    )

    def submit(group, current, started, *, ag=None, rs=None):
        assert current is stream and stack[-1] is stream
        assert started is (event if launch else None)
        if ag is not None:
            ag[1].fill_(5)
        if rs is not None:
            source, output, op = rs
            assert op == torch.distributed.ReduceOp.SUM
            assert source.tolist() == [1.0, 3.0]
            if ag is not None:
                assert output.data_ptr() != source.data_ptr()
                assert group is pg
            output.copy_(source.sum().reshape(1))
        timeline.append("pair" if ag and rs else "rs" if rs else "ag")

    monkeypatch.setattr(
        comm, "_NativeCollectives", Mock(return_value=SimpleNamespace(launch=submit))
    )

    def record():
        assert stack[-1] is stream
        e = Mock()
        e.wait.side_effect = lambda: timeline.append("wait")
        timeline.append(("done", grads[2].item()))
        return e

    stream.record_event.side_effect = record
    reducer = pipelines.GradReducePipeline(buf, rs_stream=Mock())
    gather = pipelines.AllGatherPipeline(buf, ag_stream=Mock())
    return reducer, gather, params, grads, timeline


def _prefetch(gather, params):
    gather.bucket_status[(1, False)] = pipelines.BucketStatus.READY_TO_USE
    gather.all_gather_params(
        [params[1]],
        bwd=True,
        prefetch=True,
        prefetch_order=pipelines.PrefetchOrder.BACKWARD_PASS_ORDER,
        suggested_AG_prefetch_size=2,
    )


@pytest.mark.parametrize("launch", [False, True])
def test_pair_keeps_independent_completion_and_accumulation(monkeypatch, launch):
    reducer, gather, params, grads, log = _setup(monkeypatch, launch=launch)
    reducer.reduce_gradients([params[2]])
    assert not log
    _prefetch(gather, params)
    assert log == ["pair"] + (["launch"] if launch else []) + [("done", 3), ("done", 7)]
    assert gather.bucket_status[(0, False)] == pipelines.BucketStatus.COMMUNICATING
    gather.wait_bucket_ready(0, True)
    assert log[-1] == "wait"
    assert gather.bucket_status[(0, False)] == pipelines.BucketStatus.READY_TO_USE
    reducer.reset()
    assert log.count("pair") == 1 and not reducer.buffer.fsdp3_comm.pending
    assert grads[2].item() == 7


@pytest.mark.parametrize("reason", ["no_prefetch", "demand", "forward", "split", "tail", "evict"])
def test_unpaired_reduction_drains_once(monkeypatch, reason):
    reducer, gather, params, grads, log = _setup(monkeypatch, split=reason == "split")
    reducer.reduce_gradients([params[2]])
    if reason == "no_prefetch":
        gather.bucket_status[(1, False)] = pipelines.BucketStatus.READY_TO_USE
        gather.all_gather_params([params[1]], bwd=True)
    elif reason in ("demand", "forward"):
        gather.all_gather_params([params[1]], bwd=reason == "demand")
    elif reason == "split":
        _prefetch(gather, params)
    elif reason == "evict":
        reducer.wait_for_previous_grad_reduce(0)
    if reason != "tail" and reason != "forward":
        assert grads[2].item() == 7
    reducer.reset()
    assert log.count("rs") == 1 and "pair" not in log
    assert log.count("launch") == log.count("rs") + log.count("ag")
    assert grads[2].item() == 7 and not reducer.buffer.fsdp3_comm.pending


@pytest.mark.parametrize("persistent,registered", [(False, True), (True, False)])
def test_launch_only_or_manual_registration_warmup(monkeypatch, persistent, registered):
    reducer, gather, params, grads, log = _setup(monkeypatch, persistent=persistent)
    reducer.buffer.already_registered = registered
    reducer.reduce_gradients([params[2]])
    _prefetch(gather, params)
    assert log.count("rs") == log.count("ag") == 1
    assert "pair" not in log and log.count("launch") == 2
    assert grads[2].item() == 7
    reducer.reset()


def test_multibucket_hook_accumulates_after_last_communication(monkeypatch):
    reducer, gather, params, grads, log = _setup(monkeypatch)
    reducer.reduce_gradients([params[2], params[3]])
    gather.buffer.fsdp3_comm.gather(gather, [0, 1], set(), bwd=True)
    assert log[:6] == ["pair", "launch", ("done", 3), "pair", "launch", ("done", 3)]
    assert grads.tolist() == [[3], [3], [7], [7]]
    reducer.reset()
    assert log.count("pair") == 2


def test_registration_switch(monkeypatch):
    reducer, gather, _, _, _ = _setup(monkeypatch, launch=False)
    reducer.buffer.already_registered = False
    assert not gather.buffer.fsdp3_comm.active
    reducer.buffer.already_registered = True
    assert gather.buffer.fsdp3_comm.active and gather.buffer.fsdp3_comm.can_fuse


def test_native_buffers_and_events():
    def tensor(addr, count, dtype):
        return SimpleNamespace(
            data_ptr=lambda: addr,
            device="cuda:0",
            dtype=dtype,
            is_contiguous=lambda: True,
            record_stream=Mock(),
            numel=lambda: count,
            element_size=lambda: dtype.itemsize,
        )

    native = object.__new__(comm._NativeCollectives)
    native.ctas = 2
    native.lib = Mock()
    native.lib.ncclPersistentReduceScatterAllGather.return_value = 0
    native.lib.ncclAllGatherConfig.return_value = 0
    native.lib.ncclReduceScatterConfig.return_value = 0
    native._comm = Mock(return_value=17)
    group = SimpleNamespace(size=lambda: 4)
    args = group, SimpleNamespace(device="cuda:0", cuda_stream=50), SimpleNamespace(cuda_event=54)
    ag = tensor(1, 128, torch.uint8), tensor(2, 512, torch.uint8)
    rs = tensor(3, 256, torch.float32), tensor(4, 64, torch.float32), torch.distributed.ReduceOp.SUM
    native.launch(*args, ag=ag, rs=rs)
    native.lib.ncclPersistentReduceScatterAllGather.assert_called_once_with(
        3, 4, 64, 7, 0, 1, 2, 128, 1, 2, 17, 50, 54
    )
    for t in (*ag, *rs[:2]):
        t.record_stream.assert_called_once_with(args[1])
    native.launch(*args, ag=ag)
    native.launch(*args, rs=rs)
    for fn in [native.lib.ncclAllGatherConfig, native.lib.ncclReduceScatterConfig]:
        cfg = ctypes.cast(fn.call_args.args[-1], ctypes.POINTER(comm._CollConfig)).contents
        assert cfg.launchCompletionEvent == 54 and cfg.magic == 0xCAFEBEEF


def test_wrong_nccl_rejected(monkeypatch):
    lib = Mock(
        spec=[
            "ncclGetVersion",
            "ncclGetErrorString",
            "ncclAllGatherConfig",
            "ncclReduceScatterConfig",
        ]
    )

    def version(ptr):
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int))[0] = 23203
        return 0

    lib.ncclGetVersion.side_effect = version
    monkeypatch.setattr(comm, "_loaded_nccl", lambda: lib)
    with pytest.raises(RuntimeError, match="persistent-multimem-ag-rs"):
        comm._NativeCollectives(persistent=True, launch_first=False)
