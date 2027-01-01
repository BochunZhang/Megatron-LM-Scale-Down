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
from megatron.core.distributed.fsdp.src.megatron_fsdp import megatron_fsdp as fsdp
from megatron.core.distributed.fsdp.src.megatron_fsdp import multimem
from megatron.core.distributed.fsdp.src.megatron_fsdp import param_and_grad_buffer as pipelines
from megatron.core.distributed.fsdp.src.megatron_fsdp import sm_placeholder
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
        assert args.fsdp3_strong_sync is False
        assert not args.fsdp3_enable_copy_engine_multimem_allgather
        assert args.fsdp3_enable_copy_engine_multimem_allgather_granularity == 0
    assert parser.parse_args(["--fsdp3-strong-sync"]).fsdp3_strong_sync
    flag = "--fsdp3-enable-copy-engine-multimem-allgather"
    assert parser.parse_args([flag]).fsdp3_enable_copy_engine_multimem_allgather
    parsed = parser.parse_args([flag, flag + "-granularity", "32MiB"])
    assert parsed.fsdp3_enable_copy_engine_multimem_allgather_granularity == 32 << 20
    with pytest.raises(SystemExit):
        parser.parse_args([flag, flag + "-granularity", "0"])
    args = parser.parse_args(["--fsdp3-persistent-kernel-rs-ag", "--fsdp3-launch-comm-first"])
    assert args.fsdp3_persistent_kernel_rs_ag and args.fsdp3_launch_comm_first


@pytest.mark.parametrize("has_experts", [False, True])
def test_avg_buffer_initialization_without_unneeded_expert_group(monkeypatch, has_experts):
    module = torch.nn.Linear(2, 2)
    if has_experts:
        module.weight.allreduce = False
    model = Mock(
        module=module,
        calculate_per_token_loss=False,
        cpu_offload_weight=False,
        cpu_offload_grad=False,
        data_parallel_sharding_strategy="optim_grads_params",
        fsdp_unit_modules=[torch.nn.Linear],
        bucket_size=None,
        ddp_config=config.DistributedDataParallelConfig(average_in_collective=True),
    )
    expert_dp = SimpleNamespace(size=lambda: 2) if has_experts else None
    dense_dp = SimpleNamespace(size=lambda: 4)
    model.dist_index.get_dp_group.side_effect = lambda is_expert_parallel=False: (
        expert_dp if is_expert_parallel else dense_dp
    )
    buffer = Mock()
    monkeypatch.setattr(fsdp, "ParamAndGradBuffer", buffer)
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(fsdp, "GradReducePipeline", Mock())
    monkeypatch.setattr(fsdp, "AllGatherPipeline", Mock())
    monkeypatch.setattr(fsdp, "override_sharded_param_methods_with_safety_checks", Mock())
    fsdp.MegatronFSDP._init_fsdp_param_and_grad_buffer(
        model, has_expert_parameters=fsdp.MegatronFSDP._check_module_parameter_types(model)
    )
    assert buffer.call_args.kwargs["gradient_scaling_factor"] == 1.0
    assert buffer.call_args.kwargs["expert_gradient_scaling_factor"] == (
        0.5 if has_experts else None
    )
    if not has_experts:
        model.dist_index.get_dp_group.assert_not_called()


def _setup(monkeypatch, *, persistent=True, launch=True, split=False, average=False, no_overlap=False):
    cfg = config.DistributedDataParallelConfig(
        data_parallel_sharding_strategy="optim_grads_params",
        fsdp3_persistent_kernel_rs_ag=persistent,
        fsdp3_launch_comm_first=launch,
        fsdp3_no_overlap=no_overlap,
        average_in_collective=average,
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

    accum = Mock()
    compute.wait_stream.side_effect = lambda s: timeline.append(
        "join-comm" if s is stream else "join-add" if s is accum else pytest.fail()
    )
    factory = Mock(side_effect=[stream, accum])
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, s: None)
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
            output.copy_(source.sum().reshape(1))
        timeline.append("rs" if rs else "ag")

    def enqueue(group, current, started, tasks, *, bwd=False):
        assert current is stream and stack[-1] is stream and started is event
        timeline.append("start")
        for task in tasks:
            if task.op is not None:
                assert group is pg and task.send.data_ptr() != task.recv.data_ptr()
                if average:
                    assert task.op == torch.distributed.ReduceOp.AVG
                    assert task.send.tolist() == [2.0, 6.0]
                    task.recv.copy_(task.send.mean().reshape(1))
                else:
                    assert task.op == torch.distributed.ReduceOp.SUM
                    assert task.send.tolist() == [1.0, 3.0]
                    task.recv.copy_(task.send.sum().reshape(1))
                timeline.append("rs")
            else:
                task.recv.fill_(5)
                timeline.append("ag")
        timeline.append("stop")
        queue = Mock()
        queue.finished.wait.side_effect = lambda: timeline.append("wait")

        def wait(ticket, waiter):
            assert waiter is accum and stack[-1] is accum
            assert tasks[ticket - 1].op is not None
            timeline.append(("ticket", ticket))

        queue.wait.side_effect = wait
        return queue

    def standard(group, current, task):
        assert current is stream and stack[-1] is stream
        if task.op is None:
            task.recv.fill_(9)
            timeline.append("standard-ag")
        else:
            assert task.send.data_ptr() != task.recv.data_ptr()
            expected = torch.distributed.ReduceOp.AVG if average else torch.distributed.ReduceOp.SUM
            assert task.op == expected
            task.recv.copy_((task.send.mean() if average else task.send.sum()).reshape(1))
            timeline.append("standard-rs")

    native = SimpleNamespace(launch=submit, enqueue=enqueue, launch_standard=standard, ce_ag=False)
    monkeypatch.setattr(comm, "_NativeCollectives", Mock(return_value=native))

    def record():
        assert stack[-1] in (stream, accum)
        e = Mock()
        e.wait.side_effect = lambda: timeline.append("wait")
        timeline.append(("add" if stack[-1] is accum else "done", grads[2].item()))
        return e

    stream.record_event.side_effect = accum.record_event.side_effect = record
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
@pytest.mark.parametrize("average", [False, True])
def test_queue_keeps_independent_completion_and_accumulation(monkeypatch, launch, average):
    reducer, gather, params, grads, log = _setup(monkeypatch, launch=launch, average=average)
    reducer.reduce_gradients([params[2]])
    assert not log
    _prefetch(gather, params)
    assert log == ["start", "rs", "ag", "stop"] + (["launch"] if launch else []) + [
        ("ticket", 1),
        ("add", 7),
    ]
    assert gather.bucket_status[(0, False)] == pipelines.BucketStatus.COMMUNICATING
    gather.wait_bucket_ready(0, True)
    assert log[-1] == "wait"
    assert gather.bucket_status[(0, False)] == pipelines.BucketStatus.READY_TO_USE
    reducer.reset()
    assert log.count("start") == 1 and not reducer.buffer.fsdp3_comm.pending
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
    assert log.count("rs") == log.count(("ticket", 1)) == log.count("launch") == 1
    assert log.count("start") == log.count("stop") == (2 if reason == "split" else 1)
    assert grads[2].item() == 7 and not reducer.buffer.fsdp3_comm.pending


@pytest.mark.parametrize("persistent,registered", [(False, True), (True, False)])
def test_launch_only_or_manual_registration_warmup(monkeypatch, persistent, registered):
    reducer, gather, params, grads, log = _setup(monkeypatch, persistent=persistent)
    reducer.buffer.already_registered = registered
    reducer.reduce_gradients([params[2]])
    _prefetch(gather, params)
    assert log.count("rs") == log.count("ag") == 1
    assert "start" not in log and log.count("launch") == 2
    assert grads[2].item() == 7
    reducer.reset()


def test_mixed_session_waits_only_for_rs_tickets(monkeypatch):
    reducer, gather, params, grads, log = _setup(monkeypatch)
    reducer.reduce_gradients([params[2], params[3]])
    scheduler = gather.buffer.fsdp3_comm
    scheduler.gather(gather, [0, 1], set(), bwd=True)
    assert log == [
        "start",
        "rs",
        "rs",
        "ag",
        "ag",
        "stop",
        "launch",
        ("ticket", 1),
        ("add", 7),
        ("ticket", 2),
        ("add", 7),
    ]
    assert grads.tolist() == [[3], [3], [7], [7]]
    for i in (0, 1):
        gather.wait_bucket_ready(i, True)
    assert log[-2:] == ["wait", "wait"]
    reducer.reset()
    assert log.count("wait") == 4


@pytest.mark.parametrize("bwd", [False, True])
def test_ag_only_hook_starts_one_grid(monkeypatch, bwd):
    _, gather, _, _, log = _setup(monkeypatch)
    scheduler = gather.buffer.fsdp3_comm
    buckets = [2, 1, 0] if bwd else [1, 2, 3]
    scheduler.gather(gather, buckets[:2], {buckets[0]}, bwd=bwd)
    scheduler.gather(gather, buckets[2:], set(), bwd=bwd)
    assert log == ["start", "ag", "ag", "stop", "launch", "start", "ag", "stop", "launch"]
    for i in buckets:
        gather.wait_bucket_ready(i, bwd)
    assert log[-3:] == ["wait"] * 3


@pytest.mark.parametrize("bwd,first,second", [(False, 0, 1), (True, 3, 2)])
@pytest.mark.parametrize("launch", [False, True])
def test_entry_demand_separate_from_prefetch(monkeypatch, bwd, first, second, launch):
    """The same hook can request one layer and prefetch a different layer."""
    _, gather, params, _, log = _setup(monkeypatch, launch=launch)
    order = pipelines.PrefetchOrder
    gather.all_gather_params(
        [params[first]],
        bwd=bwd,
        prefetch=True,
        suggested_AG_prefetch_size=2,
        prefetch_order=order.BACKWARD_PASS_ORDER if bwd else order.FORWARD_PASS_ORDER,
    )
    assert log == ["standard-ag", ("done", 3), "start", "ag", "stop"] + (["launch"] if launch else [])
    events = gather.param_gather_event_map
    assert events[gather.get_bucket_key(first, bwd)][0] is not events[gather.get_bucket_key(second, bwd)][0]
    for index in (first, second):
        gather.wait_bucket_ready(index, bwd)
    assert log[-2:] == ["wait", "wait"]


@pytest.mark.parametrize("strategy", ["optim_grads_params", "optim_grads"])
@pytest.mark.parametrize("average", [False, True])
def test_standard_tail_keeps_previous_reduction_paced(monkeypatch, strategy, average):
    reducer, gather, params, grads, log = _setup(monkeypatch, average=average)
    cfg = reducer.buffer.ddp_config
    cfg.data_parallel_sharding_strategy = strategy
    cfg.fsdp3_strong_sync = True
    reducer.reduce_gradients([params[1]])
    if strategy == "optim_grads":
        reducer.buffer.fsdp3_comm.flush()
    else:
        gather.all_gather_params([params[0]], bwd=True)
    assert log.count("start") == 1 and "standard-rs" not in log
    reducer.reduce_gradients([params[0]])
    assert log.count("standard-rs") == 1
    assert not reducer.buffer.fsdp3_comm.pending
    assert grads[0].item() == grads[1].item() == 7
    reducer.reset()
    assert log.count("standard-rs") == 1 and not reducer.grad_reduce_queue


@pytest.mark.parametrize("bwd,bucket", [(False, 0), (True, 3)])
def test_prefetched_entry_does_not_reserve_a_plan(monkeypatch, bwd, bucket):
    _, gather, _, _, log = _setup(monkeypatch, no_overlap=True)
    gather.buffer.fsdp3_comm.gather(gather, [bucket], set(), bwd=bwd)
    gather.wait_bucket_ready(bucket, bwd)
    assert log == ["standard-ag", ("done", 3), "join-comm", "wait"]


def test_non_unit_drain_resets_each_microbatch(monkeypatch):
    reducer, _, params, grads, log = _setup(monkeypatch, average=True)
    reducer.buffer.parameter_groups[3].fsdp_unit_id = None
    for microbatch in range(2):
        log.clear()
        reducer.reduce_gradients([params[3]])
        assert "rs" in log and "standard-rs" not in log
        reducer.wait_for_previous_grad_reduce(0)
        reducer.reduce_gradients([params[0]])
        reducer.reduce_gradients([params[3]])
        reducer.reset()
        assert log.count("standard-rs") == 2
        assert grads[0].item() == 3 + (microbatch + 1) * 4


def test_edge_only_graph_uses_no_tunable_storage(monkeypatch):
    """A one-layer graph must join its NCCL stream even without any persistent batches."""
    from megatron.core import full_cuda_graph as cg

    native = object.__new__(comm._NativeCollectives)
    native.lib, native._comm = Mock(), Mock(return_value=17)
    native.lib.ncclAllGather.return_value = native.lib.ncclReduceScatter.return_value = 0
    native.plan_entry_size = 128
    storage = cg._GraphPlanStorage()
    monkeypatch.setattr(cg.FullCudaGraphWrapper, "active_plan_storage", storage)
    stream = Mock(cuda_stream=42)
    for op in (None, torch.distributed.ReduceOp.AVG):
        task = Mock(op=op)
        task.descriptor.return_value = SimpleNamespace(send=1, recv=2, count=64, dtype=9, op=4)
        native.launch_standard(Mock(), stream, task)
    assert storage.used == 0 and storage.streams == {stream}
    native.lib.ncclAllGather.assert_called_once_with(1, 2, 64, 9, 17, 42)
    native.lib.ncclReduceScatter.assert_called_once_with(1, 2, 64, 9, 4, 17, 42)
    native.lib.ncclMultimemPlanRecord.assert_not_called()
    native.lib.ncclMultimemStartEx.assert_not_called()


def test_registration_switch(monkeypatch):
    reducer, gather, _, _, _ = _setup(monkeypatch, launch=False)
    reducer.buffer.already_registered = False
    assert not gather.buffer.fsdp3_comm.active
    reducer.buffer.already_registered = True
    assert gather.buffer.fsdp3_comm.active and gather.buffer.fsdp3_comm.can_fuse


@pytest.mark.parametrize(
    "capability,override,expected",
    [
        ((9, 0), None, [4, 2]),
        ((10, 0), None, [6, 2]),
        ((10, 0), 4, [4, 4]),
        ((9, 0), 1, [1, 1]),
    ],
)
def test_queue_ctas_follow_communicator(monkeypatch, capability, override, expected):
    native = object.__new__(comm._NativeCollectives)
    native.lib, native.ctas, native._comm = Mock(), override, Mock(return_value=17)
    stream = SimpleNamespace(device="cuda:0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    factory = Mock()
    monkeypatch.setattr(comm, "MultimemQueue", factory)
    for size in (4, 8):
        group = Mock()
        group.size.return_value = size
        native.enqueue(group, stream, Mock(), [Mock()])
    assert [call.args[1] for call in factory.call_args_list] == expected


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
    native.lib.ncclAllGatherConfig.return_value = 0
    native.lib.ncclReduceScatterConfig.return_value = 0
    native._comm = Mock(return_value=17)
    group = SimpleNamespace(size=lambda: 4)
    args = group, SimpleNamespace(device="cuda:0", cuda_stream=50), SimpleNamespace(cuda_event=54)
    ag = tensor(1, 128, torch.uint8), tensor(2, 512, torch.uint8)
    rs = tensor(3, 256, torch.float32), tensor(4, 64, torch.float32), torch.distributed.ReduceOp.SUM
    with pytest.raises(ValueError, match="standalone"):
        native.launch(*args, ag=ag, rs=rs)
    for send, recv, op, expected in (
        (*ag, None, (128, 1, 0, 0)),
        (*rs, (64, 7, 0, 1)),
        (
            tensor(9, 256, torch.bfloat16),
            tensor(10, 64, torch.bfloat16),
            torch.distributed.ReduceOp.AVG,
            (64, 9, 4, 1),
        ),
        (tensor(5, 128, torch.bfloat16), tensor(6, 512, torch.bfloat16), None, (128, 9, 0, 0)),
        (
            tensor(7, 256, torch.float16),
            tensor(8, 64, torch.float16),
            torch.distributed.ReduceOp.MAX,
            (64, 6, 2, 1),
        ),
    ):
        desc = multimem.MultimemTask(send, recv, op, "test").descriptor(group, args[1])
        assert (desc.count, desc.dtype, desc.op, desc.kind) == expected
        for buf in (send, recv):
            buf.record_stream.assert_called_once_with(args[1])
    native.lib.ncclAllGather.return_value = native.lib.ncclReduceScatter.return_value = 0
    native.options = multimem.MultimemOptions(overlap=True, ag_cycles=7168, rs_cycles=5120, qos=True)
    native.launch_standard(*args[:2], multimem.MultimemTask(*ag, None, "entry"))
    native.launch_standard(*args[:2], multimem.MultimemTask(*rs, "tail"))
    native.lib.ncclAllGather.assert_called_once_with(1, 2, 128, 1, 17, 50)
    native.lib.ncclReduceScatter.assert_called_once_with(3, 4, 64, 7, 0, 17, 50)
    native.lib.ncclAllGatherConfig.assert_not_called()
    native.lib.ncclReduceScatterConfig.assert_not_called()
    native.launch(*args, ag=ag)
    native.launch(*args, rs=rs)
    native.ce_multicast = native.ce_ag = True
    native.lib.ncclMultimemCeAllGather.return_value = 0
    for size in (0, 32 << 20):
        native.ce_bytes = size
        native.launch(group, args[1], None, ag=ag)
        native.lib.ncclMultimemCeAllGather.assert_called_with(1, 2, 128, size, 17, 50)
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


@pytest.mark.parametrize("fail", ["preflight", "submit", None])
def test_queue_closes_only_after_successful_start(monkeypatch, fail):
    lib, stream, event = Mock(), Mock(), Mock()
    lib.ncclMultimemQueueSize.return_value = 1024
    lib.ncclMultimemCheck.return_value = int(fail == "preflight")
    lib.ncclMultimemStart.return_value = lib.ncclMultimemStop.return_value = 0
    task = Mock()
    task.descriptor.return_value = multimem._Descriptor()
    monkeypatch.setattr(multimem, "_inflight", [])
    monkeypatch.setattr(torch, "empty", Mock(return_value=Mock(data_ptr=lambda: 4096)))
    queue = multimem.MultimemQueue(lib, 2, 2, stream.device)

    def submit(ptr, desc, ticket):
        assert ptr == 4096
        ticket._obj.value += 1
        return int(fail == "submit")

    lib.ncclMultimemSubmit.side_effect = submit
    with pytest.raises(RuntimeError) if fail else nullcontext():
        queue.launch(1, object(), stream, event, [task, task])
    assert (
        lib.ncclMultimemStart.call_count
        == lib.ncclMultimemStop.call_count
        == int(fail != "preflight")
    )
    assert len(multimem._inflight) == int(fail != "preflight")
    if not fail:
        assert lib.ncclMultimemSubmit.call_count == 2
        assert [call[0] for call in lib.method_calls][-4:] == [
            "ncclMultimemStart",
            "ncclMultimemSubmit",
            "ncclMultimemSubmit",
            "ncclMultimemStop",
        ]


def test_trace_retains_storage_and_records_device_function_names(monkeypatch, tmp_path):
    lib, stream, started = Mock(), Mock(), Mock()
    lib.ncclMultimemQueueSize.return_value = 1024
    lib.ncclMultimemStart.return_value = lib.ncclMultimemCheck.return_value = 0
    lib.ncclMultimemStop.return_value = 0
    monkeypatch.setattr(multimem, "_inflight", [])
    monkeypatch.setattr(multimem, "_capture", None)
    monkeypatch.setattr(torch, "empty", Mock(return_value=Mock(data_ptr=lambda: 4096)))
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(uuid="GPU-abc")
    )
    queue = multimem.MultimemQueue(lib, 2, 2, stream.device)
    rs, ag = Mock(label="L7"), Mock(label="L5")
    rs.descriptor.return_value = multimem._Descriptor(1, 2, 100, 9, 0, 1)
    ag.descriptor.return_value = multimem._Descriptor(3, 4, 100, 1, 0, 0)

    def submit(ptr, desc, ticket):
        ticket._obj.value += 1
        return 0

    def trace(ptr, ticket, cta, row):
        assert ptr == 4096 and queue.finished.synchronize.called
        row._obj.start = ticket * 100 + cta
        row._obj.end = ticket * 100 + cta + 10
        row._obj.ticket = ticket
        row._obj.sm = 10 + cta
        return 0

    lib.ncclMultimemSubmit.side_effect = submit
    lib.ncclMultimemTrace.side_effect = trace
    multimem.start_multimem_trace()
    queue.launch(1, object(), stream, started, [rs, ag])
    add_done = Mock()
    queue.retain_until(add_done)
    assert multimem._inflight[0][1] == [queue.finished, add_done]
    multimem.stop_multimem_trace(str(tmp_path))
    rows = (tmp_path / "rank-0.csv").read_text().splitlines()
    assert len(rows) == 5
    assert rows[1] == "abc,0,0,0,1,10,ncclSymkRun_ReduceScatter_LDMC,9,0,100,110,L7"
    assert rows[4] == "abc,0,0,1,2,11,ncclSymkRun_AllGather_STMC,1,0,201,211,L5"
    assert multimem._capture is None


@pytest.mark.parametrize(
    "ag_pause,rs_pause,qos", [(0, 0, False), (32, 64, False), (0, 0, True), (128, 0, True)]
)
@pytest.mark.parametrize("layout", [(), (6, 10)])
def test_dual_grid_submission(monkeypatch, ag_pause, rs_pause, qos, layout):

    lib, stream, event = Mock(), Mock(), Mock()
    lib.ncclMultimemQueueSize.return_value = 2048
    lib.ncclMultimemCheck.return_value = lib.ncclMultimemStartEx.return_value = 0
    lib.ncclMultimemStop.return_value = 0
    monkeypatch.setattr(multimem, "_inflight", multimem.deque())
    monkeypatch.setattr(torch, "empty", Mock(return_value=Mock(data_ptr=lambda: 4096)))
    options = multimem.MultimemOptions(
        True, qos, ag_pause, rs_pause, *layout
    )
    queue = multimem.MultimemQueue(lib, 4, 3, stream.device, options=options)
    tasks = []
    for i, kind in enumerate([1, 1, 0]):
        task = Mock()
        task.descriptor.return_value = multimem._Descriptor(1, 2, 64, 9, 0, kind)
        for j, buf in enumerate((task.send, task.recv)):
            buf.data_ptr.return_value = 1024 * (2 * i + j + 1)
            buf.numel.return_value = 64
            buf.element_size.return_value = 2
        tasks.append(task)

    def publish(ptr, desc, ticket):
        ticket._obj.value += 1
        return 0

    lib.ncclMultimemSubmit.side_effect = publish
    start = lib.ncclMultimemStartWarp if layout else lib.ncclMultimemStartEx
    start.return_value = 0
    queue.launch(1, object(), stream, event, tasks)
    assert start.call_args.args[7:] == (2, ag_pause, rs_pause, 3 if qos else 0, *layout)
    lib.ncclMultimemStart.assert_not_called()
    assert queue.rs_prefix == 2
    tasks[2].recv = tasks[0].send
    with pytest.raises(ValueError, match="buffers"):
        multimem.MultimemQueue(lib, 4, 3, stream.device, options=options).launch(
            1, object(), stream, event, tasks
        )
    assert start.call_count == 1


@pytest.mark.parametrize("overlap,expected", [(True, 0), (False, 16384)])
def test_ag_only_pause_matches_fifo_and_graph(monkeypatch, overlap, expected):
    lib, stream, event = Mock(), Mock(), Mock()
    lib.ncclMultimemQueueSize.return_value = 2048
    lib.ncclMultimemCheck.return_value = lib.ncclMultimemStartEx.return_value = 0
    lib.ncclMultimemStop.return_value = lib.ncclMultimemPlanRecord.return_value = 0
    monkeypatch.setattr(multimem, "_inflight", multimem.deque())
    monkeypatch.setattr(torch, "empty", Mock(return_value=Mock(data_ptr=lambda: 4096)))
    options = multimem.MultimemOptions(overlap=overlap, ag_cycles=16384, rs_cycles=32)
    task = Mock()
    task.descriptor.return_value = multimem._Descriptor(1, 2, 64, 9, 0, 0)

    def publish(ptr, desc, ticket):
        ticket._obj.value += 1
        return 0

    lib.ncclMultimemSubmit.side_effect = publish
    queue = multimem.MultimemQueue(lib, 4, 1, stream.device, options=options)
    queue.launch(1, object(), stream, event, [task])
    assert lib.ncclMultimemStartEx.call_args.args[-4:] == (0, expected, 32, 0)
    multimem.MultimemGraphBatch(lib, 4, options, set(), (1, 2, 128), stream, [task], object(), 1)
    assert lib.ncclMultimemPlanRecord.call_args.args[4][0].pause_cycles == expected


def test_qos_requires_supported_nccl_and_balanced_references(monkeypatch):
    with pytest.raises(RuntimeError, match="ncclMultimemQosAddress"):
        multimem.enable_tp_qos(object())
    with pytest.raises(ValueError, match="32-bit"):
        multimem.MultimemOptions(ag_cycles=2**32)
    monkeypatch.setattr(multimem, "_qos_address", 1)
    driver = Mock()

    def read(values, address, size):
        values[0] = values[1] = 1
        return 0

    driver.cuMemcpyDtoH_v2.side_effect = read
    monkeypatch.setattr(multimem.ct, "CDLL", lambda _: driver)
    with pytest.raises(RuntimeError, match="Unbalanced"):
        multimem._read_qos()


@pytest.mark.parametrize("ag,rs", [(0, 16), (5, 7), (8, 7), (-1, 17), (16, 0)])
def test_invalid_warp_layout(ag, rs):
    with pytest.raises(ValueError, match="warps"):
        multimem.MultimemOptions(overlap=True, ag_warps=ag, rs_warps=rs)


@pytest.mark.parametrize("layout", [(), (8, 8), (6, 6), (4, 4)])
@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("bwd", [False, True])
def test_graph_plan_uses_captured_addresses_and_joins_streams(monkeypatch, layout, first, bwd):
    from megatron.core.full_cuda_graph import FullCudaGraphWrapper, _GraphPlanStorage

    lib = Mock()
    lib.ncclMultimemPlanEntrySize.return_value = 128
    lib.ncclMultimemPlanRecord.return_value = 0
    native = comm._NativeCollectives.__new__(comm._NativeCollectives)
    native.lib = lib
    native.ctas = 2
    native.options = multimem.MultimemOptions(True, True, 16, 32, *layout)
    native.backward_options = multimem.MultimemOptions(True, True, 5120, 32, *layout)
    record = lib.ncclMultimemPlanRecordWarp if layout else lib.ncclMultimemPlanRecord
    native.graph_launch_first = first
    if first:
        record = lib.ncclMultimemPlanRecordFirst
    record.return_value = 0
    assert native.options.warp_layout(0) == ()
    native.plan_entry_size = multimem.bind_multimem_plan(lib, launch_first=first)
    native._comm = Mock(return_value=123)
    stream, accumulation, root = Mock(), Mock(), Mock()
    stream.cuda_stream = 77
    warmup = _GraphPlanStorage()
    assert warmup.reserve(256, stream) is None
    graph = SimpleNamespace()
    host, device = torch.zeros(256, dtype=torch.uint8), torch.zeros(256, dtype=torch.uint8)
    monkeypatch.setattr(torch, "empty", Mock(side_effect=[host, device]))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: root)
    storage = _GraphPlanStorage(graph, warmup.used)
    monkeypatch.setattr(FullCudaGraphWrapper, "active_plan_storage", storage)
    tasks = []
    for i, kind in enumerate((1, 0)):
        task = Mock()
        for j, tensor in enumerate((task.send, task.recv)):
            tensor.data_ptr.return_value = 4096 * (2 * i + j + 1)
            tensor.numel.return_value = 64
            tensor.element_size.return_value = 2
        task.descriptor.return_value = multimem._Descriptor(
            task.send.data_ptr(), task.recv.data_ptr(), 64, 9, 0, kind
        )
        tasks.append(task)
    batch = native.enqueue(object(), stream, SimpleNamespace(cuda_event=91), tasks, bwd=bwd)
    args = record.call_args.args
    assert args[:4] == (123, None, 2, 1)
    suffix = (*(layout or (0, 0)), 91) if first else layout
    assert args[5:] == (2, host.data_ptr(), device.data_ptr(), 256, 77, *suffix)
    assert [(t.task.recv, t.pause_cycles, t.qos) for t in args[4]] == [
        (8192, 32, 1),
        (16384, 5120 if bwd else 16, 1),
    ]
    lib.ncclMultimemStartEx.assert_not_called()
    batch.wait(1, accumulation)
    accumulation.wait_event.assert_called_once_with(batch.finished)
    storage.join()
    assert {call.args[0] for call in root.wait_stream.call_args_list} == {stream, accumulation}
    host.fill_(42)
    storage.upload()
    assert graph._fsdp_plan_storage is device
    assert torch.equal(device, host)
    with pytest.raises(RuntimeError, match="exceeds warmup"):
        storage.reserve(1, stream)


def test_graph_plan_requires_new_abi():
    with pytest.raises(RuntimeError, match="Plan library"):
        multimem.bind_multimem_plan(Mock(spec=["ncclMultimemStart"]))


def test_full_iteration_uploads_once_before_first_replay(monkeypatch):
    from megatron.core import full_cuda_graph as cg

    wrapper = cg.FullCudaGraphWrapper
    monkeypatch.setattr(wrapper, "cuda_graph", {"training": None})
    monkeypatch.setattr(wrapper, "curr_iteration", {"training": 0})
    monkeypatch.setattr(wrapper, "result", {"training": None})
    monkeypatch.setattr(cg, "StaticBufferLoader", Mock())
    monkeypatch.setattr(cg, "get_all_rng_states", lambda: {})
    monkeypatch.setattr(cg, "get_shared_capture_stream", Mock())
    monkeypatch.setattr(cg, "get_graph_pool", Mock())
    monkeypatch.setattr(torch.distributed, "barrier", Mock())
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(torch.cuda, "graph", lambda *args, **kwargs: nullcontext())
    graph = Mock()
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda: graph)
    host, device = torch.zeros(128, dtype=torch.uint8), torch.zeros(128, dtype=torch.uint8)
    monkeypatch.setattr(torch, "empty", Mock(side_effect=[host, device]))
    calls = []

    def step(**kwargs):
        storage = wrapper.active_plan_storage
        addresses = storage.reserve(128, 1)
        if addresses is None:
            calls.append("warmup")
        else:
            calls.append("capture")
            host.fill_(17)

    def replay():
        assert device[0].item() == 17
        host.zero_()
        calls.append("replay")

    graph.replay.side_effect = replay
    run = wrapper(step, cuda_graph_warmup_steps=1)
    for _ in range(3):
        run(model=object(), data_iterator=None, num_microbatches=1, seq_length=32, forward_only=False)
    assert calls == ["warmup", "capture", "replay", "replay"]
    assert wrapper.active_plan_storage is None


def test_six_ctas_for_serial_and_split_multimem(monkeypatch):
    lib = Mock()

    def version(ptr):
        ptr._obj.value = 23203
        return 0

    lib.ncclGetVersion.side_effect = version
    monkeypatch.setattr(comm, "_loaded_nccl", lambda: lib)
    monkeypatch.delenv("NCCL_SYM_CTAS", raising=False)
    monkeypatch.setenv("MCORE_FSDP_PERSISTENT_CTAS", "4")
    assert comm._NativeCollectives(persistent=True, launch_first=False).ctas == 4
    assert "NCCL_SYM_CTAS" not in comm.os.environ
    monkeypatch.delenv("MCORE_FSDP_PERSISTENT_CTAS")
    monkeypatch.setenv("NCCL_SYM_CTAS", "6")
    assert comm._NativeCollectives(persistent=True, launch_first=False).ctas == 6
    assert comm._NativeCollectives(persistent=True, launch_first=False, overlap=True).ctas == 6
    monkeypatch.setenv("NCCL_SYM_CTAS", "8")
    with pytest.raises(ValueError, match="six CTAs per direction"):
        comm._NativeCollectives(persistent=True, launch_first=False, overlap=True)


def test_ce_proxy_auto_selects_hopper_only(tmp_path, monkeypatch):
    monkeypatch.delenv("FSDP3_CE_BACKEND", raising=False)
    monkeypatch.delenv("FSDP3_CE_PROXY_DIR", raising=False)
    lib = SimpleNamespace(_name=str(tmp_path / "lib/libnccl.so.2"))
    assert comm._ce_proxy_directory(lib, (10, 0)) is None
    with pytest.raises(RuntimeError, match="Missing persistent CE"):
        comm._ce_proxy_directory(lib, (9, 0))
    directory = tmp_path / "ce-proxy"
    directory.mkdir()
    (directory / "libnccl_ce_proxy.so").touch()
    (directory / "nccl-ce-worker").touch(mode=0o755)
    assert comm._ce_proxy_directory(lib, (9, 0)) == directory.resolve()
    monkeypatch.setenv("FSDP3_CE_BACKEND", "direct")
    assert comm._ce_proxy_directory(lib, (9, 0)) is None


def test_ce_proxy_receive_slot_reuse_during_capture(monkeypatch):
    proxy = comm._CeProxy.__new__(comm._CeProxy)
    buf = torch.empty(128, dtype=torch.bfloat16)
    proxy.slots = {("weights", buf.dtype): buf}
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    view = proxy.get_tensor([64], buf.dtype, "weights")
    assert view.data_ptr() == buf.data_ptr() and view.numel() == 64
    with pytest.raises(RuntimeError, match="warmed up"):
        proxy.get_tensor([129], buf.dtype, "weights")


@pytest.mark.parametrize("kind", ["mixed", "ag", "rs"])
def test_no_overlap_joins_before_compute(monkeypatch, kind):
    reducer, gather, params, grads, log = _setup(monkeypatch, launch=False, no_overlap=True)
    native = reducer.buffer.fsdp3_comm
    compute = torch.cuda.current_stream()
    native.stream.wait_stream.side_effect = (
        lambda s: log.append("fork") if s is compute else pytest.fail()
    )
    if kind != "ag":
        reducer.reduce_gradients([params[2]])
    log.clear()
    if kind == "rs":
        native.flush()
    else:
        _prefetch(gather, params)
    assert log[0] == "fork"
    assert log.count("stop") == 1
    if kind == "ag":
        assert log[-2:] == ["stop", "join-comm"]
        assert "join-add" not in log
    else:
        assert log[-3:] == [("add", 7), "join-comm", "join-add"]
        assert grads[2].item() == 7
    reducer.reset()
    assert log.count("start") == 1


def test_no_overlap_rejects_incompatible_modes(monkeypatch):
    with pytest.raises(ValueError, match="requires persistent FSDP3"):
        _setup(monkeypatch, persistent=False, launch=False, no_overlap=True)
    _setup(monkeypatch, launch=True, no_overlap=True)


def test_local_gradient_shard_without_rs(monkeypatch):
    reducer, gather, params, grads, log = _setup(monkeypatch)
    reducer.buffer.ddp_config.fsdp_all_gather_only = True
    reducer.reduce_gradients([params[2]])
    assert grads[2].item() == 5
    assert not reducer.buffer.fsdp3_comm.pending and "start" not in log
    _prefetch(gather, params)
    assert "start" in log


@pytest.mark.parametrize("ag", [2, 3, 4])
def test_eight_warp_layout(ag):
    opts = multimem.MultimemOptions(overlap=True, ag_warps=ag, rs_warps=8 - ag)
    assert opts.warp_layout(1) == (ag, 8 - ag)
    assert not opts.warp_layout(0)


@pytest.mark.parametrize("enabled,no_overlap", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("strategy", ["optim_grads", "optim_grads_params"])
def test_strong_sync_layer_hooks(monkeypatch, enabled, no_overlap, capture, strategy):
    """Exercise real layer hooks with simulated CUDA events and NCCL completion."""
    root = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)).requires_grad_(False)
    reserve = no_overlap and strategy == "optim_grads_params"
    factory = Mock()
    monkeypatch.setattr(sm_placeholder, "SMPlaceholder", factory)
    cfg = config.DistributedDataParallelConfig(
        fsdp3_placeholder_sms=int(reserve),
        fsdp3_strong_sync=enabled,
        fsdp3_no_overlap=no_overlap,
        keep_fp8_transpose_cache=True,
        megatron_fsdp_cuda_graph_mode=capture,
    )
    model = Mock(
        module=root,
        device="cpu",
        fsdp_unit_modules=[torch.nn.Linear],
        ddp_config=cfg,
        data_parallel_sharding_strategy=strategy, cpu_offload_weight=False,
        enable_fine_grained_param_gather_hook=False,
        enable_fine_grained_param_gather_backward_hook=False,
        _release_unit_params_after_use=reserve,
        forward_hooks={},
        forward_pre_hooks={},
        backward_pre_hooks={},
        grad_acc_hooks={},
        microbatch_count=0,
    )
    model.named_modules.return_value = []
    model.param_and_grad_buffer.parameter_groups = []
    model.all_gather_pipeline.num_buckets = 0
    model.param_and_grad_buffer.param_to_param_group = dict(zip(root.parameters(), range(4)))
    group = model.dist_index.get_dp_group.return_value
    group.size.return_value = 4
    events = []
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    model.dist_index.use_hybrid_fsdp = False
    compute = Mock()
    native = model.param_and_grad_buffer.fsdp3_comm
    native.flush.side_effect = lambda: events.append("flush-rs")
    streams = [
        model.side_stream_for_param_gather,
        model.side_stream_for_buffer_copy_and_grad_accum,
        native.stream,
        native.accumulation_stream,
    ]
    for stream in streams:
        stream.wait_stream.side_effect = lambda source: events.append(("fork", source))
    compute.wait_stream.side_effect = lambda source: events.append(("join", source))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: compute)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capture)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: pytest.fail("host sync"))
    monkeypatch.setattr(torch.distributed, "barrier", lambda **kwargs: pytest.fail("host barrier"))
    tokens = []

    def all_reduce(token, *, group, async_op):
        assert async_op and group is model.dist_index.get_dp_group.return_value
        assert token.shape == (1,) and token.dtype == torch.float32
        tokens.append(token)
        events.append("all-reduce")
        return SimpleNamespace(block_current_stream=lambda: events.append("ready"))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)

    def gather(params, **kwargs):
        if params:
            events.append("backward" if kwargs.get("bwd") else "forward")

    model.all_gather_and_wait_parameters_ready.side_effect = gather
    for module in root.modules():
        module._training_state = fsdp.TrainingState.IDLE
    fsdp.MegatronFSDP._register_fsdp_hooks(model, root)
    root(torch.ones(1, 2, requires_grad=True)).sum().backward()
    gate = []
    if enabled:
        assert len(tokens) == 4 and all(token is tokens[0] for token in tokens)
        if capture:
            gate += [("fork", compute)] * len(streams)
        gate += [("join", stream) for stream in streams] + ["all-reduce", "ready"]
    backward = ["backward"]
    if strategy == "optim_grads":
        backward = ["flush-rs"] if enabled else []
    assert events == (gate + ["forward"]) * 2 + (gate + backward) * 2
    if reserve:
        factory.assert_called_once_with(1, "cpu")
        assert [c[0] for c in factory.return_value.method_calls] == ["start", "stop"] * 4
    else:
        factory.assert_not_called()


@pytest.mark.parametrize("sync", [False, True])
def test_zero2_persistent_gradient_pool_units(sync):
    """Persistent RS selects the same layer buckets with and without the sync gate."""
    from megatron.core.distributed.fsdp import mcore_fsdp_adapter as adapter

    resolve = adapter.FullyShardedDataParallel._resolve_fsdp_unit_modules
    cfg = DistributedDataParallelConfig(
        data_parallel_sharding_strategy="optim_grads",
        fsdp3_persistent_kernel_rs_ag=True,
        fsdp3_strong_sync=sync,
        nccl_ub=True,
    )
    assert resolve(cfg, None) == [
        adapter.TransformerLayer, adapter.MoETransformerLayer, adapter.MambaLayer
    ]
    assert resolve(cfg, [torch.nn.Linear]) == [torch.nn.Linear]
    with pytest.raises(ValueError, match="non-empty fsdp_unit_modules"):
        resolve(cfg, [])
    assert cfg.fsdp3_strong_sync is sync
    cfg.fsdp3_persistent_kernel_rs_ag = False
    assert bool(resolve(cfg, None)) is sync


@pytest.mark.parametrize("dispatch", ["layer", "evict", "tail", "no_sync", "non_unit", "warmup"])
def test_zero2_persistent_rs_dispatch(monkeypatch, dispatch):
    """Only registered layer buckets can wait for the next strong-sync gate."""
    reducer, _, params, grads, log = _setup(monkeypatch)
    buf = reducer.buffer
    buf.ddp_config.data_parallel_sharding_strategy = "optim_grads"
    buf.ddp_config.fsdp3_strong_sync = dispatch != "no_sync"
    buf.already_registered = dispatch != "warmup"
    if dispatch == "non_unit":
        buf.parameter_groups[2].fsdp_unit_id = None
    native = buf.fsdp3_comm
    reducer.reduce_gradients([params[2]])
    if dispatch in ("layer", "evict", "tail"):
        assert not log and len(native.pending) == 1
        assert grads[2].item() == 3
        if dispatch == "layer":
            native.flush()
            assert log == ["start", "rs", "stop", "launch", ("ticket", 1), ("add", 7)]
        elif dispatch == "evict":
            reducer.wait_for_previous_grad_reduce(0)
            assert not native.pending
    else:
        assert "rs" in log and not native.pending
    reducer.reset()
    assert not native.pending and not reducer.grad_reduce_queue
    assert log.count("rs") == log.count("launch") == 1
    assert grads[2].item() == 7


def test_strong_sync_deferred_reduction_waits_for_layer_gate(monkeypatch):
    """Eviction must not launch a deferred RS ahead of the current compute stream."""
    reducer, _, params, _, log = _setup(monkeypatch, launch=False)
    native = reducer.buffer.fsdp3_comm
    native.buffer.ddp_config.fsdp3_strong_sync = True
    reducer.reduce_gradients([params[2]])
    log.clear()
    native.stream.wait_stream.side_effect = lambda stream: log.append(("fork", stream))
    compute = torch.cuda.current_stream()
    native.flush()
    assert log[0] == ("fork", compute)
    assert "start" in log
    assert "join-comm" not in log
    reducer.reset()


def test_placeholder_stream_order(monkeypatch):
    """The idle kernel starts after reset and joins only after release."""
    events = []
    extension, idle, compute = Mock(), Mock(cuda_stream=7), Mock(cuda_stream=8)
    flags = torch.empty(2, dtype=torch.int32)
    monkeypatch.setattr(sm_placeholder, "load_placeholder_extension", lambda: extension)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(multi_processor_count=8))
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kwargs: idle)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: compute)
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: flags)
    idle.wait_stream.side_effect = lambda stream: events.append(("fork", stream, flags.tolist()))
    compute.wait_stream.side_effect = lambda stream: events.append(("join", stream, flags.tolist()))
    extension.start.side_effect = lambda *args: events.append(("start", args))
    with pytest.raises(ValueError):
        sm_placeholder.SMPlaceholder(8, torch.device("cpu"))
    reservation = sm_placeholder.SMPlaceholder(2, torch.device("cpu"))
    extension.configure.assert_called_once()
    from megatron.core.full_cuda_graph import FullCudaGraphWrapper

    storage = SimpleNamespace(graph=None)
    with monkeypatch.context() as patch:
        patch.setattr(FullCudaGraphWrapper, "active_plan_storage", storage)
        reservation.start()
        reservation.stop()
        assert events == []
        storage.graph = object()
        reservation.start()
        reservation.stop()
        assert len(events) == 3
    for _ in range(2):
        reservation.start()
        reservation.stop()
    assert events == [
        ("fork", compute, [0, 0]),
        ("start", (flags.data_ptr(), 2, 7, 8)),
        ("join", idle, [0, 1]),
    ] * 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_placeholder_cuda_replay():
    """Observe all CTAs before compute in eager execution and repeated graph replay."""
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device)[0] < 9:
        pytest.skip("Hopper or newer required")
    reservation = sm_placeholder.SMPlaceholder(2, device)
    observed = torch.empty_like(reservation.flags)

    def layer():
        reservation.start()
        observed.copy_(reservation.flags)
        reservation.stop()

    with torch.cuda.stream(torch.cuda.Stream()):
        layer()
        assert observed.tolist() == [2, 0]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            layer()
        for _ in range(3):
            observed.fill_(-1)
            graph.replay()
            assert observed.tolist() == [2, 0]
            assert reservation.flags.tolist() == [2, 1]
