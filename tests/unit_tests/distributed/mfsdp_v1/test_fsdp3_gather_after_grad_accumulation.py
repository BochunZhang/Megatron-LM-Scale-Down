# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import argparse
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.fsdp.src.megatron_fsdp import (
    distributed_data_parallel_config,
    param_and_grad_buffer,
)
from megatron.training.arguments import _add_experimental_args


def _make_group(bucket_id, param, local_grad, shared_group, ag_group):
    grad_buffer = SimpleNamespace(
        bucket_id=bucket_id,
        bucket_index=SimpleNamespace(size=2),
        cpu_offload=False,
        is_data_distributed=True,
        data_parallel_group=shared_group,
        gradient_scaling_factor=None,
        fetch_bucket=Mock(return_value=SimpleNamespace(data=torch.ones(2))),
        get_shard_from_bucket=Mock(return_value=torch.ones(1, dtype=torch.bfloat16)),
        get_shard_from_local_buffer=Mock(return_value=local_grad),
        free_bucket_storage=Mock(),
        reset_param_main_grad=Mock(),
    )
    weight_buffer = SimpleNamespace(
        bucket_index=SimpleNamespace(size=2),
        cpu_offload=False,
        is_data_distributed=True,
        data_parallel_group=ag_group,
        fetch_bucket=Mock(return_value=SimpleNamespace(data=torch.ones(2))),
        get_shard_from_local_buffer=Mock(return_value=torch.ones(1)),
    )
    return SimpleNamespace(
        fsdp_unit_id=bucket_id,
        is_expert_param=False,
        requires_grad=True,
        hsdp_comm_gbuf=None,
        main_grad_buffer=grad_buffer,
        model_weight_buffer=weight_buffer,
        transpose_weight_buffer=None,
        params=[param],
    )


def _pipelines(
    monkeypatch,
    *,
    before=False,
    after=False,
    split_ag=False,
    split_rs=False,
    strategy="optim_grads_params",
):
    shared_group = object()
    ag_group = object() if split_ag else shared_group
    rs_group = object() if split_rs else None
    timeline = []
    rs_stream, ag_stream = Mock(), Mock()
    params = [torch.nn.Parameter(torch.ones(1)) for _ in range(3)]
    grads = torch.ones(3, 1)
    groups = [_make_group(i, p, grads[i], shared_group, ag_group) for i, p in enumerate(params)]
    buffer = SimpleNamespace(
        ddp_config=distributed_data_parallel_config.DistributedDataParallelConfig(
            data_parallel_sharding_strategy=strategy,
            fsdp3_all_gather_before_previous_layer_gradient_accumulation=before,
            fsdp3_all_gather_after_previous_layer_gradient_accumulation=after,
        ),
        mp_policy=SimpleNamespace(grad_comm_dtype=None),
        copy_scheduler=None,
        nvme=None,
        dist_index=SimpleNamespace(
            use_hybrid_fsdp=False, get_reduce_scatter_group=lambda _: rs_group
        ),
        grad_accumulation_events={},
        pending_grad_accumulations={},
        parameter_groups=groups,
        param_to_name={p: f"weight{i}" for i, p in enumerate(params)},
        param_to_param_group={p: i for i, p in enumerate(params)},
        num_buckets=len(groups),
        bucket_to_bucket_group={i: [i] for i in range(len(groups))},
    )
    streams = [Mock()]

    @contextmanager
    def use_stream(stream):
        streams.append(stream)
        try:
            yield
        finally:
            streams.pop()

    def wait_for_gather():
        assert torch.cuda.current_stream() is rs_stream
        torch.testing.assert_close(grads, torch.ones_like(grads))
        timeline.append("ag done")

    def coalesce(group, async_ops=False):
        work = Mock()
        if async_ops:
            work.wait.side_effect = wait_for_gather
        return nullcontext(work)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: streams[-1])
    monkeypatch.setattr(torch.cuda, "stream", use_stream)
    monkeypatch.setattr(param_and_grad_buffer, "_coalescing_manager", coalesce)
    monkeypatch.setattr(
        torch.distributed, "reduce_scatter_tensor", lambda **kw: timeline.append("rs")
    )

    def gather(**kwargs):
        timeline.append("ag")
        work = Mock()
        work.wait.side_effect = wait_for_gather
        return work

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)

    def record_after_add():
        assert torch.cuda.current_stream() is rs_stream
        torch.testing.assert_close(grads[0], torch.tensor([2.0]))
        timeline.append("record")
        return rs_stream.record_event.return_value

    rs_stream.record_event.side_effect = record_after_add
    ag_stream.wait_event.side_effect = lambda _: timeline.append("wait")

    reducer = param_and_grad_buffer.GradReducePipeline(buffer, rs_stream=rs_stream)
    gatherer = param_and_grad_buffer.AllGatherPipeline(buffer, ag_stream=ag_stream)
    return reducer, gatherer, params, grads, timeline


@pytest.mark.parametrize(
    "enabled, split_ag, split_rs, backward, waits",
    [
        (True, False, False, True, True),
        (False, False, False, True, False),
        (True, True, False, True, False),
        (True, False, True, True, False),
        (True, False, False, False, False),
    ],
    ids=["shared", "disabled", "separate-ag", "separate-rs", "forward"],
)
def test_fsdp3_backward_gather_waits_for_grad_accumulation(
    monkeypatch, enabled, split_ag, split_rs, backward, waits
):
    """Record the event after adding the shard and wait on it only for a shared backward AG."""
    reducer, gatherer, params, _, timeline = _pipelines(
        monkeypatch, after=enabled, split_ag=split_ag, split_rs=split_rs
    )
    reducer._bucket_group_gradient_reduce([0], async_op=True)
    gatherer.all_gather_params([params[1]], bwd=backward)

    assert timeline == (["rs", "record", "wait", "ag"] if waits else ["rs", "record", "ag"])
    if waits:
        gatherer.ag_stream.wait_event.assert_called_once_with(
            reducer.rs_stream.record_event.return_value
        )
    else:
        gatherer.ag_stream.wait_event.assert_not_called()

    reducer.reset()
    assert not reducer.buffer.grad_accumulation_events


@pytest.mark.parametrize("split_ag,split_rs", [(False, False), (True, False), (False, True)])
def test_backward_gather_before_grad_accumulation(monkeypatch, split_ag, split_rs):
    """RS remains eager. Its local add waits on the next backward gather's completion."""
    reducer, gatherer, params, grads, timeline = _pipelines(
        monkeypatch, before=True, split_ag=split_ag, split_rs=split_rs
    )
    reducer.reduce_gradients([params[0]])
    assert timeline == ["rs"]
    torch.testing.assert_close(grads[0], torch.tensor([1.0]))
    gatherer.all_gather_params([params[1]], bwd=True)
    assert timeline == ["rs", "ag", "ag done", "record"]
    gatherer.ag_stream.wait_event.assert_not_called()
    reducer.reset()
    assert not reducer.buffer.pending_grad_accumulations
    torch.testing.assert_close(grads[:, 0], torch.tensor([2.0, 1.0, 1.0]))


def test_no_backward_gather_drains_before_recycle(monkeypatch):
    """Forward, cached weights and empty requests cannot satisfy a backward AG."""
    reducer, gatherer, params, grads, timeline = _pipelines(monkeypatch, before=True)
    reducer.reduce_gradients([params[0]])
    gatherer.all_gather_params([params[1]], bwd=False)
    gatherer.all_gather_params([params[1]], bwd=True)
    gatherer.all_gather_params([], bwd=True)
    assert timeline == ["rs", "ag"]
    gbuf = reducer.get_fsdp_buffer(0)
    gbuf.free_bucket_storage.assert_not_called()
    reducer.rs_stream.record_event.return_value.wait.side_effect = lambda: timeline.append("wait")
    gbuf.free_bucket_storage.side_effect = lambda: timeline.append("free")
    reducer.wait_for_previous_grad_reduce(suggested_queue_capacity=0)
    assert timeline == ["rs", "ag", "record", "wait", "free"]
    gatherer.all_gather_params([params[2]], bwd=True)
    torch.testing.assert_close(grads[0], torch.tensor([2.0]))
    assert not reducer.buffer.pending_grad_accumulations


def test_last_coalesced_reduction_drains_once_at_reset(monkeypatch):
    reducer, _, params, grads, timeline = _pipelines(monkeypatch, before=True)
    reducer.buffer.bucket_to_bucket_group.update({0: [0, 1], 1: [0, 1]})
    reducer.reduce_gradients(params[:2])
    assert timeline == ["rs", "rs"]
    reducer.reset()
    assert timeline == ["rs", "rs", "record"]
    torch.testing.assert_close(grads[:, 0], torch.tensor([2.0, 2.0, 1.0]))
    assert not reducer.buffer.pending_grad_accumulations
    assert not reducer.grad_reduce_queue


def test_deferred_layer_prefetch_completes_before_add(monkeypatch):
    reducer, gatherer, params, _, timeline = _pipelines(monkeypatch, before=True)
    reducer.reduce_gradients([params[0]])
    gatherer.finish_layer_prefetch([1], bwd=True, slot_ready=Mock())
    assert timeline == ["rs", "wait", "ag", "ag done", "record"]
    reducer.reset()


def test_multiple_reductions_share_one_gather_wait(monkeypatch):
    reducer, gatherer, params, grads, timeline = _pipelines(monkeypatch, before=True)
    reducer.reduce_gradients(params[:2])
    gatherer.all_gather_params([params[2]], bwd=True)
    assert timeline == ["rs", "rs", "ag", "ag done", "record", "record"]
    reducer.reset()
    torch.testing.assert_close(grads[:, 0], torch.tensor([2.0, 2.0, 1.0]))


@pytest.mark.parametrize("graph", [False, True], ids=["eager", "graph-replay"])
def test_backward_prefetch_finishes_before_add(monkeypatch, graph):
    reducer, gatherer, params, _, timeline = _pipelines(monkeypatch, before=True)
    if graph:
        prefetch_graph = Mock()
        prefetch_graph.replay.side_effect = lambda: timeline.append("ag")
        output = gatherer.get_fsdp_buffer(1).fetch_bucket.return_value.data
        event = Mock()
        event.wait.side_effect = lambda: timeline.append("ag done")
        gatherer._prefetch_graphs[True, (1,)] = (prefetch_graph, [output], event)
    reducer.reduce_gradients([params[0]])
    gatherer.all_gather_params(
        [params[2]],
        bwd=True,
        prefetch=True,
        prefetch_order=param_and_grad_buffer.PrefetchOrder.BACKWARD_PASS_ORDER,
        suggested_AG_prefetch_size=2,
    )
    assert timeline == ["rs", "ag", "ag", "ag done", "ag done", "record"]
    if graph:
        event.record.assert_called_once()
        event.wait.assert_called_once()
    reducer.reset()


def test_sync_gather_orders_add_on_rs_stream(monkeypatch):
    reducer, gatherer, params, grads, timeline = _pipelines(monkeypatch, before=True)

    def wait_for_launch_stream():
        assert torch.cuda.current_stream() is reducer.rs_stream
        torch.testing.assert_close(grads[0], torch.tensor([1.0]))
        timeline.append("ag done")

    gatherer.ag_stream.record_event.return_value.wait.side_effect = wait_for_launch_stream
    reducer.reduce_gradients([params[0]])
    gatherer.all_gather_params([params[1]], bwd=True, async_param_gather=False)
    assert timeline == ["rs", "ag", "ag done", "record"]
    reducer.reset()


def test_double_buffer_drains_only_recycled_unit(monkeypatch):
    reducer, _, params, grads, timeline = _pipelines(monkeypatch, before=True)
    reducer.buffer.ddp_config.fsdp_double_buffer = True
    reducer.buffer.main_grad_alloc = SimpleNamespace(fsdp_double_buffer_units={0, 1, 2})
    reducer.reduce_gradients(params[:2])
    reducer._enforce_double_buffer_limit([2])
    assert timeline == ["rs", "rs", "record"]
    torch.testing.assert_close(grads[:, 0], torch.tensor([2.0, 1.0, 1.0]))
    reducer.get_fsdp_buffer(0).free_bucket_storage.assert_called_once()
    reducer.get_fsdp_buffer(1).free_bucket_storage.assert_not_called()
    reducer.reset()
    torch.testing.assert_close(grads[:, 0], torch.tensor([2.0, 2.0, 1.0]))


def test_fsdp2_does_not_defer_grad_accumulation(monkeypatch):
    reducer, _, params, _, timeline = _pipelines(monkeypatch, before=True, strategy="optim_grads")
    reducer.reduce_gradients([params[0]])
    assert timeline == ["rs", "record"]
    reducer.reset()


@pytest.mark.parametrize(
    "config_cls",
    [DistributedDataParallelConfig, distributed_data_parallel_config.DistributedDataParallelConfig],
)
def test_fsdp3_order_config(config_cls):
    assert config_cls().fsdp3_all_gather_before_previous_layer_gradient_accumulation is False
    with pytest.raises(ValueError, match="mutually exclusive"):
        config_cls(
            fsdp3_all_gather_before_previous_layer_gradient_accumulation=True,
            fsdp3_all_gather_after_previous_layer_gradient_accumulation=True,
        )


def test_fsdp3_order_arguments():
    before = "--fsdp3-all-gather-before-previous-layer-gradient-accumulation"
    after = "--fsdp3-all-gather-after-previous-layer-gradient-accumulation"
    parser = _add_experimental_args(argparse.ArgumentParser())
    assert (
        parser.parse_args([]).fsdp3_all_gather_before_previous_layer_gradient_accumulation is False
    )
    assert parser.parse_args([before]).fsdp3_all_gather_before_previous_layer_gradient_accumulation
    with pytest.raises(SystemExit):
        parser.parse_args([before, after])
