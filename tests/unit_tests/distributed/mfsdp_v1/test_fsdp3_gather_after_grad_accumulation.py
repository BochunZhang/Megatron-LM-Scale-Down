# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.distributed.fsdp.src.megatron_fsdp import (
    distributed_data_parallel_config,
    param_and_grad_buffer,
)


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
    shared_group = object()
    ag_group = object() if split_ag else shared_group
    rs_group = object() if split_rs else None
    timeline = []
    rs_stream, ag_stream = Mock(), Mock()
    event = rs_stream.record_event.return_value
    grad_shard = torch.ones(1)
    local_grad = torch.ones(1)
    grad_buffer = SimpleNamespace(
        cpu_offload=False,
        is_data_distributed=True,
        data_parallel_group=shared_group,
        gradient_scaling_factor=None,
        fetch_bucket=Mock(return_value=SimpleNamespace(data=torch.ones(2))),
        get_shard_from_bucket=Mock(return_value=grad_shard),
        get_shard_from_local_buffer=Mock(return_value=local_grad),
        free_bucket_storage=Mock(),
        reset_param_main_grad=Mock(),
    )
    weight_buffer = SimpleNamespace(
        cpu_offload=False,
        is_data_distributed=True,
        data_parallel_group=ag_group,
        fetch_bucket=Mock(return_value=SimpleNamespace(data=torch.ones(2))),
        get_shard_from_local_buffer=Mock(return_value=torch.ones(1)),
    )
    param = object()
    group = SimpleNamespace(
        fsdp_unit_id=0,
        is_expert_param=False,
        main_grad_buffer=grad_buffer,
        model_weight_buffer=weight_buffer,
        transpose_weight_buffer=None,
        params=[param],
    )
    buffer = SimpleNamespace(
        ddp_config=distributed_data_parallel_config.DistributedDataParallelConfig(
            data_parallel_sharding_strategy="optim_grads_params",
            fsdp3_all_gather_after_previous_layer_gradient_accumulation=enabled,
        ),
        mp_policy=SimpleNamespace(grad_comm_dtype=None),
        nvme=None,
        dist_index=SimpleNamespace(
            use_hybrid_fsdp=False, get_reduce_scatter_group=lambda _: rs_group
        ),
        grad_accumulation_events={},
        parameter_groups=[group],
        param_to_name={param: "weight"},
        param_to_param_group={param: 0},
        num_buckets=1,
        bucket_to_bucket_group={0: [0]},
    )
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(
        param_and_grad_buffer, "_coalescing_manager", lambda *a, **kw: nullcontext()
    )
    monkeypatch.setattr(
        torch.distributed, "reduce_scatter_tensor", lambda **kw: timeline.append("rs")
    )
    monkeypatch.setattr(
        torch.distributed, "all_gather_into_tensor", lambda **kw: timeline.append("ag")
    )

    def record_after_add():
        torch.testing.assert_close(local_grad, torch.tensor([2.0]))
        timeline.append("record")
        return event

    rs_stream.record_event.side_effect = record_after_add
    ag_stream.wait_event.side_effect = lambda _: timeline.append("wait")

    reducer = param_and_grad_buffer.GradReducePipeline(buffer, rs_stream=rs_stream)
    gatherer = param_and_grad_buffer.AllGatherPipeline(buffer, ag_stream=ag_stream)
    reducer._get_free_up_grad_bucket_closure = Mock(return_value=Mock())
    reducer._bucket_group_gradient_reduce([0], async_op=True)
    gatherer.all_gather_params([param], bwd=backward)

    assert timeline == (["rs", "record", "wait", "ag"] if waits else ["rs", "record", "ag"])
    if waits:
        ag_stream.wait_event.assert_called_once_with(event)
    else:
        ag_stream.wait_event.assert_not_called()

    reducer.reset()
    assert not buffer.grad_accumulation_events
