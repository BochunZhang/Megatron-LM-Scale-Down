# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.distributed.fsdp.src.megatron_fsdp import param_and_grad_buffer
from megatron.core.distributed.fsdp.src.megatron_fsdp.megatron_fsdp import MegatronFSDP
from megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer import (
    AllGatherPipeline,
    BucketStatus,
    PrefetchOrder,
)


@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
def test_nvme_weight_lookahead_and_clean_release(monkeypatch, backward):
    order = PrefetchOrder.BACKWARD_PASS_ORDER if backward else PrefetchOrder.FORWARD_PASS_ORDER
    first, next_bucket = (1, 0) if backward else (0, 1)
    params = [object(), object()]
    accesses = []
    nvme = object()
    groups = []
    for bucket_id in range(2):
        weight = SimpleNamespace(
            bucket_index=SimpleNamespace(size=1),
            cpu_offload=True,
            is_data_distributed=False,
            nvme=nvme,
            prefetch_cpu_data=Mock(),
            offload_to_cpu=Mock(),
            free_bucket_storage=Mock(),
            data_parallel_group=None,
        )
        weight.prefetch_cpu_data.side_effect = lambda b=bucket_id: accesses.append(("prefetch", b))
        groups.append(
            SimpleNamespace(
                fsdp_unit_id=bucket_id, model_weight_buffer=weight, transpose_weight_buffer=None
            )
        )

    pipeline = AllGatherPipeline.__new__(AllGatherPipeline)
    pipeline.ag_stream = Mock()
    pipeline.buffer = SimpleNamespace(
        ddp_config=SimpleNamespace(
            fsdp_nvme_weights_only=True,
            fsdp_double_buffer=True,
            fsdp_cpu_offload_weight=True,
            outer_dp_sharding_strategy="no_shard",
        ),
        param_to_param_group={param: bucket_id for bucket_id, param in enumerate(params)},
        parameter_groups=groups,
        num_buckets=2,
        double_buf_units={0, 1},
        bucket_to_bucket_group={0: [0], 1: [1]},
        copy_scheduler=None,
        nvme=nvme,
    )
    pipeline.bucket_to_bucket_group = {0: 0, 1: 1}
    pipeline.bucket_status = {(i, False): BucketStatus.EMPTY for i in range(2)}
    pipeline.bucket_can_be_released = {(i, False): False for i in range(2)}
    pipeline.keep_persistent_buckets = False
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())

    def gather(bucket_id, bwd):
        accesses.append(("gather", bucket_id))
        pipeline.bucket_status[pipeline.get_bucket_key(bucket_id, bwd)] = BucketStatus.READY_TO_USE

    pipeline.async_bucket_gather = gather
    pipeline.all_gather_params([params[first]], prefetch=True, prefetch_order=order, bwd=backward)

    assert accesses == [("gather", first), ("prefetch", next_bucket)]
    next_key = pipeline.get_bucket_key(next_bucket, backward)
    assert pipeline.bucket_status[next_key] == BucketStatus.EMPTY

    weight = groups[first].model_weight_buffer
    pipeline.release_bucket(first, backward, lazy=backward)
    pipeline.recycle_unused_buckets()
    weight.offload_to_cpu.assert_not_called()
    weight.free_bucket_storage.assert_called_once_with()
    assert pipeline.bucket_status[pipeline.get_bucket_key(first, backward)] == BucketStatus.EMPTY

    pipeline.all_gather_params(
        [params[next_bucket]], prefetch=True, prefetch_order=order, bwd=backward
    )
    assert accesses == [("gather", first), ("prefetch", next_bucket), ("gather", next_bucket)]


@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
@pytest.mark.parametrize("online_cast", [True, False], ids=["online-cast", "offline-cast"])
def test_cpu_weight_prefetch_gathers_after_layer_launch(monkeypatch, backward, online_cast):
    order = PrefetchOrder.BACKWARD_PASS_ORDER if backward else PrefetchOrder.FORWARD_PASS_ORDER
    first, successor = (1, 0) if backward else (0, 1)
    params = [object(), object()]
    ops = []
    groups = []
    copy_stream = Mock()
    ag_stream = Mock()
    slot_ready = object()
    ag_stream.wait_event.side_effect = lambda event: ops.append(("wait for slot", event))
    pipeline = AllGatherPipeline.__new__(AllGatherPipeline)
    pipeline.ag_stream = ag_stream
    pipeline.bucket_to_bucket_group = {0: 0, 1: 1}
    pipeline.bucket_status = {(i, False): BucketStatus.EMPTY for i in range(2)}
    pipeline.bucket_can_be_released = dict.fromkeys(pipeline.bucket_status, False)
    pipeline.param_gather_event_map = {}
    pipeline._prefetched_weight_reloads = {}
    pipeline._prefetch_graph_order = None
    pipeline._prefetch_graphs = {}

    install = "cast" if online_cast else "install"
    for bucket_id in range(2):
        copy = Mock()
        copy.wait.side_effect = lambda stream, i=bucket_id: ops.append(("wait for H2D", i))
        staging = Mock(dtype=torch.float32 if online_cast else torch.bfloat16)
        shard = Mock(dtype=torch.bfloat16, device="cuda")
        shard.copy_.side_effect = lambda data, i=bucket_id: ops.append((install, i))
        weight = SimpleNamespace(
            bucket_index=SimpleNamespace(size=4),
            cpu_offload=True,
            is_data_distributed=True,
            online_cast=online_cast,
            nvme=None,
            data_parallel_group=None,
            fetch_bucket=Mock(return_value=SimpleNamespace(data=object())),
            get_shard_from_bucket=Mock(return_value=shard),
        )
        groups.append(
            SimpleNamespace(
                fsdp_unit_id=bucket_id,
                model_weight_buffer=weight,
                main_weight_buffer=SimpleNamespace(nvme=None),
                transpose_weight_buffer=None,
                staging=staging,
                copy=copy,
                shard=shard,
            )
        )

    pipeline.buffer = SimpleNamespace(
        ddp_config=SimpleNamespace(
            fsdp_nvme_weights_only=False,
            fsdp_double_buffer=True,
            fsdp_cpu_offload_weight=True,
            outer_dp_sharding_strategy="no_shard",
        ),
        param_to_param_group={param: i for i, param in enumerate(params)},
        parameter_groups=groups,
        num_buckets=2,
        double_buf_units={0, 1},
        bucket_to_bucket_group={0: [0], 1: [1]},
        copy_scheduler=Mock(),
        nvme=None,
    )

    def queue_reload(bucket_id, bwd, *, demand=False):
        assert bwd == backward
        group = groups[bucket_id]
        key = pipeline.get_bucket_key(bucket_id, bwd)
        pipeline._prefetched_weight_reloads[key] = (group.staging, group.copy)
        ops.append(("enqueue demand H2D" if demand else "enqueue prefetch H2D", bucket_id))
        return True

    gather_work = [Mock(), Mock()]

    def gather(output_tensor, input_tensor, *, group, async_op):
        bucket_id = [entry.shard for entry in groups].index(input_tensor)
        assert async_op
        ops.append(("all-gather", bucket_id))
        return gather_work[bucket_id]

    monkeypatch.setattr(pipeline, "_prefetch_weight_reload", queue_reload)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: copy_stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    monkeypatch.setattr(
        param_and_grad_buffer, "_coalescing_manager", lambda *a, **k: nullcontext(Mock())
    )

    deferred = []
    pipeline.all_gather_params(
        [params[first]],
        prefetch=True,
        prefetch_order=order,
        bwd=backward,
        deferred_prefetch=deferred,
    )
    assert deferred == [successor]
    assert ops == [
        ("enqueue demand H2D", first),
        ("enqueue prefetch H2D", successor),
        ("wait for H2D", first),
        (install, first),
        ("all-gather", first),
    ]
    pipeline.wait_bucket_ready(first, backward)

    pipeline.finish_layer_prefetch(deferred, bwd=backward, slot_ready=slot_ready)
    assert ops[5:] == [
        ("wait for slot", slot_ready),
        ("wait for H2D", successor),
        (install, successor),
        ("all-gather", successor),
    ]
    groups[successor].shard.copy_.assert_called_once_with(groups[successor].staging)
    key = pipeline.get_bucket_key(successor, backward)
    assert pipeline.bucket_status[key] == BucketStatus.COMMUNICATING

    pipeline.all_gather_params([params[successor]], bwd=backward)
    pipeline.wait_bucket_ready(successor, backward)
    assert len(ops) == 9
    assert pipeline.bucket_status[key] == BucketStatus.READY_TO_USE
    gather_work[successor].wait.assert_called_once_with()


@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
def test_layer_scope_submits_prefetch_before_body_returns(monkeypatch, backward):
    layer = torch.nn.Linear(2, 2, bias=False)
    prefetch_slot = object()
    entered = Event()
    last_copy_published = Event()
    submitted = Event()
    calls = []

    def finish_prefetch(buckets, *, bwd, slot_ready):
        assert buckets == [1] and bwd == backward
        assert slot_ready is prefetch_slot
        entered.set()
        assert last_copy_published.wait(5), "H2D worker did not publish its final event"
        calls.append("AG")
        submitted.set()

    def gather_current(*args, deferred_prefetch, **kwargs):
        deferred_prefetch.append(1)

    fsdp = SimpleNamespace(
        module=layer,
        fsdp_unit_modules=[torch.nn.Linear],
        enable_fine_grained_param_gather_hook=False,
        enable_fine_grained_param_gather_backward_hook=False,
        data_parallel_sharding_strategy="optim_grads_params",
        ddp_config=SimpleNamespace(fp8_param_gather=False, keep_fp8_transpose_cache=False),
        _release_unit_params_after_use=True,
        layer_by_layer_cpu_optimizer=True,
        all_gather_and_wait_parameters_ready=gather_current,
        all_gather_pipeline=SimpleNamespace(
            finish_layer_prefetch=finish_prefetch,
            release_bucket=lambda *args, **kwargs: calls.append("release"),
        ),
        param_to_name={layer.weight: "weight"},
        param_and_grad_buffer=SimpleNamespace(param_to_param_group={layer.weight: 0}),
        grad_reduce_pipeline=SimpleNamespace(
            reduce_gradients=lambda *args, **kwargs: calls.append("RS"),
        ),
        suggested_RS_queue_capacity=None,
        named_modules=layer.named_modules,
    )
    stream = Mock()
    stream.record_event.return_value = prefetch_slot
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)

    MegatronFSDP._register_fsdp_hooks(fsdp, layer)
    with ThreadPoolExecutor(max_workers=1) as executor:
        with fsdp.layer_by_layer_unit(layer, backward=backward, prefetch_executor=executor):
            try:
                assert entered.wait(5), "AG worker did not start while the layer scope was open"
                assert not submitted.is_set()
            finally:
                last_copy_published.set()
            assert submitted.wait(5), "AG submission waited for layer scope exit"
            assert calls == ["AG"]
    assert calls[:2] == ["AG", "RS" if backward else "release"]
    assert calls[-1] == "release"
