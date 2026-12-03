# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import ctypes
import gc
import os
import sys
from collections import Counter
from contextlib import closing, contextmanager, nullcontext
from copy import deepcopy
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from weakref import ref

import pytest
import torch
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef

from megatron.core.enums import ModelType
from megatron.core.pipeline_parallel import fine_grained_activation_offload, schedules
from megatron.core.pipeline_parallel.schedules import (
    forward_backward_no_pipelining,
    forward_step_calc_loss,
    get_forward_backward_func,
    layer_by_layer_forward_backward_no_pipelining,
)
from megatron.core.tensor_parallel import mappings
from megatron.core.transformer.moe import router as router_module
from megatron.core.transformer.moe.moe_logging import MoEMetricsTracker
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer


class _Model(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or TransformerConfig(
            num_layers=2,
            hidden_size=4,
            num_attention_heads=1,
            calculate_per_token_loss=True,
            grad_scale_func=lambda loss: 2 * loss,
        )
        self.model_type = ModelType.encoder_or_decoder
        self.embedding = nn.Embedding(8, 4)
        self.layers = nn.ModuleList(nn.Linear(4, 4) for _ in range(2))
        self.head = nn.Linear(4, 1)
        self.layer_calls = []

    def set_input_tensor(self, inputs):
        assert inputs == [None]


class _Plan:
    def __init__(self, model, microbatch, tokens):
        self.model = model
        self.microbatch = microbatch
        self.tokens = tokens

    def preprocess(self):
        return self.model.embedding(self.tokens)

    def num_layers(self):
        return len(self.model.layers)

    def layer_module(self, index):
        return self.model.layers[index]

    def forward_layer(self, index, hidden_states, *, checkpoint_part=None):
        self.model.layer_calls.append((index, self.microbatch, torch.is_grad_enabled()))
        if checkpoint_part is not None:
            return self.model.layers[index](hidden_states, layer_by_layer_checkpoint=checkpoint_part).tanh()
        return self.model.layers[index](hidden_states).tanh()

    def postprocess(self, hidden_states):
        return self.model.head(hidden_states).square()


class _CudaTensor:
    is_cuda = True
    device = torch.device("cuda")

    def __init__(self, data):
        self.data = data
        self.shape = data.shape
        self.dtype = data.dtype

    def numel(self):
        return self.data.numel()

    def detach(self):
        return self


def _forward_step(data_iterator, model, *, return_schedule_plan=False):
    microbatch, tokens = next(data_iterator)
    plan = _Plan(model, microbatch, tokens)

    def loss_func(output):
        loss = output.sum()
        count = output.new_tensor(tokens.numel(), dtype=torch.int)
        return loss, count, {"loss": loss.detach()}

    if return_schedule_plan:
        return plan, loss_func
    hidden_states = plan.preprocess()
    for layer in range(plan.num_layers()):
        hidden_states = plan.forward_layer(layer, hidden_states)
    return plan.postprocess(hidden_states), loss_func


@pytest.mark.parametrize(
    (
        "level", "group_size", "stable_replay", "grouped_training", "num_microbatches",
        "offload_x", "gradient_checkpoint_tier",
    ),
    [
        (1, 1, False, False, 3, False, "cpu"),
        (2, 1, False, False, 3, False, "cpu"),
        (2, 2, False, False, 3, False, "cpu"),
        (3, 1, False, False, 3, False, "cpu"),
        (2, 2, True, False, 3, False, "cpu"),
        (2, 2, False, True, 3, False, "cpu"),
        (2, 2, True, True, 3, True, "cpu"),
        (2, 2, False, True, 1, True, "cpu"),
        (2, 2, True, True, 3, False, "gpu"),
    ],
)
def test_layer_graph_warmup_matches_eager_optimizer_step(
    level, group_size, stable_replay, grouped_training, num_microbatches, offload_x,
    gradient_checkpoint_tier, monkeypatch
):
    class DecoderLayer(nn.Linear):
        def forward(self, hidden_states, **kwargs):
            if grouped_training:
                self.layer_calls.append(torch.is_grad_enabled())
            return super().forward(hidden_states).tanh(), None

    class Plan(_Plan):
        attention_mask = rotary_pos_emb = packed_seq_params = None

        def forward_layer(self, index, hidden_states, *, checkpoint_part=None):
            return self.layer_module(index)(hidden_states)[0]

        def output_parameters(self):
            return self.model.head.parameters()

    class CpuWarmup(schedules.LayerByLayerCudaGraphs):
        def __init__(self, *, level, warmup_steps, nvme):
            self.level = level
            self.warmup_steps = warmup_steps
            self.steps = self._step_replays = 0
            self.activation_store = None
            self.gradient_checkpoints = None
            self.gradient_checkpoint_config = None
            self._gradients = {}
            self.stage_keys = []
            self._stages = {}
            if stable_replay:
                self.steps = warmup_steps + 1
                self._stages.update(
                    {
                        ("forward", 1, (0, 1, 2)): None,
                        ("forward", 2, (0, 1, 2)): None,
                        ("backward", 1, (2, 1, 0)): None,
                    }
                )

        def run_iteration(self, data_iterator, make_plans, run, **kwargs):
            return run(make_plans(data_iterator))

        def run_stage(self, key, inputs, params, operation):
            self.stage_keys.append(key)
            if stable_replay:
                return operation(inputs)
            return super().run_stage(key, inputs, params, operation)

    def forward_step(iterator, model, *, return_schedule_plan):
        assert return_schedule_plan
        mb, tokens = next(iterator)
        plan = Plan(model, mb, tokens)

        def loss(output):
            value = output.sum()
            return value, output.new_tensor(tokens.numel(), dtype=torch.int), {"loss": value.detach()}

        return plan, loss

    def submit_gradients(params, gradients):
        for param, gradient in zip(params, gradients, strict=True):
            param.grad = gradient.clone()

    backward_prefetch = []
    threaded_prefetch = []
    weight_events = []
    occupied_slots = {}

    def load_group(layers, *, slot_ready=None, backward=False):
        begin = layers[0].layer_index
        slot = (begin // group_size) % 2
        assert slot not in occupied_slots
        occupied_slots[slot] = layers
        weight_events.append(("load_backward" if backward else "load_forward", begin))
        return object()

    def release_group(layers):
        begin = layers[0].layer_index
        assert occupied_slots.pop((begin // group_size) % 2) == layers
        weight_events.append(("release", begin))

    def use_group(layers):
        begin = layers[0].layer_index
        assert occupied_slots[(begin // group_size) % 2] == layers
        weight_events.append(("compute", begin))
        return nullcontext()

    gradient_events = []

    class MockGradientCheckpoints:
        def __init__(self, *, num_microbatches, tier, **kwargs):
            assert tier == gradient_checkpoint_tier
            self.slots = [None] * num_microbatches

        def save(self, mb, grad):
            assert self.slots[mb] is None
            self.slots[mb] = grad.detach()
            gradient_events.append(("save", mb))

        def prefetch(self, mb):
            value, self.slots[mb] = self.slots[mb], None
            assert value is not None
            gradient_events.append(("prefetch", mb))
            return value

        def take(self, value):
            return value

        def close(self):
            assert all(value is None for value in self.slots)

    if grouped_training:
        monkeypatch.setattr(schedules, "LayerByLayerGradientCheckpoints", MockGradientCheckpoints)
        stream = SimpleNamespace(record_event=object, wait_event=lambda event: None)
        monkeypatch.setattr(
            fine_grained_activation_offload.PipelineOffloadManager,
            "get_instance",
            lambda: SimpleNamespace(d2h_stream=stream, h2d_stream=stream),
        )
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())

    def layer_scope(module, *, backward, gather_prefetched_weights=True, prefetch_executor=None):
        if prefetch_executor is not None:
            threaded_prefetch.append((module, backward))
        if backward:
            backward_prefetch.append((module, gather_prefetched_weights))
        return nullcontext()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(schedules, "LayerByLayerCudaGraphs", CpuWarmup)
    fsdp = SimpleNamespace(
        layer_by_layer_cpu_optimizer=stable_replay or grouped_training,
        cpu_offload_grad=False,
        cpu_offload_optimizer=False,
        ddp_config=SimpleNamespace(
            fsdp_layer_by_layer_overlap_cpu_optimizer=False,
            megatron_fsdp_cuda_graph_mode=level == 1,
            fsdp_layer_by_layer_group_size=group_size if grouped_training else 1,
        ),
        param_and_grad_buffer=SimpleNamespace(
            weight_alloc=SimpleNamespace(_assign_cuda_graph_slots=lambda: None),
            copy_scheduler=object() if stable_replay or grouped_training else None,
        ),
        _replace_param_with_raw_if_needed=lambda: None,
        layer_by_layer_unit=layer_scope,
        layer_by_layer_replay_unit=lambda *args, **kwargs: nullcontext(),
        pre_backward=lambda: None,
        post_backward=lambda: None,
        submit_layer_by_layer_gradients=submit_gradients,
        submit_layer_by_layer_group_gradients=submit_gradients,
        load_layer_by_layer_group=load_group,
        release_layer_by_layer_group=release_group,
        layer_by_layer_group_compute=use_group,
        reduce_completed_stage_gradients=lambda *_: None,
    )
    monkeypatch.setattr(schedules, "find_megatron_fsdp", lambda model: fsdp)

    num_layers = 7 if grouped_training else (3 if group_size == 2 else 2)
    model = _Model(
        TransformerConfig(
            num_layers=num_layers,
            hidden_size=4,
            num_attention_heads=1,
            hidden_dropout=0,
            attention_dropout=0,
        )
    )
    model.layers = nn.ModuleList(DecoderLayer(4, 4) for _ in range(num_layers))
    for index, layer in enumerate(model.layers):
        layer.layer_index = index
        layer.layer_calls = []
    reference = deepcopy(model)
    model.config.layer_by_layer_cuda_graph_level = level
    model.config.layer_by_layer_recompute_group_size = group_size
    model.config.layer_by_layer_grouped_training = grouped_training
    model.config.layer_by_layer_activation_offload = offload_x
    model.config.layer_by_layer_gradient_checkpoint_tier = gradient_checkpoint_tier
    batches = tuple(torch.tensor(tokens) for tokens in ((1, 2), (3, 4), (5, 6))[:num_microbatches])
    group = SimpleNamespace(size=lambda: 1)
    pg_collection = SimpleNamespace(pp=group, cp=group, dp=group, tp=group)
    actual_losses = layer_by_layer_forward_backward_no_pipelining(
        forward_step_func=forward_step, data_iterator=iter(enumerate(batches)), model=model,
        num_microbatches=len(batches), seq_length=2, micro_batch_size=1, pg_collection=pg_collection,
    )
    if grouped_training:
        assert not occupied_slots
        assert [event for event in weight_events if event[0].startswith("load")] == [
            ("load_forward", 0), ("load_forward", 2), ("load_forward", 4),
            ("load_forward", 6), ("load_backward", 2), ("load_backward", 0),
        ]
        assert [begin for event, begin in weight_events if event == "compute"] == [0, 2, 4, 6, 6, 4, 2, 0]
        assert [begin for event, begin in weight_events if event == "release"] == [0, 2, 6, 4, 2, 0]
        assert [
            (phase, layer) for phase, layer, _ in model._layer_by_layer_cuda_graphs.stage_keys
        ] == [
            ("forward_group", i) for i in (0, 2, 4, 6) for _ in batches
        ] + [
            ("backward_group", i) for i in (6, 4, 2, 0) for _ in batches
        ]
        assert all(
            layer.layer_calls == [False] * num_microbatches + [True] * num_microbatches
            for layer in model.layers
        )
        model._layer_by_layer_cuda_graphs.gradient_checkpoints.close()
        # Output head plus four group boundaries, including the final embedding reload.
        assert Counter(gradient_events) == {
            (operation, mb): 5
            for operation in ("save", "prefetch")
            for mb in range(num_microbatches)
        }
    elif group_size == 2:
        assert [
            (phase, layer) for phase, layer, _ in model._layer_by_layer_cuda_graphs.stage_keys
        ] == [
            ("forward", 0),
            ("forward", 1),
            ("forward", 2),
            ("backward", 2),
            ("reconstruct", 0),
            ("backward", 1),
            ("backward", 0),
        ]
        assert backward_prefetch == [
            (model.layers[2], False),
            (model.layers[1], True),
            (model.layers[0], False),
        ]
    if stable_replay and not grouped_training:
        assert threaded_prefetch == [
            (model.layers[1], False),
            (model.layers[2], False),
            (model.layers[1], True),
        ]
    else:
        assert threaded_prefetch == []
    expected_losses = []
    for mb, tokens in enumerate(batches):
        plan, loss_func = forward_step(iter(((mb, tokens),)), reference, return_schedule_plan=True)
        hidden = plan.preprocess()
        for index in range(plan.num_layers()):
            hidden = plan.forward_layer(index, hidden)
        loss, _ = forward_step_calc_loss(
            reference, plan.postprocess(hidden), loss_func, reference.config, None, False,
            len(batches), expected_losses, cp_group_size=1, is_last_stage=True,
        )
        loss.backward()

    torch.testing.assert_close(actual_losses, expected_losses)
    for trained in (model, reference):
        torch.optim.SGD(trained.parameters(), lr=0.1).step()
    torch.testing.assert_close(model.state_dict(), reference.state_dict())


@pytest.mark.parametrize("balancing", ["global_aux_loss", "quantile_balancing"])
@pytest.mark.parametrize("group_size", [1, 2])
def test_layer_by_layer_moe_recompute_preserves_router_state(
    balancing, group_size, monkeypatch
):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(mappings, "get_tensor_model_parallel_group_if_none", lambda group: group)
    group = SimpleNamespace(size=lambda: 1)
    pg_collection = SimpleNamespace(tp=group, pp=group, cp=group, tp_cp=group, tp_dp_cp=group)
    config = TransformerConfig(
        num_layers=2,
        hidden_size=4,
        num_attention_heads=1,
        num_moe_experts=4,
        moe_ffn_hidden_size=8,
        moe_router_topk=2,
        moe_router_score_function="sigmoid",
        moe_router_load_balancing_type=balancing,
        moe_router_enable_expert_bias=balancing == "global_aux_loss",
        moe_aux_loss_coeff=0.2 if balancing == "global_aux_loss" else 0.0,
        moe_z_loss_coeff=0.1,
        calculate_per_token_loss=False,
        cuda_graph_scope=None,
        layer_by_layer_recompute_group_size=group_size,
    )

    class ExpertLayer(nn.Module):
        def __init__(self, layer_number):
            super().__init__()
            self.router = router_module.TopKRouter(config, pg_collection)
            self.router.set_layer_number(layer_number)
            self.experts = nn.ModuleList(nn.Linear(4, 4) for _ in range(4))

        def forward(self, hidden_states):
            probs, _ = self.router(hidden_states.unsqueeze(1))
            expert_outputs = torch.stack([expert(hidden_states) for expert in self.experts], dim=1)
            return (probs.unsqueeze(-1) * expert_outputs).sum(dim=1)

    torch.manual_seed(1234)
    model = _Model(config)
    model.layers = nn.ModuleList(ExpertLayer(i + 1) for i in range(config.num_layers))
    baseline = deepcopy(model)
    batches = [torch.tensor(ids) for ids in ((1, 2), (3, 4, 5, 6), (5, 7))]
    tracker = MoEMetricsTracker()
    monkeypatch.setattr(router_module, "get_moe_metrics_tracker", lambda: tracker)
    monkeypatch.setattr(router_module.MoEAuxLossAutoScaler, "main_loss_backward_scale", None)

    baseline_losses = []
    data = iter(enumerate(batches))
    for _ in batches:
        output, loss_func = _forward_step(data, baseline)
        loss, _ = forward_step_calc_loss(
            baseline,
            output,
            loss_func,
            baseline.config,
            None,
            False,
            len(batches),
            baseline_losses,
            cp_group_size=1,
            is_last_stage=True,
        )
        loss.backward()
    expected_metrics = {name: metric.values.clone() for name, metric in tracker.metrics.items()}
    tracker = MoEMetricsTracker()
    losses = layer_by_layer_forward_backward_no_pipelining(
        forward_step_func=_forward_step,
        data_iterator=iter(enumerate(batches)),
        model=model,
        num_microbatches=len(batches),
        seq_length=4,
        micro_batch_size=1,
        pg_collection=pg_collection,
    )

    torch.testing.assert_close(losses, baseline_losses)
    torch.testing.assert_close(
        {name: metric.values for name, metric in tracker.metrics.items()}, expected_metrics
    )
    torch.testing.assert_close(dict(model.named_buffers()), dict(baseline.named_buffers()))
    for actual, expected in zip(model.parameters(), baseline.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad, atol=1e-7, rtol=1e-5)
    for module in (model, baseline):
        torch.optim.SGD(module.parameters(), lr=0.1).step()
    torch.testing.assert_close(model.state_dict(), baseline.state_dict())


@pytest.mark.parametrize("recompute,group_size", [
    ("full", 2), ("full", 4), ("attention", 1), ("mlp", 1), ("attention-mlp", 1),
])
def test_layer_by_layer_checkpoint_policies_preserve_rng_and_gradients(recompute, group_size):
    class Layer(nn.Module):
        _nvtx_fwd_label = "test layer forward"
        _nvtx_bwd_label = "test layer backward"

        def __init__(self):
            super().__init__()
            self.attention = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.2))
            self.mlp = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.3))
            self.calls = Counter()

        def _forward_attention(self, hidden_states):
            self.calls["attention"] += 1
            return self.attention(hidden_states), None

        def _forward_mlp(self, hidden_states, *args, **kwargs):
            self.calls["mlp"] += 1
            return self.mlp(hidden_states)

        def forward(self, hidden_states, **kwargs):
            return TransformerLayer.forward(self, hidden_states, **kwargs)[0]

    torch.manual_seed(712)
    model = _Model()
    model.layers = nn.ModuleList(Layer() for _ in range(3))
    model.config.layer_by_layer_recompute = recompute
    model.config.layer_by_layer_recompute_group_size = group_size
    reference = deepcopy(model)
    batches = [torch.tensor(ids) for ids in ((1, 2), (3, 4, 5), (6,))]
    group = SimpleNamespace(size=lambda: 1)
    pg_collection = SimpleNamespace(tp=None, pp=group, cp=group)

    torch.manual_seed(902)
    reference_plans, loss_funcs = zip(*[
        _forward_step(iter(((mb, tokens),)), reference, return_schedule_plan=True)
        for mb, tokens in enumerate(batches)
    ])
    # Match original forward layer order for dropout while retaining a normal graph.
    values = [plan.preprocess() for plan in reference_plans]
    for layer_index in range(len(reference.layers)):
        values = [plan.forward_layer(layer_index, value) for plan, value in zip(reference_plans, values)]
    expected_metrics, expected_losses = [], []
    for plan, value, loss_func in zip(reference_plans, values, loss_funcs):
        loss, _ = forward_step_calc_loss(
            reference,
            plan.postprocess(value),
            loss_func,
            reference.config,
            None,
            False,
            len(batches),
            expected_metrics,
            cp_group_size=1,
            is_last_stage=True,
        )
        expected_losses.append(reference.config.grad_scale_func(loss))
    torch.autograd.backward(expected_losses)
    expected_rng = torch.get_rng_state()

    torch.manual_seed(902)
    actual_metrics = layer_by_layer_forward_backward_no_pipelining(
        forward_step_func=_forward_step,
        data_iterator=iter(enumerate(batches)),
        model=model,
        num_microbatches=len(batches),
        seq_length=3,
        micro_batch_size=1,
        pg_collection=pg_collection,
    )
    torch.testing.assert_close(actual_metrics, expected_metrics)
    torch.testing.assert_close(torch.get_rng_state(), expected_rng)
    for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad, atol=1e-7, rtol=1e-5)

    for index, layer in enumerate(model.layers):
        prefix_replay = index + 1 < min((index // group_size + 1) * group_size, len(model.layers))
        for part in ("attention", "mlp"):
            if group_size > 1:
                expected_calls = 2 + int(prefix_replay)
            else:
                expected_calls = 1 + int(recompute in (part, "attention-mlp"))
            assert layer.calls[part] == len(batches) * expected_calls


def test_layer_by_layer_selective_reads_live_fsdp_weight_views(monkeypatch):
    model = _Model()
    model.config.layer_by_layer_recompute = "selective"
    model.config.recompute_granularity = "selective"
    baseline = deepcopy(model)
    current_weights = {
        param: param.detach().clone() for layer in model.layers for param in layer.parameters()
    }

    class RebindingFSDP:
        ddp_config = SimpleNamespace(fsdp_layer_by_layer_overlap_cpu_optimizer=False)
        layer_by_layer_cpu_optimizer = False
        param_and_grad_buffer = SimpleNamespace()

        def _replace_param_with_raw_if_needed(self):
            pass

        def pre_backward(self):
            pass

        def post_backward(self):
            pass

        @contextmanager
        def layer_by_layer_unit(self, unit, *, backward, **_):
            if backward:
                for param in unit.parameters():
                    param.data = current_weights[param].clone()
            try:
                yield
            finally:
                if not backward:
                    # The gathered slot can be overwritten by the next layer.
                    for param in unit.parameters():
                        param.data.fill_(100)

    fsdp = RebindingFSDP()
    monkeypatch.setattr(schedules, "find_megatron_fsdp", lambda module: fsdp if module is model else None)
    batches = [torch.tensor(ids) for ids in ((1, 2), (3, 4, 5), (6,))]
    group = SimpleNamespace(size=lambda: 1)
    pg_collection = SimpleNamespace(tp=None, pp=group, cp=group)

    actual_losses = layer_by_layer_forward_backward_no_pipelining(
        forward_step_func=_forward_step,
        data_iterator=iter(enumerate(batches)),
        model=model,
        num_microbatches=len(batches),
        seq_length=3,
        micro_batch_size=1,
        pg_collection=pg_collection,
    )
    expected_losses = []
    data = iter(enumerate(batches))
    for _ in batches:
        output, loss_func = _forward_step(data, baseline)
        loss, _ = forward_step_calc_loss(
            baseline,
            output,
            loss_func,
            baseline.config,
            None,
            False,
            len(batches),
            expected_losses,
            cp_group_size=1,
            is_last_stage=True,
        )
        baseline.config.grad_scale_func(loss).backward()
    torch.testing.assert_close(actual_losses, expected_losses)
    for actual, expected in zip(model.parameters(), baseline.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, expected.grad, atol=1e-7, rtol=1e-5)


@pytest.fixture
def cuda_device():
    if not torch.cuda.is_available():
        pytest.skip("Megatron activation checkpointing requires CUDA RNG state")
    with torch.cuda.device(int(os.environ.get("LOCAL_RANK", "0"))):
        yield torch.device("cuda", torch.cuda.current_device())


@pytest.mark.parametrize("policy", ["lazy", "greedy"])
def test_layer_by_layer_grouped_cpu_offload_saves_only_boundaries(cuda_device, monkeypatch, policy):
    model = _Model()
    model.layers.append(nn.Linear(4, 4))
    model.config.num_layers = len(model.layers)
    model.to(cuda_device)
    reference = deepcopy(model)
    model.config.layer_by_layer_activation_offload = True
    model.config.layer_by_layer_activation_policy = policy
    model.config.layer_by_layer_recompute_group_size = 2

    batches = [torch.tensor(ids, device=cuda_device) for ids in ((1, 2), (3, 4, 5), (6,))]
    group = SimpleNamespace(size=lambda: 1)
    pg_collection = SimpleNamespace(tp=None, pp=group, cp=group)
    offload = fine_grained_activation_offload.LayerByLayerActivationOffload
    offload_to_host = offload._offload_to_host
    saved = Counter()

    def track_offload(manager, tensor, name):
        saved[name.split()[0]] += 1
        return offload_to_host(manager, tensor, name)

    monkeypatch.setattr(offload, "_offload_to_host", track_offload)

    def run(schedule, module):
        return schedule(
            forward_step_func=_forward_step,
            data_iterator=iter(enumerate(batches)),
            model=module,
            num_microbatches=len(batches),
            seq_length=3,
            micro_batch_size=1,
            pg_collection=pg_collection,
        )

    losses = run(layer_by_layer_forward_backward_no_pipelining, model)
    expected_losses = run(forward_backward_no_pipelining, reference)
    assert saved == dict.fromkeys(("transformer.0", "transformer.2", "output"), len(batches))
    torch.testing.assert_close(losses, expected_losses)
    for param, ref_param in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(param.grad, ref_param.grad)


@pytest.mark.parametrize("policy", ["lazy", "greedy"])
def test_layer_by_layer_checkpoint_reloads_only_the_current_group(monkeypatch, policy):
    class Stream:
        def wait_event(self, event):
            assert event.recorded

        def wait_stream(self, stream):
            assert isinstance(stream, Stream)

    class Event:
        def __init__(self):
            self.recorded = False

        def record(self, stream):
            assert isinstance(stream, Stream)
            self.recorded = True

    class Tensor:
        is_cuda = True
        device = torch.device("cuda")

        def __init__(self, value):
            self.value = value

        def numel(self):
            return 1

        def detach(self):
            return self

        def is_set_to(self, other):
            return self is other

        def record_stream(self, stream):
            assert isinstance(stream, Stream)

    hooks = []
    saved, reloaded = [], []

    def capture_hooks(pack, unpack):
        hooks.append((pack, unpack))
        return nullcontext()

    def copy_to_cpu(tensor, *, pin_memory):
        assert pin_memory
        saved.append(tensor.value)
        return tensor.value

    def copy_to_device(device, host, *, non_blocking):
        assert device.type == "cuda" and non_blocking
        reloaded.append(host)
        return Tensor(host)

    manager = SimpleNamespace(d2h_stream=Stream(), h2d_stream=Stream())
    monkeypatch.setattr(
        fine_grained_activation_offload.PipelineOffloadManager, "get_instance", lambda: manager
    )
    monkeypatch.setattr(fine_grained_activation_offload, "saved_tensors_hooks", capture_hooks)
    monkeypatch.setattr(fine_grained_activation_offload, "_copy_tensor_to_cpu", copy_to_cpu)
    monkeypatch.setattr(fine_grained_activation_offload, "_copy_tensor_to_device", copy_to_device)
    monkeypatch.setattr(torch.cuda, "current_stream", Stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    monkeypatch.setattr(torch.cuda.nvtx, "range", nullcontext)

    offload = fine_grained_activation_offload.LayerByLayerActivationOffload(policy=policy)
    greedy = policy == "greedy"
    decoder_tags = []
    for mb in range(3):
        tensor = Tensor(mb)
        offload.prime(0, "transformer.0", microbatch=mb, tensor=tensor)
        assert saved == list(range(mb + int(greedy)))
        with offload.checkpoint(0, "transformer.0", microbatch=mb):
            pack_decoder, unpack = hooks[-1]
            decoder_tags.append(pack_decoder(tensor))
            assert saved == list(range(mb + int(greedy)))
        assert saved == list(range(mb + 1))
    assert decoder_tags == [(0, 0, 0), (1, 0, 0), (2, 0, 0)]
    output_tags = []
    for mb in range(3):
        with offload.checkpoint(1, "output", microbatch=mb):
            pack_output, _ = hooks[-1]
            output_tags.append(pack_output(Tensor(10 + mb)))
    assert output_tags == [(0, 1, 0), (1, 1, 0), (2, 1, 0)]
    assert saved == [0, 1, 2, 10, 11, 12]
    assert not reloaded

    with offload.backward_group(1):
        assert reloaded == [12]
        with pytest.raises(RuntimeError, match="outside its backward"):
            unpack(decoder_tags[0])
        assert unpack(output_tags[0]).value == 10
        assert reloaded == [12, 11, 10]
        assert [unpack(tag).value for tag in reversed(output_tags[1:])] == [12, 11]

    with offload.backward_group(0):
        assert reloaded == [12, 11, 10, 2]
        assert unpack(decoder_tags[2]).value == 2
        assert reloaded == [12, 11, 10, 2, 1]
        assert unpack(decoder_tags[1]).value == 1
        assert reloaded == [12, 11, 10, 2, 1, 0]
        assert unpack(decoder_tags[0]).value == 0


@pytest.fixture
def nvme_operations(monkeypatch):
    operations = []

    def allocate_file(fd, offset, size):
        assert os.fstat(fd).st_size == offset
        os.ftruncate(fd, offset + size)
        operations.append(("reserve", (offset, size)))

    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(os, "posix_fallocate", allocate_file, raising=False)
    return operations


@pytest.fixture
def mock_nvme_aio(monkeypatch, nvme_operations):
    from weakref import WeakValueDictionary

    from megatron.core.distributed.fsdp.src.megatron_fsdp.storage_queue import NativeStorageQueue

    monkeypatch.setattr(NativeStorageQueue, "_queues", WeakValueDictionary())

    def create_worker():
        return object()

    def submit(_worker, array, filename, write, offset):
        buffer = memoryview(array)
        assert offset % 4096 == 0 and buffer.nbytes % 4096 == 0
        assert ctypes.addressof(ctypes.c_char.from_buffer(buffer)) % os.sysconf("SC_PAGE_SIZE") == 0
        path = Path(filename)
        assert offset + buffer.nbytes <= path.stat().st_size
        operation = "write" if write else "read"
        nvme_operations.append((f"submit_{operation}", (path, offset)))
        return operation, buffer, path, offset

    def wait(request):
        operation, buffer, path, offset = request
        with path.open("r+b" if operation == "write" else "rb") as file:
            file.seek(offset)
            if operation == "write":
                file.write(buffer)
            else:
                assert file.readinto(buffer) == buffer.nbytes
        nvme_operations.append((operation, (path, offset)))

    monkeypatch.setitem(
        sys.modules,
        "megatron_nvme_aio",
        SimpleNamespace(create_worker=create_worker, submit=submit, wait=wait),
    )
    return nvme_operations


@pytest.fixture
def mock_deepspeed_aio(monkeypatch, nvme_operations):
    class AioHandle:
        def __init__(self, **kwargs):
            assert kwargs == {
                "block_size": 128 * 1024,
                "queue_depth": 64,
                "single_submit": False,
                "overlap_events": True,
                "intra_op_parallelism": 1,
            }
            self.pending = None

        def _submit(self, operation, buffer, filename, offset):
            assert self.pending is None and offset % 4096 == 0
            assert buffer.data_ptr() % os.sysconf("SC_PAGE_SIZE") == 0
            assert buffer.numel() % 4096 == 0
            path = Path(filename)
            assert offset + buffer.numel() <= path.stat().st_size
            nvme_operations.append((f"submit_{operation}", (path, offset)))
            self.pending = (operation, buffer, path, offset)
            return 0

        def async_pwrite(self, buffer, filename, offset):
            return self._submit("write", buffer, filename, offset)

        def async_pread(self, buffer, filename, offset):
            return self._submit("read", buffer, filename, offset)

        def wait(self):
            operation, buffer, path, offset = self.pending
            with path.open("r+b" if operation == "write" else "rb") as file:
                file.seek(offset)
                if operation == "write":
                    file.write(memoryview(buffer.numpy()))
                else:
                    data = bytearray(file.read(buffer.numel()))
                    buffer.copy_(torch.frombuffer(data, dtype=torch.uint8))
            nvme_operations.append((operation, (path, offset)))
            self.pending = None
            return 1

    module = SimpleNamespace(aio_handle=AioHandle)
    builder = SimpleNamespace(load=lambda: module)
    monkeypatch.setitem(
        sys.modules, "deepspeed.ops.op_builder", SimpleNamespace(AsyncIOBuilder=lambda: builder)
    )
    return nvme_operations


def test_async_activation_swap_waits_for_dma_and_owns_read_buffer(
    tmp_path, monkeypatch, mock_nvme_aio
):
    allocate = torch.empty

    def allocate_on_cpu(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return allocate(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", allocate_on_cpu)
    monkeypatch.setattr(torch.cuda.nvtx, "range", lambda label: nullcontext())
    module = fine_grained_activation_offload
    swap = module._LayerByLayerNVMeActivations(str(tmp_path))
    d2h_done = Event()
    writer_waiting = Event()

    def wait_for_d2h():
        writer_waiting.set()
        assert d2h_done.wait(timeout=5)

    source = torch.arange(4, dtype=torch.float32)
    readiness = SimpleNamespace(synchronize=wait_for_d2h)
    h2d_waits = []
    copied = SimpleNamespace(synchronize=lambda: h2d_waits.append("h2d"))

    try:
        saved = swap.queue_write((0, 0, 0), module._HostActivation(source.device, source, readiness))
        assert writer_waiting.wait(timeout=5)
        assert not saved.done()
        assert not any(op == "submit_write" for op, _ in mock_nvme_aio)
        d2h_done.set()
        assert saved.result(timeout=5).offset == 0

        value = swap.reload(
            saved, copy_to_device=lambda device, host: module._DeviceActivation(host.clone(), copied)
        )
        torch.testing.assert_close(value, source)
        assert not h2d_waits
        torch.testing.assert_close(swap.reload(saved), source)
        assert h2d_waits == ["h2d"]
    finally:
        d2h_done.set()
        swap.close()


def test_next_nvme_group_is_read_before_restore(tmp_path, monkeypatch, mock_nvme_aio):
    allocate = torch.empty

    def allocate_on_cpu(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return allocate(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", allocate_on_cpu)
    monkeypatch.setattr(torch.cuda, "Event", lambda: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range", lambda label: nullcontext())
    module = fine_grained_activation_offload
    swap = module._LayerByLayerNVMeActivations(str(tmp_path))

    def build_group(group_id, sources):
        stage = {}
        for microbatch, source in enumerate(sources):
            tag = (microbatch, group_id, 0)
            request = swap.queue_write(
                tag, module._HostActivation(source.device, source, SimpleNamespace(synchronize=lambda: None))
            )
            request.result(timeout=5)
            stage[microbatch] = module.OffloadTensorGroup(str(tag))
            stage[microbatch].push_tensor(tag, request)
        return stage

    h2d_waits = []
    copied = SimpleNamespace(synchronize=lambda: h2d_waits.append("h2d"))
    try:
        source = torch.arange(4, dtype=torch.float32)
        current = build_group(2, [source, source + 1])
        successor = build_group(0, [source + 2, source + 3])
        swap.prefetch_group(current)
        assert len(swap._group_reads) == 2
        for _, request in swap._group_reads.values():
            request.result(timeout=5)
        assert sum(operation == "read" for operation, _ in mock_nvme_aio) == 2
        for microbatch in reversed(range(2)):
            result = swap.reload(
                current[microbatch].pop_tensor((microbatch, 2, 0)),
                copy_to_device=lambda device, host: module._DeviceActivation(host.clone(), copied),
            )
            torch.testing.assert_close(result, source + microbatch)
        assert sum(operation == "read" for operation, _ in mock_nvme_aio) == 2
        assert not h2d_waits
        swap.prefetch_group(successor)
        assert h2d_waits == ["h2d", "h2d"]
    finally:
        swap.close()


@pytest.mark.parametrize("backend", ["native", "deepspeed"])
def test_layer_by_layer_nvme_defers_write_wait(tmp_path, monkeypatch, request, backend):
    operations = request.getfixturevalue(
        "mock_nvme_aio" if backend == "native" else "mock_deepspeed_aio"
    )
    allocate = torch.empty
    nvtx_ranges = []

    def allocate_on_cpu(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return allocate(*args, **kwargs)

    def record_nvtx_range(label):
        nvtx_ranges.append(label)
        return nullcontext()

    monkeypatch.setattr(torch, "empty", allocate_on_cpu)
    monkeypatch.setattr(torch.cuda.nvtx, "range", record_nvtx_range)
    offload = fine_grained_activation_offload._LayerByLayerNVMeActivations(
        str(tmp_path), backend=backend
    )
    first = torch.arange(2050, dtype=torch.bfloat16).view(2, 1025).t()
    second = torch.tensor(17, dtype=torch.int64)
    try:
        offload.swap.reserve((4 if backend == "native" else 3) * 4096)
        saved_first = offload.offload((0, 0, 0), first)
        if backend == "deepspeed":
            assert [name for name, _ in operations] == ["reserve", "submit_write"]
        saved_second = offload.offload((1, 0, 0), second)
        assert [name for name, _ in operations[1:3]] == ["submit_write", "write"]
        assert (saved_first.offset, saved_second.offset) == (0, 8192)

        # Prefetch an already written region while the second write is outstanding.
        stage = {0: SimpleNamespace(_tensors={(0, 0, 0): saved_first})}
        offload.prefetch(stage)
        if backend == "deepspeed":
            assert operations[-1][0] == "submit_read"

        # A demand read of the other key waits for its own write, then leaves the
        # prefetched data available for the first activation without rereading it.
        torch.testing.assert_close(offload.reload(saved_second), second)
        if backend == "deepspeed":
            assert [name for name, _ in operations[-4:]] == ["read", "write", "submit_read", "read"]
        else:
            assert [region[1] for name, region in operations if name == "read"] == [0, 8192]
        events = list(operations)
        torch.testing.assert_close(offload.reload(saved_first), first)
        assert operations == events

        # A queued write still owns its pinned buffer when the step exits.
        offload.offload((2, 3, 4), second)
        offload.prefetch(stage)
    finally:
        offload.close()
    if backend == "deepspeed":
        assert [name for name, _ in operations[-4:]] == ["submit_write", "submit_read", "write", "read"]
    else:
        assert [region[1] for name, region in operations if name == "read"] == [0, 8192, 0]
    reservations = [region for name, region in operations if name == "reserve"]
    if backend == "native":
        assert reservations == [(0, 4 * 4096)]
    else:
        assert reservations == [(0, 3 * 4096), (3 * 4096, 4096)]
        assert [
            name for name in nvtx_ranges if name.startswith("DeepSpeed AIO wait activation write ")
        ] == [
            "DeepSpeed AIO wait activation write micro-batch 0 transformer 0 tensor 0",
            "DeepSpeed AIO wait activation write micro-batch 1 transformer 0 tensor 0",
            "DeepSpeed AIO wait activation write micro-batch 2 transformer 3 tensor 4",
        ]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("backend", ["native", "deepspeed"])
def test_layer_by_layer_nvme_reuses_file_and_handles(tmp_path, monkeypatch, request, backend):
    operations = request.getfixturevalue(
        "mock_nvme_aio" if backend == "native" else "mock_deepspeed_aio"
    )
    allocate = torch.empty

    def allocate_on_cpu(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return allocate(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", allocate_on_cpu)
    monkeypatch.setattr(torch.cuda.nvtx, "range", nullcontext)
    model = nn.Module()
    handles = None
    inode = None
    slots = None
    for value in (11, 29):
        first = torch.tensor(value)
        second = torch.tensor(-value)
        with closing(
            fine_grained_activation_offload.LayerByLayerActivationOffload(
                nvme_path=str(tmp_path), nvme_backend=backend, model=model
            )
        ) as step:
            current_handles = (ref(step._nvme.swap._reader), ref(step._nvme.swap._writer))
            if handles is None:
                handles = current_handles
            assert current_handles == handles
            step.reserve_nvme((_CudaTensor(first),), num_groups=2)
            (file,) = tmp_path.glob("*/activations.bin")
            if inode is None:
                inode = file.stat().st_ino
            assert file.stat().st_ino == inode
            assert file.stat().st_size == 8192
            saved_first = step._nvme.offload((0, 0, 0), first)
            saved_second = step._nvme.offload((0, 1, 0), second)
            assert (saved_first.offset, saved_second.offset) == (0, 4096)
            torch.testing.assert_close(step._nvme.reload(saved_second), second)
            torch.testing.assert_close(step._nvme.reload(saved_first), first)
            current_slots = {name: ref(slot) for name, slot in step._nvme._slots.items()}
            if slots is None:
                slots = current_slots
            assert current_slots == slots
        assert file.stat().st_size == 8192
        assert all(handle() is not None for handle in handles)

    reservations = [region for name, region in operations if name == "reserve"]
    assert reservations == [(0, 8192)]
    fine_grained_activation_offload.release_layer_by_layer_activation_aio(model)
    assert all(handle() is None for handle in handles)
    assert all(slot() is None for slot in slots.values())
    assert not list(tmp_path.iterdir())


def test_layer_by_layer_native_drains_read_when_write_fails(tmp_path, monkeypatch, mock_nvme_aio):
    allocate = torch.empty

    def allocate_on_cpu(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return allocate(*args, **kwargs)

    extension = sys.modules["megatron_nvme_aio"]
    wait = extension.wait

    def fail_second_write(request):
        operation, _, _, offset = request
        if operation == "write" and offset == 4096:
            raise OSError("failed NVMe write")
        wait(request)

    monkeypatch.setattr(torch, "empty", allocate_on_cpu)
    monkeypatch.setattr(torch.cuda.nvtx, "range", nullcontext)
    monkeypatch.setattr(extension, "wait", fail_second_write)
    model = nn.Module()
    value = torch.tensor(7)
    with (
        pytest.raises(OSError, match="failed NVMe write"),
        closing(
            fine_grained_activation_offload.LayerByLayerActivationOffload(
                nvme_path=str(tmp_path), model=model
            )
        ) as step,
    ):
        step.reserve_nvme((_CudaTensor(value),), num_groups=2)
        saved = step._nvme.offload((0, 0, 0), value)
        step._nvme.offload((0, 1, 0), value)
        step._nvme.prefetch({0: SimpleNamespace(_tensors={(0, 0, 0): saved})})
    assert [name for name, _ in mock_nvme_aio if name.endswith("read")] == ["submit_read", "read"]
    assert not list(tmp_path.iterdir())


def test_layer_by_layer_rdma_cached_activation_releases_on_model_gc(tmp_path, monkeypatch):
    from megatron.core.pipeline_parallel import rdma_ssd

    closed = []
    region = SimpleNamespace(close=lambda: closed.append(True))
    client = SimpleNamespace(allocate=lambda size: region)
    monkeypatch.setattr(rdma_ssd, "rdma_ssd_client", lambda: client)
    model = nn.Module()
    with closing(
        fine_grained_activation_offload.LayerByLayerActivationOffload(
            nvme_path=str(tmp_path), nvme_backend="rdma", model=model
        )
    ):
        pass
    assert not closed
    del model
    gc.collect()
    assert closed == [True]


def test_layer_by_layer_nvme_uses_separate_reusable_slots(tmp_path, monkeypatch, mock_nvme_aio):
    values = [
        torch.arange(2050, dtype=torch.bfloat16).view(2, 1025).t(),
        torch.tensor(17, dtype=torch.int64),
    ]
    observed_slots = {"d2h": [], "h2d": []}
    pinned_slots = []
    read_buffers = []
    allocate = torch.empty
    copy = torch.Tensor.copy_
    submit = sys.modules["megatron_nvme_aio"].submit

    def track_submit(worker, buffer, path, write, offset):
        if not write:
            read_buffers.append((ctypes.addressof(ctypes.c_char.from_buffer(buffer)), buffer.nbytes))
        return submit(worker, buffer, path, write, offset)

    def allocate_on_cpu(*args, pin_memory=False, **kwargs):
        # Exercise the byte views without requiring a CUDA allocator.
        tensor = allocate(*args, **kwargs)
        if pin_memory:
            assert tensor.device.type == "cpu" and tensor.dtype == torch.uint8
            pinned_slots.append((tensor.data_ptr(), tensor.numel()))
        return tensor

    def copy_to_host(host, tensor, *, non_blocking=False):
        if isinstance(tensor, _CudaTensor):
            assert not non_blocking
            observed_slots["d2h"].append(host.data_ptr())
            mock_nvme_aio.append(("d2h", host.shape))
            tensor = tensor.data
        return copy(host, tensor, non_blocking=non_blocking)

    def copy_to_device(device, host, *, non_blocking):
        assert device.type == "cuda" and not non_blocking
        observed_slots["h2d"].append(host.data_ptr())
        mock_nvme_aio.append(("h2d", host.shape))
        return host.clone()

    hooks = []

    def capture_hooks(pack, unpack):
        hooks.append((pack, unpack))
        return nullcontext()

    monkeypatch.setattr(torch, "empty", allocate_on_cpu)
    monkeypatch.setattr(torch.Tensor, "copy_", copy_to_host)
    monkeypatch.setattr(sys.modules["megatron_nvme_aio"], "submit", track_submit)
    monkeypatch.setattr(torch.cuda, "Event", object)
    monkeypatch.setattr(torch.cuda.nvtx, "range", nullcontext)
    monkeypatch.setattr(fine_grained_activation_offload, "saved_tensors_hooks", capture_hooks)
    monkeypatch.setattr(fine_grained_activation_offload, "_copy_tensor_to_device", copy_to_device)

    offload = fine_grained_activation_offload.LayerByLayerActivationOffload(nvme_path=str(tmp_path))
    offload.reserve_nvme(tuple(map(_CudaTensor, values)), num_groups=1)
    tags = []
    for mb, tensor in enumerate(values):
        with offload.checkpoint(0, "transformer.0", microbatch=mb):
            pack, unpack = hooks[-1]
            tags.append(pack(_CudaTensor(tensor)))
            empty = _CudaTensor(torch.empty(0))
            assert pack(empty) is empty
    assert [name for name, _ in mock_nvme_aio if name in ("reserve", "d2h")] == [
        "reserve", "d2h", "d2h",
    ]
    with offload.backward_group(0):
        for tag, expected in zip(tags, values, strict=True):
            torch.testing.assert_close(unpack(tag), expected)
    written = [region for name, region in mock_nvme_aio if name == "write"]
    assert written == [region for name, region in mock_nvme_aio if name == "read"]
    (file,) = tmp_path.glob("mfsdp-rank0-*/activations.bin")
    assert written == [(file, 0), (file, 8192)]
    assert len(set(observed_slots["d2h"])) == len(set(observed_slots["h2d"])) == 1
    forward, backward = pinned_slots
    write_ptr = observed_slots["d2h"][0]
    assert write_ptr % os.sysconf("SC_PAGE_SIZE") == 0
    assert forward[0] <= write_ptr <= forward[0] + forward[1] - 8192
    read_ptr = observed_slots["h2d"][0]
    assert read_ptr % os.sysconf("SC_PAGE_SIZE") == 0
    assert backward[0] <= read_ptr <= backward[0] + backward[1] - 8192
    assert read_buffers == [(read_ptr, 8192), (read_ptr, 4096)]
    offload.close()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("activation_tier", "policy"),
    [("gpu", "lazy"), ("cpu", "lazy"), ("cpu", "greedy"), ("nvme", "lazy"), ("nvme_deepspeed", "lazy")],
)
def test_layer_by_layer_schedule_matches_no_pipeline_update(
    cuda_device, monkeypatch, tmp_path, request, activation_tier, policy
):
    layer_major = get_forward_backward_func(pp_size=1, layer_by_layer=True)
    microbatch_major = get_forward_backward_func(pp_size=1)
    assert layer_major is layer_by_layer_forward_backward_no_pipelining
    assert microbatch_major is forward_backward_no_pipelining

    model = _Model().to(cuda_device)
    activation_offload = activation_tier != "gpu"
    model.config.layer_by_layer_activation_offload = activation_tier == "cpu"
    model.config.layer_by_layer_activation_policy = policy
    if activation_tier.startswith("nvme"):
        if activation_tier == "nvme_deepspeed":
            nvme_operations = request.getfixturevalue("mock_deepspeed_aio")
            model.config.layer_by_layer_activation_nvme_backend = "deepspeed"
        else:
            nvme_operations = request.getfixturevalue("mock_nvme_aio")
        model.config.layer_by_layer_activation_nvme_path = str(tmp_path)
    baseline = _Model().to(cuda_device)
    baseline.load_state_dict(model.state_dict())
    batches = [torch.tensor(ids, device=cuda_device) for ids in ((1, 2), (3, 4, 5), (6,))]
    num_tokens = sum(batch.numel() for batch in batches)
    microbatches = range(len(batches))
    layer_indices = range(len(model.layers))
    replay_order = tuple(reversed(microbatches)) if activation_offload else tuple(microbatches)
    single_rank_group = SimpleNamespace(size=lambda: 1)
    pg_collection = SimpleNamespace(tp=None, pp=single_rank_group, cp=single_rank_group)
    finalized = []
    accumulations = []
    nvtx_events = []
    original_boundaries = []
    restored_boundaries = 0
    for name, param in model.named_parameters():
        param.register_post_accumulate_grad_hook(lambda _, name=name: accumulations.append(name))

    copy_to_cpu = fine_grained_activation_offload._copy_tensor_to_cpu
    copy_to_device = fine_grained_activation_offload._copy_tensor_to_device
    nvme_offload = fine_grained_activation_offload._LayerByLayerNVMeActivations.offload

    def track_copy_to_cpu(tensor, *, pin_memory, cpu_tensor_pool=None):
        packed = copy_to_cpu(tensor, pin_memory=pin_memory, cpu_tensor_pool=cpu_tensor_pool)
        assert tensor.is_cuda and packed.device.type == "cpu" and packed.is_pinned()
        assert packed.shape == tensor.shape and packed.dtype == tensor.dtype
        original_boundaries.append(StorageWeakRef(tensor.untyped_storage()))
        return packed

    def track_copy_to_device(device, packed, *, non_blocking):
        nonlocal restored_boundaries
        assert device.type == "cuda" and packed.is_pinned()
        if restored_boundaries == 0:
            assert all(storage.expired() for storage in original_boundaries)
        restored_boundaries += 1
        return copy_to_device(device, packed, non_blocking=non_blocking)

    def track_copy_to_nvme(offload, tag, tensor):
        original_boundaries.append(StorageWeakRef(tensor.untyped_storage()))
        return nvme_offload(offload, tag, tensor)

    monkeypatch.setattr(fine_grained_activation_offload, "_copy_tensor_to_cpu", track_copy_to_cpu)
    monkeypatch.setattr(fine_grained_activation_offload, "_copy_tensor_to_device", track_copy_to_device)
    monkeypatch.setattr(
        fine_grained_activation_offload._LayerByLayerNVMeActivations, "offload", track_copy_to_nvme
    )

    @contextmanager
    def capture_nvtx_range(name):
        nvtx_events.append(("enter", name))
        try:
            yield
        finally:
            nvtx_events.append(("exit", name))

    def capture_nvtx_start(name):
        range_id = len(nvtx_events)
        nvtx_events.append(("start", name))
        return range_id

    def capture_nvtx_end(range_id):
        event, name = nvtx_events[range_id]
        assert event == "start"
        nvtx_events.append(("end", name))

    monkeypatch.setattr(torch.cuda.nvtx, "range", capture_nvtx_range)
    monkeypatch.setattr(torch.cuda.nvtx, "range_start", capture_nvtx_start)
    monkeypatch.setattr(torch.cuda.nvtx, "range_end", capture_nvtx_end)

    def finalize(models, num_tokens, *, pg_collection, force_all_reduce):
        assert force_all_reduce
        finalized.append((models[0], num_tokens.item(), pg_collection))
        for param in models[0].parameters():
            param.grad.div_(num_tokens)

    def run(schedule, module):
        module.config.finalize_model_grads_func = finalize
        return schedule(
            forward_step_func=_forward_step,
            data_iterator=iter(enumerate(batches)),
            model=[module],
            num_microbatches=len(batches),
            seq_length=3,
            micro_batch_size=1,
            pg_collection=pg_collection,
            force_all_reduce=True,
        )

    losses = run(layer_major, model)
    expected_losses = run(microbatch_major, baseline)
    expected_boundaries = (len(model.layers) + 1) * len(batches) if activation_offload else 0
    if activation_tier == "cpu" and policy == "lazy":
        expected_boundaries -= 1
    assert len(original_boundaries) == restored_boundaries == expected_boundaries
    if activation_tier.startswith("nvme"):
        assert Counter(
            name for name, _ in nvme_operations if name in ("write", "read")
        ) == dict.fromkeys(("write", "read"), expected_boundaries)
        (file,) = tmp_path.glob("*/activations.bin")
        assert file.stat().st_size == expected_boundaries * 4096
        assert nvme_operations[0] == ("reserve", (0, expected_boundaries * 4096))
        fine_grained_activation_offload.release_layer_by_layer_activation_aio(model)
        assert not list(tmp_path.iterdir())
    assert finalized == [(model, num_tokens, pg_collection), (baseline, num_tokens, pg_collection)]
    assert model.layer_calls == [
        (layer, mb, activation_offload) for layer in layer_indices for mb in microbatches
    ] + [(layer, mb, True) for layer in reversed(layer_indices) for mb in replay_order]
    assert Counter(accumulations) == {name: 1 for name, _ in model.named_parameters()}
    expected_nvtx_events = []
    for name in ("embedding", "transformer.0", "transformer.1", "output"):
        expected_nvtx_events.append(("enter", f"forward.{name}"))
        for microbatch in range(len(batches)):
            expected_nvtx_events.extend(
                (event, f"fwd.microbatch.{microbatch}.{name}") for event in ("enter", "exit")
            )
        expected_nvtx_events.append(("exit", f"forward.{name}"))
    expected_microbatch_events = []
    for stage in ("output", "transformer.1", "transformer.0", "embedding"):
        stage_begin = ("enter", f"backward.{stage}")
        stage_end = ("exit", f"backward.{stage}")
        expected_nvtx_events.append(stage_begin)
        if stage.startswith("transformer."):
            for microbatch in replay_order:
                expected_nvtx_events.extend(
                    (event, f"recompute.microbatch.{microbatch}.{stage}")
                    for event in ("enter", "exit")
                )
        expected_nvtx_events.append(stage_end)
        for microbatch in range(len(batches)):
            name = f"bwd.microbatch.{microbatch}.{stage}"
            start, end = ("start", name), ("end", name)
            expected_microbatch_events.extend((start, end))
            assert (
                nvtx_events.index(stage_begin)
                < nvtx_events.index(start)
                < nvtx_events.index(end)
                < nvtx_events.index(stage_end)
            )
            if stage.startswith("transformer.") and not activation_offload:
                last_recompute = ("exit", f"recompute.microbatch.{len(batches) - 1}.{stage}")
                assert nvtx_events.index(last_recompute) < nvtx_events.index(start)
            elif stage.startswith("transformer."):
                replay = ("enter", f"recompute.microbatch.{microbatch}.{stage}")
                assert nvtx_events.index(start) < nvtx_events.index(replay) < nvtx_events.index(end)
    stage_events = [
        event
        for event in nvtx_events
        if event[0] in ("enter", "exit")
        and not event[1].startswith(("activation ", "DeepSpeed AIO wait activation write "))
    ]
    assert stage_events == expected_nvtx_events
    assert Counter(event for event in nvtx_events if event[0] in ("start", "end")) == Counter(
        expected_microbatch_events
    )
    expected_transfers = []
    if activation_offload:
        offloaded = [("transformer.0", mb) for mb in microbatches]
        offloaded.extend(
            ("transformer.1", mb)
            for mb in (microbatches[:-1] if activation_tier == "cpu" and policy == "lazy" else microbatches)
        )
        offloaded.extend(("output", mb) for mb in microbatches)
        for direction, boundaries in (
            ("offloading", offloaded), ("reloading", reversed(offloaded))
        ):
            for stage, mb in boundaries:
                name = f"activation {direction} {stage} microbatch={mb}"
                expected_transfers.extend((event, name) for event in ("enter", "exit"))

        for stage, mb in offloaded:
            if stage == "output":
                continue
            offload = f"activation offloading {stage} microbatch={mb}"
            if policy == "greedy":
                previous_stage = {"transformer.0": "embedding", "transformer.1": "transformer.0"}[stage]
                forward_done = ("exit", f"fwd.microbatch.{mb}.{previous_stage}")
                end = ("enter", f"fwd.microbatch.{mb}.{stage}")
            else:
                forward_done = ("exit", f"fwd.microbatch.{mb}.{stage}")
                next_forward = ("enter", f"fwd.microbatch.{mb + 1}.{stage}")
                end = next_forward if mb + 1 in microbatches else ("exit", f"forward.{stage}")
            assert (
                nvtx_events.index(forward_done)
                < nvtx_events.index(("enter", offload))
                < nvtx_events.index(("exit", offload))
                < nvtx_events.index(end)
            )
            reload_done = ("exit", f"activation reloading {stage} microbatch={mb}")
            replay_start = ("enter", f"recompute.microbatch.{mb}.{stage}")
            assert nvtx_events.index(reload_done) < nvtx_events.index(replay_start)

        for stage in ("transformer.1", "transformer.0"):
            backward_starts = [
                name
                for event, name in nvtx_events
                if event == "start" and name.endswith(f".{stage}")
            ]
            assert backward_starts == [f"bwd.microbatch.{mb}.{stage}" for mb in replay_order]
            first_replay = ("enter", f"recompute.microbatch.{len(batches) - 1}.{stage}")
            last_reload = ("enter", f"activation reloading {stage} microbatch=0")
            assert nvtx_events.index(first_replay) < nvtx_events.index(last_reload)
    assert [
        event
        for event in nvtx_events
        if event[1].startswith(("activation offloading ", "activation reloading "))
    ] == expected_transfers
    torch.testing.assert_close(losses, expected_losses)
    for param, ref_param in zip(model.parameters(), baseline.parameters(), strict=True):
        torch.testing.assert_close(param.grad, ref_param.grad)

    torch.optim.SGD(model.parameters(), lr=0.1).step()
    torch.optim.SGD(baseline.parameters(), lr=0.1).step()
    torch.testing.assert_close(model.state_dict(), baseline.state_dict())


@pytest.mark.parametrize("gradient_tier", ["cpu", "gpu", "nvme"])
def test_group_activation_uses_bounded_nvme_slots_and_the_selected_forward_path(
    tmp_path, monkeypatch, mock_nvme_aio, gradient_tier
):
    from concurrent.futures import Future

    from megatron.core.pipeline_parallel.layer_by_layer_grad_checkpoints import (
        LayerByLayerGradientCheckpoints,
    )

    module = fine_grained_activation_offload
    manager = SimpleNamespace(d2h_stream=object(), h2d_stream=object())
    monkeypatch.setattr(module.PipelineOffloadManager, "get_instance", lambda: manager)
    monkeypatch.setattr(torch.cuda.nvtx, "range", nullcontext)
    compute_stream = SimpleNamespace(record_event=object)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: compute_stream)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    allocate = torch.empty

    def allocate_on_cpu(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return allocate(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", allocate_on_cpu)
    extension = sys.modules["megatron_nvme_aio"]
    wait = extension.wait
    read_started, allow_read = Event(), Event()

    def pause_read(request):
        if request[0] == "read":
            read_started.set()
            assert allow_read.wait(timeout=5)
        wait(request)

    monkeypatch.setattr(extension, "wait", pause_read)
    offload = module.LayerByLayerActivationOffload(nvme_path=str(tmp_path), async_nvme=True)
    d2h_targets, h2d_sources = [], []
    d2h_dependencies, grad_dependencies, forward_reloads = [], [], []
    write_requests, grad_targets, completed = [], [], []

    def fake_ready(label):
        return SimpleNamespace(wait=lambda _stream: None, synchronize=lambda: completed.append(label))

    def offload_to_slot(value, name, host, dependencies):
        d2h_dependencies.append(dependencies)
        for pending in dependencies:
            if isinstance(pending, Future):
                pending.result(timeout=5)
            else:
                pending.synchronize()
        d2h_targets.append(host.data_ptr())
        host.copy_(value.data)
        return module._HostActivation(host.device, host, fake_ready(name))

    def schedule_host_reload(source, label, *, allocation_stream):
        assert allocation_stream is manager.h2d_stream
        h2d_sources.append((label, source.tensor.data_ptr()))
        return module._DeviceActivation(source.tensor.clone(), fake_ready(label))

    monkeypatch.setattr(offload, "_offload_group_to_slot", offload_to_slot)
    monkeypatch.setattr(offload, "_schedule_host_reload", schedule_host_reload)
    first = torch.arange(4, dtype=torch.float32)
    queue_write = offload._nvme.queue_write

    def track_write(*args, **kwargs):
        request = queue_write(*args, **kwargs)
        write_requests.append(request)
        return request

    monkeypatch.setattr(offload._nvme, "queue_write", track_write)

    def save_grad(host, _value, *, priority, dependencies, label):
        grad_targets.append(host.data_ptr())
        grad_dependencies.extend(dependencies)
        return fake_ready(label)

    gradient_slots = LayerByLayerGradientCheckpoints(
        tier="cpu", nvme_path=None, num_microbatches=1, copy_scheduler=SimpleNamespace(submit=save_grad)
    )

    def unblock_read(pending):
        assert read_started.wait(timeout=5)
        assert not pending.done()
        allow_read.set()

    try:
        offload.reserve_nvme((_CudaTensor(first),), num_groups=4)
        for group in range(4):
            value = _CudaTensor(first + group)
            host_or_device = offload.save_group_activation(
                group,
                0,
                value,
                gradient_checkpoints=gradient_slots,
                gradient_tier=gradient_tier,
                final=group == 3,
            )
            pending = offload.prefetch_group_forward_input(host_or_device)
            if gradient_tier == "nvme" and group == 0:
                unblock_read(pending)
            if gradient_tier == "gpu":
                assert offload.take_group_input(pending) is value
            else:
                torch.testing.assert_close(offload.take_group_input(pending), value.data)
                forward_reloads.append(pending)
        assert sum(operation == "read" for operation, _ in mock_nvme_aio) == (
            4 if gradient_tier == "nvme" else 0
        )

        head_backward = None
        for group in reversed(range(4)):
            pending = offload.prefetch_group_backward_input(group, 0)
            if gradient_tier == "cpu" and group == 3:
                head_backward = pending
            elif gradient_tier != "nvme" and not allow_read.is_set():
                unblock_read(pending)
            torch.testing.assert_close(offload.take_group_input(pending), first + group)

        if gradient_tier == "cpu":
            (shared_address,) = set(d2h_targets)
            forward_label = "activation.reload.group.x.forward"
            backward_label = "activation.reload.group.x.backward"
            assert h2d_sources[:4] == [(forward_label, shared_address)] * 4
            assert h2d_sources[4] == (backward_label, shared_address)
            del h2d_sources[:5]

            # Reusing the slot must wait for both readers of each earlier x.
            assert not d2h_dependencies[0]
            for previous, writer, dependencies in zip(
                forward_reloads[:-1], write_requests, d2h_dependencies[1:], strict=True
            ):
                assert any(dep is writer for dep in dependencies)
                assert any(dep is previous.ready for dep in dependencies)

            # The first dx reuses the head's slot after both H2D readers.
            dx = _CudaTensor(first + 100)
            dx.contiguous = lambda: dx
            gradient_slots.save(0, dx)
            assert grad_targets == [shared_address]
            assert any(dep is forward_reloads[-1].ready for dep in grad_dependencies)
            assert any(dep is head_backward.ready for dep in grad_dependencies)
            assert not any(isinstance(dep, Future) for dep in grad_dependencies)
        else:
            assert len(set(d2h_targets)) == 2
        assert len({address for _, address in h2d_sources}) == 2
        expected_writes = 3 if gradient_tier == "cpu" else 4
        expected_reads = 8 if gradient_tier == "nvme" else expected_writes
        assert sum(operation == "read" for operation, _ in mock_nvme_aio) == expected_reads
        assert sum(operation == "write" for operation, _ in mock_nvme_aio) == expected_writes
    finally:
        allow_read.set()
        offload.close()
        gradient_slots.close()


def test_group_head_checkpoint_reuses_boundary_with_torch_recomputation(monkeypatch):
    from torch.utils.checkpoint import checkpoint

    module = fine_grained_activation_offload
    manager = SimpleNamespace(d2h_stream=object(), h2d_stream=object())
    monkeypatch.setattr(module.PipelineOffloadManager, "get_instance", lambda: manager)
    with closing(module.LayerByLayerActivationOffload()) as offload:
        saved, losses = [], []
        for microbatch in range(3):
            x = torch.tensor(float(microbatch + 1), requires_grad=True)
            host = offload.save_group_activation(
                4, microbatch, x, gradient_checkpoints=None, gradient_tier="gpu", final=True
            )
            value = offload.take_group_input(offload.prefetch_group_forward_input(host))
            value = value.detach().requires_grad_()
            with offload.group_head_checkpoint(4, microbatch, value):
                losses.append(checkpoint(lambda arg: arg.cos().square(), value, use_reentrant=False))
            saved.append(value)
        with offload.backward_group(4):
            torch.autograd.backward(losses)
        assert not offload._group_inputs
        for value in saved:
            torch.testing.assert_close(value.grad, -2 * value.cos() * value.sin())


def test_group_cpu_activation_checkpoints_stay_separate_from_shared_head_slot(monkeypatch):
    module = fine_grained_activation_offload
    manager = SimpleNamespace(d2h_stream=object(), h2d_stream=object())
    monkeypatch.setattr(module.PipelineOffloadManager, "get_instance", lambda: manager)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: object())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    checkpoint = torch.arange(4, dtype=torch.float32)
    head_host = torch.empty_like(checkpoint)
    shared_marks = []
    fences = []

    def copy_to_host(value, _name, host=None):
        target = value.data.clone() if host is None else host.copy_(value.data)
        ready = SimpleNamespace(wait=lambda _stream: None, synchronize=lambda: None)
        return module._HostActivation(target.device, target, ready)

    def copy_to_device(source, _label, *, allocation_stream):
        fences.append(source.ready)
        ready = SimpleNamespace(wait=lambda _stream: None, synchronize=lambda: None)
        return module._DeviceActivation(source.tensor.clone(), ready)

    owner = SimpleNamespace(
        acquire_activation_slot=lambda mb, _: (head_host, ()),
        mark_activation_slot=lambda mb, pending: shared_marks.append(pending),
    )
    with closing(module.LayerByLayerActivationOffload()) as offload:
        monkeypatch.setattr(offload, "_offload_to_host", copy_to_host)
        monkeypatch.setattr(
            offload, "_offload_group_to_slot", lambda value, name, host, deps: copy_to_host(value, name, host)
        )
        monkeypatch.setattr(offload, "_schedule_host_reload", copy_to_device)
        for group in range(3):
            value = _CudaTensor(checkpoint + group)
            result = offload.save_group_activation(
                group, 0, value, gradient_checkpoints=owner, gradient_tier="cpu", final=group == 2
            )
            loaded = offload.prefetch_group_forward_input(result)
            if group < 2:
                assert loaded is value
            else:
                torch.testing.assert_close(offload.take_group_input(loaded), checkpoint + 2)
                assert fences[0] is shared_marks[0] and shared_marks[1] is loaded.ready
        assert len(shared_marks) == 2
        head = offload.prefetch_group_backward_input(2, 0)
        assert fences[1] is shared_marks[0] and shared_marks[2] is head.ready
        torch.testing.assert_close(offload.take_group_input(head), checkpoint + 2)
        for group in (1, 0):
            value = offload.take_group_input(offload.prefetch_group_backward_input(group, 0))
            torch.testing.assert_close(value, checkpoint + group)
        assert len(shared_marks) == 3
