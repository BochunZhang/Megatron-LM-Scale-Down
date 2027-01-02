# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only policy tests, with no GPU or distributed initialization."""

import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pytest


def load_policy():
    path = Path(__file__).resolve().parents[4] / "megatron/core/fsdp_overlap.py"
    spec = importlib.util.spec_from_file_location("fsdp_overlap", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


policy = load_policy()


def dag():
    return [
        dict(parents=[]),
        dict(name=policy.PAIRED, parents=[0]),
        dict(name=policy.RESUME, parents=[1]),
        dict(parents=[0]),
        dict(name="before", parents=[3]),
        dict(name="gemm", parents=[4]),
        dict(name="gemm", parents=[5]),
        dict(name="consumer", parents=[6, 2]),
    ]


@pytest.mark.parametrize(
    "parked,busy,local,expected",
    [
        (121, 123, 122, "sm"),
        (100, 120, 101, "local"),
        (100, 150, 125, "global"),
        (102, 103, 102, None),
        (125, 99, 104, None),
    ],
)
def test_attribution(parked, busy, local, expected):
    times = dict(solo=100, parked=parked, busy=busy, local=local)
    samples = {k: [v, v, 10000] for k, v in times.items()}
    assert policy.classify(samples, 0.10)[0] == expected


@pytest.mark.parametrize("bad", [[1], [1, 2, 0], [1, 1, float("nan")], [1, 2, float("inf")]])
def test_reject_bad_samples(bad):
    data = dict.fromkeys(("solo", "parked", "local", "busy"), [100] * 3)
    data["busy"] = bad
    with pytest.raises(ValueError):
        policy.classify(data, 0.1)


def test_adjacent_occurrences():
    plans, edges = policy.compile_policy(dag(), {5: "local", 6: "sm"})
    assert edges == [(6, 2)]
    assert plans == {"before": [(4, 1, 0)], "gemm": [(5, 3, 1), (6, 0, 3)]}
    plans, edges = policy.compile_policy(dag(), {5: "global"})
    assert not edges
    assert plans["gemm"] == [(5, 0, 2), (6, 0, 0)]


@pytest.mark.parametrize("target", [1, 2, 3, 4, 7, 8, -1, True])
def test_reject_invalid_nodes(target):
    with pytest.raises(ValueError):
        policy.compile_policy(dag(), {target: "local"})


def test_reject_ambiguous_order():
    rows = dag()
    rows.append(dict(name="gemm", parents=[3]))
    with pytest.raises(ValueError, match="Unordered"):
        policy.compile_policy(rows, {5: "local"})
    rows = dag()
    rows[5]["partial"] = [4]
    with pytest.raises(ValueError, match="partial"):
        policy.compile_policy(rows, {5: "global"})


def test_reject_dependency_on_communication():
    rows = dag()
    rows[4]["parents"].append(2)
    with pytest.raises(ValueError, match="outside"):
        policy.compile_policy(rows, {5: "sm"})


def test_first_replay_requires_complete_exit_counts():
    controller = object.__new__(policy.OverlapController)
    controller.inventory = False
    controller._check_drain = Mock()
    controller.verify = True
    controller.active = Mock()
    controller.measure = False
    header = Mock()
    controller.tables = {"gemm": [header]}
    header.tolist.return_value = [0, 0, 2, 0]
    with pytest.raises(RuntimeError, match="retire"):
        controller.replay(Mock())
    controller.active.zero_.assert_called_once()
    header.tolist.return_value = [0, 0, 2, 2]
    controller.replay(Mock())
    assert not controller.verify


def test_multiple_sm_windows_wait_for_last_exit():
    _, edges = policy.compile_policy(dag(), {5: "sm", 6: "sm"})
    assert edges == [(5, 2), (6, 2)]


def test_calibration_replay(tmp_path, monkeypatch):
    import json
    from collections import defaultdict

    import torch

    controller = object.__new__(policy.OverlapController)
    controller.inventory = False
    controller.measure = True
    controller.config = dict(size=2, ctas=4, warps=6)
    controller.plans, controller.edges = policy.compile_policy(dag(), {5: "local"})
    controller.actions = {5: "local"}
    controller.path = tmp_path / "rank.measure.json"
    controller.spec = dict(nodes=dag())
    controller.repeats = 3
    controller.threshold = 0.1
    controller.peer = 1
    controller.step = 0
    controller.samples = {5: defaultdict(list)}
    controller.tables = {"gemm": torch.zeros(3, 4, dtype=torch.int64)}
    controller.active = torch.zeros(1)
    controller.requests = policy.PTR(123)
    controller.mc = policy.PTR(456)
    controller.driver = Mock()
    controller.driver.cuStreamWaitValue32_v2.return_value = 0
    controller.driver.cuStreamWriteValue32_v2.return_value = 0
    controller.probe_stream = Mock(cuda_stream=1)
    controller.tool = Mock()
    controller.tool.fsdpProbe.return_value = 0
    controller.tool.fsdpStop.return_value = 0
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: Mock(cuda_stream=2))
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(torch.distributed, "barrier", Mock())

    def replay():
        assert controller.active.item() == 1
        condition = (controller.step + controller.step // 5) % 5
        table = controller.tables["gemm"]
        table[0, 2:] = 2
        table[1, 2] = 100
        table[1, 3] = 100 + [100, 150, 101, 150, 102][condition]

    graph = Mock(replay=replay)
    for _ in range(15):
        controller.replay(graph)
    result = json.loads((tmp_path / "rank.measure.policy.json").read_text())
    assert result["targets"] == [{"node": 5, "action": "local"}]
    assert result["measurements"]["5"]["samples_ns"]["local"] == [102] * 3
    assert controller.tool.fsdpStop.call_count == 12
    assert controller.active.item() == 0


@pytest.mark.parametrize("enabled", [False, True])
def test_capture_precedes_instantiation_and_replay(monkeypatch, enabled):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    import torch

    monkeypatch.setitem(
        sys.modules,
        "megatron.core.tensor_parallel.random",
        SimpleNamespace(get_all_rng_states=lambda: {}),
    )
    mock_controller = Mock()
    monkeypatch.setitem(
        sys.modules,
        "megatron.core.fsdp_overlap",
        SimpleNamespace(OverlapController=lambda *args: mock_controller),
    )
    path = Path(policy.__file__).with_name("full_cuda_graph.py")
    spec = importlib.util.spec_from_file_location("full_graph", path)
    cg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cg)
    calls = []
    graph = SimpleNamespace(
        instantiate=lambda: calls.append("instantiate"), replay=lambda: calls.append("plain")
    )
    mock_controller.prepare.side_effect = lambda g: calls.append("prepare")
    mock_controller.replay.side_effect = lambda g: calls.append("controlled")
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Mock(return_value=graph))
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(torch.cuda, "graph", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", Mock())
    monkeypatch.setattr(torch.distributed, "barrier", Mock())

    def step(**kwargs):
        storage = cg.FullCudaGraphWrapper.active_plan_storage
        calls.append("capture" if storage.graph else "warmup")
        if enabled:
            storage.register_overlap("spec", 1)

    run = cg.FullCudaGraphWrapper(step)
    for _ in range(3):
        run(
            model=object(), data_iterator=None, num_microbatches=1, seq_length=1, forward_only=False
        )
    expected = (
        ["prepare", "instantiate", "controlled", "controlled"] if enabled else ["plain", "plain"]
    )
    assert calls == ["warmup", "capture", *expected]


def test_serialize_pdl_before_matching_repeated_kernels():
    rows = dag()
    for row in rows:
        row["kind"] = 0
    rows[6]["partial"] = [5]
    rows[7]["partial"] = [2]
    driver = Mock()
    driver.cuGraphRemoveDependencies_v2.return_value = 0
    driver.cuGraphAddDependencies_v2.return_value = 0
    policy._serialize_programmatic(driver, 1, range(10, 18), rows, {(5, 6): 65537})
    assert rows[6]["serialized_pdl"] == 65537 and "partial" not in rows[6]
    assert rows[7]["partial"] == [2]
    assert driver.cuGraphRemoveDependencies_v2.call_args.args[3][0] == 65537
    assert driver.cuGraphAddDependencies_v2.call_args.args[3] is None
    assert policy.compile_policy(rows, {6: "sm"})[1] == [(6, 2)]


def test_rebind_ignores_unrelated_launch_but_not_changed_target_shape():
    old = dag()
    for r in old:
        r["dims"] = [1] * 7
    new = [dict(parents=[])]
    for row in old:
        new.append(dict(row, parents=[p + 1 for p in row["parents"]]))
    assert policy._rebind(old, new, {5: "sm", 6: "local"}) == {5: 6, 6: 7}
    new[7]["dims"] = [2] * 7
    assert policy._rebind(old, new, {5: "sm", 6: "local"}) == {5: 6}
    with pytest.raises(RuntimeError, match="compatible"):
        policy._rebind(old, new, {6: "sm"})
