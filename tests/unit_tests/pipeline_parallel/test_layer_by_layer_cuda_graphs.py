# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.pipeline_parallel.layer_by_layer_cuda_graphs import (
    LayerByLayerCudaGraphs,
    _copy_static_inputs,
)


@pytest.mark.parametrize(("level", "groups"), [(2, ((0, 1, 2),)), (3, ((0,), (1,), (2,)))])
def test_graph_boundaries(level, groups):
    graphs = LayerByLayerCudaGraphs.__new__(LayerByLayerCudaGraphs)
    graphs.level = level
    assert graphs.microbatch_groups(3) == groups
    assert graphs.microbatch_groups(3, backward=True) == tuple(
        tuple(reversed(group)) for group in reversed(groups)
    )


def test_static_input_update_preserves_address_and_validates_geometry():
    src = torch.tensor([1.0, 2.0], requires_grad=True)
    cached = torch.empty_like(src)
    address = cached.data_ptr()
    _copy_static_inputs((src, None), (cached, None))
    torch.testing.assert_close(cached, src)
    assert cached.data_ptr() == address
    assert not cached.requires_grad
    with pytest.raises(ValueError, match="shape or dtype changed"):
        _copy_static_inputs((src[:1], None), (cached, None))
    with pytest.raises(ValueError, match="metadata changed"):
        _copy_static_inputs((src, 1), (cached, None))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for graph replay")
@pytest.mark.parametrize("level", [2, 3])
def test_stage_reuses_buffers_with_fresh_inputs_and_weights(level):
    graphs = LayerByLayerCudaGraphs(level=level, warmup_steps=1, nvme=False)
    weight = torch.tensor([3.0], device="cuda")

    def compute(inputs):
        return (inputs[0] * weight,)

    try:
        graphs.finish_step()
        first = graphs.run_stage(
            ("forward", 0), (torch.tensor([2.0], device="cuda"),), (weight,), compute
        )
        graphs.run_stage(("forward", 1), (torch.tensor([0.0], device="cuda"),), (weight,), compute)
        weight.fill_(4.0)
        last = graphs.run_stage(
            ("forward", 0), (torch.tensor([5.0], device="cuda"),), (weight,), compute
        )
        graphs.finish_step()
        torch.testing.assert_close(first[0], weight.new_tensor([6.0]))
        torch.testing.assert_close(last[0], weight.new_tensor([20.0]))
        assert graphs.replay_steps == 1
        assert graphs.replays == 3
    finally:
        graphs.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for graph host nodes")
def test_iteration_orders_cpu_io_between_device_copies(tmp_path):
    graphs = LayerByLayerCudaGraphs(level=1, warmup_steps=1, nvme=True)
    host = torch.empty(1, dtype=torch.float32, pin_memory=True)
    swap = tmp_path / "activation.bin"

    def transfer():
        swap.write_bytes(host.numpy().tobytes())
        host.copy_(torch.frombuffer(bytearray(swap.read_bytes()), dtype=host.dtype))
        host.mul_(2)

    def compute(x):
        output = x.square()
        if graphs.recording_iteration:
            host.copy_(output, non_blocking=True)
            graphs.host_nodes.add(transfer)
            return host.to(output.device, non_blocking=True)
        return output * 2

    try:
        for value in (1.0, 2.0, 3.0):
            result = graphs.run_iteration(
                iter((torch.tensor([value], device="cuda"),)),
                next,
                compute,
                config=SimpleNamespace(timers=None),
                num_microbatches=1,
            )
            torch.testing.assert_close(result, result.new_tensor([value * value * 2]))
        assert graphs.replay_steps == graphs.replays == 2
    finally:
        graphs.close()
