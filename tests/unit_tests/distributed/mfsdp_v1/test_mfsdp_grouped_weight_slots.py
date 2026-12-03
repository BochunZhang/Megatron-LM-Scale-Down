# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer import MaxPoolAllocator


def test_group_weight_slots_reuse_with_padding_and_partial_group():
    buffers = {}

    def get_tensor(shape, dtype, name, mem_alloc_context=None):
        if name not in buffers:
            buffers[name] = torch.empty(shape, dtype=dtype)
        return buffers[name]

    groups = [
        SimpleNamespace(fsdp_unit_id=index, params=[torch.empty(size)], dtype=torch.float32)
        for index, size in enumerate((4, 6, 5, 8, 9))
    ]
    padded_sizes = {0: 5, 1: 7, 2: 6, 3: 9, 4: 10}
    allocator = MaxPoolAllocator(
        "group_weights",
        groups,
        memory_buffer=SimpleNamespace(get_tensor=get_tensor),
        unit_group_size=2,
    )
    allocator.reserve_slots(padded_sizes)
    allocator._assign_cuda_graph_slots()

    def allocate(index):
        return allocator.allocate(
            index, padded_sizes[index], torch.float32, torch.device("cpu")
        ).data

    first_two_groups = [allocate(index) for index in range(4)]
    assert len({tensor.data_ptr() for tensor in first_two_groups}) == 4
    with pytest.raises(RuntimeError, match="CUDA graph slot 0 is busy"):
        allocate(4)

    for index in (0, 1):
        allocator.free(index)
    partial_group = allocate(4)
    assert partial_group.data_ptr() == first_two_groups[0].data_ptr()
    assert partial_group.numel() == 10

    allocator.free(4)
    assert allocate(0).data_ptr() == first_two_groups[0].data_ptr()
