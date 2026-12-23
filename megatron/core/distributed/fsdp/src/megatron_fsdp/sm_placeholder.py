# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU-resident SM reservation for the no-overlap FSDP benchmark."""

from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def load_placeholder_extension():
    """Build once per process, before any graph capture."""
    from torch.utils.cpp_extension import CUDA_HOME, load

    source = Path(__file__).with_suffix(".cu")
    return load(
        name="megatron_fsdp_sm_placeholder",
        sources=[str(source)],
        extra_ldflags=[f"-L{CUDA_HOME}/lib64/stubs", "-lcuda"],
    )


class SMPlaceholder:
    """Hold one idle CTA on each requested SM during a layer's compute."""

    def __init__(self, sms: int, device: torch.device) -> None:
        if not 0 < sms < torch.cuda.get_device_properties(device).multi_processor_count:
            raise ValueError("Reserve at least one SM and leave at least one for compute")
        self.sms = sms
        with torch.cuda.device(device):
            self.extension = load_placeholder_extension()
            self.extension.configure()
            self.idle = torch.cuda.Stream(device=device)
            # Shared by consecutive layers. The join in stop precedes the next reset.
            self.flags = torch.empty(2, dtype=torch.int32, device=device)

    @staticmethod
    def _warming_up() -> bool:
        # Eager plan sizing can synchronize the device during first-use initialization.
        # A resident CTA waiting for the post-layer hook would prevent that sync.
        from megatron.core.full_cuda_graph import FullCudaGraphWrapper

        storage = FullCudaGraphWrapper.active_plan_storage
        return storage is not None and storage.graph is None

    def start(self) -> None:
        """Gate compute on all CTA arrivals, including during graph replay."""
        if self._warming_up():
            return
        compute = torch.cuda.current_stream(self.flags.device)
        self.flags.zero_()
        self.idle.wait_stream(compute)
        self.extension.start(
            self.flags.data_ptr(), self.sms, self.idle.cuda_stream, compute.cuda_stream
        )

    def stop(self) -> None:
        """Signal release on the compute stream, then join the idle stream."""
        if self._warming_up():
            return
        self.flags[1:].fill_(1)
        torch.cuda.current_stream(self.flags.device).wait_stream(self.idle)
