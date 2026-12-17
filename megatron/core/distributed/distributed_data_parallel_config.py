# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from ..utils import is_torch_min_version


@dataclass
class DistributedDataParallelConfig:
    """Configuration for DistributedDataParallel."""

    grad_reduce_in_fp32: bool = False
    """If true, reduce grads in fp32."""

    overlap_grad_reduce: bool = False
    """If true, overlap grad all-reduce / reduce-scatter with backward compute."""

    overlap_param_gather: bool = False
    """If true, overlap param all-gather with forward compute."""

    align_param_gather: bool = False
    """If true, all PP stages will launch param all-gathers simultaneously. Otherwise, each
    PP stage will independently launch as needed.
    """

    use_distributed_optimizer: bool = False
    """If true, issue reduce-scatter collectives to aggregate gradients and clean up
       originally allocated model parameters, otherwise issue all-reduce collectives.
    """

    num_distributed_optimizer_instances: int = 1
    """Sets the factor by which the DP domain is sharded to have the partial DistOpt
       enabled. Defaults to 1, which means DistOpt is across entire DP domain.
    """

    check_for_nan_in_grad: bool = False
    """
    If true, check for NaNs and Infs in gradients _before_ communication collective.
    Invoked by `start_grad_sync` such as in the Megatron-LM DDP training API.
    """

    check_for_large_grads: bool = False
    """If true, check for unexpectedly large gradients _before_ communication collective."""

    bucket_size: Optional[int] = None
    """Maximum number of parameters in each bucket. If unspecified, MCore uses a default
       value of max(40000000, 1000000 * dp_size) parameters (larger DP sizes need larger
       buckets to ensure collectives do not become latency-bound)."""

    num_buckets: Optional[int] = None
    """Number of buckets for data-parallel communication. Should only specify one of
       `bucket_size` and `num_buckets`. If `num_buckets` is specified, `bucket_size`
       will be determined at runtime."""

    pad_buckets_for_high_nccl_busbw: bool = False
    """If true, make sure the bucket size is divisible by a large power of 2 (2^16) to
       ensure NCCL collectives have high bus bandwidth at large DP counts, since NCCL
       message size (which for ring algorithms is bucket_size / dp_size) apparently needs
       to be divisible by a power of 2 for high busbw."""

    reduce_scatter_with_fp32_accumulation: bool = False
    """If true, use a reduce-scatter implementation which sends lower-precision values
       over the wire (using an all-to-all to keep total communication overhead in line
       with the standard ring implementation) but performs accumulation locally in FP32."""

    param_name_patterns_for_fp32_local_accumulation: Tuple[str, ...] = ()
    """List of param_name patterns (in Python's fnmatch format) to match against to do
       local gradient accumulation in FP32. The special pattern 'all' matches every
       parameter. Do not specify when grad_reduce_in_fp32 is already True."""

    average_in_collective: bool = False
    """If true, compute average in collective directly, as opposed to dividing by the
       dp_size first and then computing sum in the collective."""

    fp8_param_gather: bool = False
    """If true, keep the compute param in fp8 (do not use any other intermediate dtype) and
       perform the param all-gather in fp8."""

    fp4_param_gather: bool = False
    """If true, keep the compute param in fp4 (do not use any other intermediate dtype) and
       perform the param all-gather in fp4."""

    reuse_grad_buf_for_mxfp8_param_ag: bool = False
    """If true, reuse the grad buffer for param AG when using mxfp8 recipe. Should be 
       set to True only when fp8_recipe is mxfp8 and fp8_param_gather is True."""

    use_megatron_fsdp: bool = False
    """If true, use the FSDP code path for DDP."""

    use_custom_fsdp: bool = False
    """
    NOTE: The flag `use_custom_fsdp` is deprecated and will be removed in future versions.
    Please use `use_megatron_fsdp` instead, as all functionality will be migrated there.
    Future updates will drop support for `use_custom_fsdp` to avoid confusion.
    """

    data_parallel_sharding_strategy: str = 'no_shard'
    """Sharding strategy for FSDP. Valid values are 'no_shard', 'optim',
      'optim_grads', 'optim_grads_params'."""

    gradient_reduce_div_fusion: bool = True
    """If true, perform gradient reduce and division fusion."""

    suggested_communication_unit_size: int = None
    """Specifies the number of elements to communicate at once during
      FSDP (Fully Sharded Data Parallel) operations. 
      This flag also affects FSDP all-gather prefetch behavior. Setting a larger
      value increases the communication buffer size, while a smaller value
      disables prefetching and may degrade performance. Adjust this value
      based on your system's memory and performance requirements."""

    keep_fp8_transpose_cache: bool = False
    """If true, keep the fp8 transpose cache when using Megatron FSDP."""

    nccl_ub: bool = False
    """If true, allocate and register NCCL userbuffer for param and grad buffer.
      This flag enables SM efficient nccl algorithm that could improve the performance
      of FSDP and DP with comm_overlap. This flag will be much more effective when used
      together with sharp. 
      The follwoing will be the expected number of SM usage for various cases.
      (Note that this is just a reference number and the number of SM usage could vary 
      on message size, communication domain size and nccl version.)
      | Communication domain | use_sharp | SM usage of "AG/RS" |
      |----------------------|-----------|---------------------|
      | NVL                  | N/A       | 4 / 5               |
      | NVL+IB               | False     | 16 / 16             |
      | NVL+IB               | True      | 6 / 6               |
      | IB                   | False     | 1 / 4               |
      | IB                   | True      | 1 / 1               |
    """

    fsdp_double_buffer: bool = False
    """If true, use persistently allocated double buffers for the 
      temporary memory needed in the Megatron FSDP communications.
      This option will cause additional memory overhead, however, it is necessary for
      to register user buffer (nccl_ub=True) for the Megatron FSDP. 
      This option will be automatically set to True when nccl_ub=True.
    """

    fsdp_db_use_persist_buf_on_alloc_fail: bool = False
    """Whether to fall back to persistent buffer when a bucket does not
       fit FSDP double buffer size. If true, FSDP will use the persistently 
       allocated buffer for the bucket that does not fit, it will enable NCCL 
       user buffer with the cost of more memory usage. If false, FSDP will use
       Dynamic memory allocator, NCCL user buffer won't not enabled, which 
       usually leads to low performance.
    """

    fsdp_all_gather_in_start_param_sync: bool = True
    """
    If True, use all-gather during the initial Megatron-FSDP parameter
    synchronization step. This can increase overlap between the first
    parameter all-gather and computation, helping to better hide the
    initial communication cost. Should be deactivated when using
    full-iteration CG, or partial CG if AG/RS is launched beyond the
    CG capture scope but is waited on during the capture scope.
    """

    fsdp3_persistent_kernel_rs_ag: bool = False
    """Queue FSDP-3 multimem tasks, issuing reductions before gathers and accumulating on RS completion."""

    fsdp3_ag_rs_overlap: bool = False
    """Give independent RS and AG tasks separate CTA cohorts in a persistent grid."""

    fsdp3_enable_qos_tensor_parallel_awareness: bool = False
    """Pause persistent multimem issue while TE TP Userbuffers communication is active."""

    fsdp3_launch_comm_first: bool = False
    """Wait for the FSDP-3 communication grid launch before submitting compute."""

    fsdp3_all_gather_after_previous_layer_gradient_accumulation: bool = False
    """Wait for the previous gradient accumulation before backward parameter all-gather
    when Megatron-FSDP-3 uses the same process group for all-gather and reduce-scatter."""

    fsdp3_all_gather_before_previous_layer_gradient_accumulation: bool = False
    """Defer the FSDP-3 gradient shard add until the next backward parameter all-gather
    completes. Drain outstanding adds before recycling gradient buffers."""

    outer_dp_sharding_strategy: str = 'no_shard'
    """
    Sharding strategy for outer data parallel group in Hybrid Sharded Data Parallel (HSDP) mode.
    Valid values are 'no_shard', 'optim'. This option is only effective when Hybrid FSDP is enabled.
    """

    disable_symmetric_registration: bool = False
    """If true, disable symmetric (window) registration for NCCL userbuffer registration.
      This option will force to use conventional (local) userbuffer registration 
      when nccl_ub is set.
    """

    fsdp_manual_registration: bool = False
    """If true, manually register the FSDP communication buffers to NCCL user buffer.
      This option is only effective when use_megatron_fsdp and nccl_ub is set.
      For symmetric registration with large models, the registration itself can take 
      a significant amount of time. This option minimizes the number of registration calls
      to minimize the registration time.
    """

    delay_wgrad_compute: bool = False
    """Delay the weight gradient computation to improve batch-level communication overlapping"""

    megatron_fsdp_main_params_dtype: Optional[torch.dtype] = torch.float32
    """Data type for the main weight buffer utilized for distributed optimization
      and quantization with Megatron-FSDP. If set to None, the model compute weight
      buffer will take the role of the main weights, or when no sharding is applied,
      the native model weights become the main weights. Defaults to torch.float32.
    """

    megatron_fsdp_main_grads_dtype: Optional[torch.dtype] = None
    """Data type for the main gradient buffer utilized for distributed optimization with
      Megatron-FSDP. If set to None, main gradients will match the dtype of the model
      compute parameters specified by the user model. Defaults to None.
    """

    megatron_fsdp_grad_comm_dtype: Optional[torch.dtype] = None
    """Data type for gradient gather / scatter communications. Can be utilized to reduce
      communication latency, but adds overhead for type-casting and copy operations.
      If using NCCL UBR v2.27+, gradient reduction may be performed in high-precision
      depending on the network domain (NVLink or IB), and can enable mixed-precision
      communication and accumulation, e.g. setting grad_comm_dtype to `BF16` can support
      `FP32` reduction even though we have `BF16` input and output communication buffers.
      If set to None, the `main_grads_dtype` is used. If using HSDP (either DP-Replicate
      or DP-Outer in `outer_dp_sharding_strategy`), `no_shard`, `optim`, or a
      `FixedPoolAllocator` (`fsdp_double_buffer`), allocating `dtype`-custom gradient
      communication buffers (per FSDP group) adds memory overhead. Defaults to None.
      No additional memory is allocated when `grad_comm_dtype == main_grads_dtype`.
    """

    megatron_fsdp_use_decoupled_grad: bool = False
    """If true, Megatron-FSDP's ParamAndGradBuffer uses the precision-aware optimizer
      gradient path (e.g. `decoupled_grad` on optimizer parameters) instead of casting
      main gradients to parameter dtype for `.grad`.
    """

    megatron_fsdp_cuda_graph_mode: bool = False
    """If set to True, Megatron-FSDP will practice CUDA graph-safe operations, such as
    not dereferencing `param.grad` after the optimizer step to preserve references for
    CUDA graph replay. Can affect memory utilization in some cases, such as when the
    gradient shard is not a view of the Megatron-FSDP sharded gradient buffer, so
    FusedAdam(use_decoupled_grad=True) + megatron_fsdp_use_decoupled_grad=True or
    setting megatron_fsdp_main_params_dtype == megatron_fsdp_main_grads_dtype is
    recommended to avoid casting the gradient to the parameter precision and creating
    a casted-copy of the gradient shard that cannot be dereferenced due to replay.
    """

    megatron_fsdp_enable_fine_grained_param_gather: bool = False
    """If set to True, enables fine-grained parameter gathering for Megatron-FSDP.
      This feature increases the overlap between parameter all-gather and forward computation,
      at the cost of more frequent communication calls.
      For MXFP8, this approach helps save memory during fine-grained activation
      recomputation, because MXFP8 forward and backward passes use different
      parameter representations (rowwise data for forward, colwise data for backward).
      In this mode, only the rowwise parameters of modules involved in recomputation
      will be unsharded.
    """

    megatron_fsdp_max_pool_double_buffer: bool = False
    """
    Builds a double buffer maxpool that can be recycled across asymmetric / hybrid
    FSDP units, instead of the symmetrical FixedPoolAllocator that requires exact
    parity between FSDP units, when using fsdp_double_buffer=True. Enables NCCL
    user buffer registration and CUDA graph replay for models with asymmetrical
    FSDP units, such as models with hybrid architectures (e.g. Mamba and MoE).
    """

    fsdp_cpu_offload: tuple[str, ...] = ()
    """Megatron-FSDP components stored on CPU between GPU uses. Select any of
    `optimizer` (master weights and optimizer state), `weight` (compute weights),
    and `gradient` (main gradients). An empty tuple disables offload."""

    fsdp_cpu_grad_accumulation: bool = False
    """Accumulate reduced gradient shards on CPU using pinned double buffers."""

    fsdp_cpu_optimizer: bool = False
    """Update FSDP-owned master weights with CPU AdamW."""

    fsdp_layer_by_layer_cpu_optimizer: bool = False
    """Reduce gradients at layer-by-layer stage boundaries and offload CPU-updated shards as FP32."""

    fsdp_layer_by_layer_gpu_optimizer_layers: int = 1
    """Keep the first N decoder layers' master weights, gradients and Adam state on GPU."""

    fsdp_layer_by_layer_gpu_optimizer_embedding: bool = False
    """Keep the input embedding's optimizer and gradient on GPU at the end of backward."""

    fsdp_layer_by_layer_overlap_cpu_optimizer: bool = False
    """Start GraceAdam on each CPU bucket after its FP32 gradient shard arrives."""

    fsdp_layer_by_layer_copy_chunk_bytes: int = 4 * 1024**2
    """Maximum bytes in one priority DMA command in layer-major training. Zero disables it."""

    fsdp_layer_by_layer_copy_priority_backend: str = "gpu"
    """Priority arbiter for chunked layer-by-layer activation and weight DMA."""

    fsdp_layer_by_layer_group_size: int = 1
    """Number of decoder layers kept in each of the two FSDP weight slots."""

    fsdp_layer_by_layer_weight_cast: str = "offline"
    """Cast the FP32 master shard to BF16 after an optimizer update (offline), or on
    the GPU immediately before the BF16 all-gather (online)."""

    fsdp_nvme_path: str | None = None
    """Local NVMe directory for spilling the CPU-offloaded FSDP buffers."""

    fsdp_nvme_weights_only: bool = False
    """Store only compute weights on NVMe, with host staging for training."""

    fsdp_nvme_optimizer_only: bool = False
    """Store master weights and Adam moments on swap, with pinned CPU gradients."""

    fsdp_nvme_backend: str = "native"
    """Storage transport: native local NVMe or an RDMA-emulated SSD."""

    @property
    def fsdp_cpu_offload_weight(self) -> bool:
        return "weight" in self.fsdp_cpu_offload

    @property
    def fsdp_cpu_offload_grad(self) -> bool:
        return "gradient" in self.fsdp_cpu_offload

    def __post_init__(self):
        import os

        if (
            self.fsdp3_all_gather_before_previous_layer_gradient_accumulation
            and self.fsdp3_all_gather_after_previous_layer_gradient_accumulation
        ):
            raise ValueError(
                "fsdp3_all_gather_before_previous_layer_gradient_accumulation and "
                "fsdp3_all_gather_after_previous_layer_gradient_accumulation are mutually exclusive."
            )

        if self.fsdp_layer_by_layer_weight_cast == "post_step":
            self.fsdp_layer_by_layer_weight_cast = "offline"

        """Check the validity of the config."""
        if self.reuse_grad_buf_for_mxfp8_param_ag:
            assert self.fp8_param_gather, "Reuse grad buffer only when keeping params in MXFP8."

        if self.nccl_ub and not is_torch_min_version("2.11.0a0"):
            if 'expandable_segments:True' in os.getenv('PYTORCH_CUDA_ALLOC_CONF', '').split(','):
                raise ValueError(
                    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is currently not supported "
                    "with nccl_ub due to compatibility issue with torch.cuda.MemPool API."
                )

        if len(self.param_name_patterns_for_fp32_local_accumulation) > 0:
            assert not self.grad_reduce_in_fp32, (
                "Only need to explicitly specify param_name patterns for FP32 local accumulation "
                "if .main_grads aren't already in FP32"
            )

        if self.num_buckets is not None:
            assert self.bucket_size is None, "Cannot specify both num_buckets and bucket_size"
            assert self.num_buckets > 0, "num_buckets must be greater than 0"

        if self.megatron_fsdp_max_pool_double_buffer:
            # MaxPoolAllocator is a type of double-buffer allocator.
            self.fsdp_double_buffer = True

        if isinstance(self.fsdp_cpu_offload, str):
            raise ValueError("fsdp_cpu_offload expects a sequence of component names.")
        self.fsdp_cpu_offload = tuple(self.fsdp_cpu_offload)
        if set(self.fsdp_cpu_offload) - {"optimizer", "weight", "gradient"}:
            raise ValueError("fsdp_cpu_offload accepts optimizer, weight, and gradient.")
        if (
            self.fsdp_cpu_grad_accumulation
            or self.fsdp_cpu_optimizer
            or self.fsdp_layer_by_layer_cpu_optimizer
            or self.fsdp_layer_by_layer_overlap_cpu_optimizer
            or self.fsdp_nvme_path is not None
            or self.fsdp_nvme_weights_only
            or self.fsdp_nvme_optimizer_only
            or self.fsdp_nvme_backend != "native"
        ) and not self.use_megatron_fsdp:
            raise ValueError("CPU gradient accumulation, CPU AdamW and NVMe require Megatron-FSDP.")
        if self.fsdp_cpu_offload:
            assert (
                self.use_megatron_fsdp
            ), "Megatron-FSDP CPU offloading requires use_megatron_fsdp."
            assert self.data_parallel_sharding_strategy in (
                "optim",
                "optim_grads",
                "optim_grads_params",
            ), "Megatron-FSDP CPU offloading does not support the 'no_shard' sharding strategy."
            assert (
                not self.nccl_ub and not self.fsdp_manual_registration
            ), "Megatron-FSDP CPU offloading does not support NCCL user buffer registration."
            assert (
                self.outer_dp_sharding_strategy == "no_shard"
                and self.num_distributed_optimizer_instances == 1
            ), "Megatron-FSDP CPU offloading does not support HSDP / HFSDP."
            assert (
                not self.megatron_fsdp_cuda_graph_mode
                or self.data_parallel_sharding_strategy == "optim_grads_params"
            ), "Megatron-FSDP CPU offloading with CUDA graphs requires FSDP3."
            if self.fsdp_cpu_offload_grad and self.data_parallel_sharding_strategy == "optim":
                assert self.overlap_grad_reduce, (
                    "Megatron-FSDP CPU offloading of 'optim' gradients requires "
                    "overlap_grad_reduce=True."
                )

        if self.fsdp_cpu_offload_weight:
            assert (
                not self.fp8_param_gather
            ), "Megatron-FSDP CPU offloading of model weights does not support FP8 parameters."
            assert self.megatron_fsdp_main_params_dtype is not None, (
                "Megatron-FSDP CPU offloading of model weights requires "
                "megatron_fsdp_main_params_dtype to be set."
            )
        if "optimizer" in self.fsdp_cpu_offload and (
            self.megatron_fsdp_main_params_dtype is None or self.megatron_fsdp_use_decoupled_grad
        ):
            raise ValueError(
                "Megatron-FSDP optimizer offload requires MCore-owned main weights "
                "and a standard GPU optimizer."
            )
