# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import contextlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Callable, Dict, Iterator, List, Optional, Union

import torch
from torch.autograd.graph import saved_tensors_hooks
from torch.autograd.variable import Variable
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from megatron.core import parallel_state, tensor_parallel
from megatron.core.distributed.fsdp.src.megatron_fsdp.utils import find_megatron_fsdp
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    LayerByLayerActivationOffload,
    LayerByLayerCapturedActivations,
)
from megatron.core.pipeline_parallel.layer_by_layer_cuda_graphs import LayerByLayerCudaGraphs
from megatron.core.pipeline_parallel.layer_by_layer_grad_checkpoints import (
    LayerByLayerGradientCheckpoints,
)
from megatron.core.pipeline_parallel.multimodule_communicator import MultiModulePipelineCommunicator
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.pipeline_parallel.utils import (
    is_pp_first_stage,
    is_pp_last_stage,
    is_vp_first_stage,
    is_vp_last_stage,
)
from megatron.core.process_groups_config import (
    MultiModuleProcessGroupCollection,
    ProcessGroupCollection,
)
from megatron.core.transformer.cuda_graphs import create_cudagraphs, set_current_microbatch
from megatron.core.transformer.moe.paged_stash import paged_stash_reset
from megatron.core.transformer.moe.router import MoEAuxLossAutoScaler, router_checkpoint_contexts
from megatron.core.utils import (
    drain_embedding_wgrad_compute,
    get_attr_wrapped_model,
    get_model_config,
    get_model_type,
    nvtx_decorator,
    nvtx_range_pop,
    nvtx_range_push,
)

from .combined_1f1b import (
    combined_1f1b_schedule_for_interleaved_pipelining,
    combined_1f1b_schedule_for_no_pipelining,
)
from .hybrid_cp_schedule import hybrid_context_parallel_forward_backward

# Types
Shape = Union[List[int], torch.Size]


def get_forward_backward_func(
    pp_size: Optional[int] = None,
    vp_size: Optional[int] = None,
    schedule_pg_collection: Optional[MultiModuleProcessGroupCollection] = None,
    *,
    layer_by_layer: bool = False,
):
    """Retrieves the appropriate forward_backward function given the
    configuration of parallel_state.

    Returns a function that will perform all of the forward and
    backward passes of the model given the pipeline model parallel
    world size and virtual pipeline model parallel world size in the
    global parallel_state.

    Note that if using sequence parallelism, the sequence length component of
    the tensor shape is updated to original_sequence_length /
    tensor_model_parallel_world_size.

    The function returned takes the following arguments:

    forward_step_func (required): A function that takes a data
        iterator and a model as its arguments and return the model's
        forward output and the loss function. The loss function should
        take one torch.Tensor and return a torch.Tensor of loss and a
        dictionary of string -> torch.Tensor.

        A third argument, checkpoint_activations_microbatch, indicates
        that the activations for this microbatch should be
        checkpointed. A None value for this argument indicates that
        the default from the configuration should be used. This is
        used when the
        num_microbatches_with_partial_activation_checkpoints is used.

        For example:

        def loss_func(loss_mask, output_tensor):
            losses = output_tensor.float()
            loss_mask = loss_mask.view(-1).float()
            loss = torch.sum(losses.view(-1) * loss_mask) / loss_mask.sum()

            # Reduce loss for logging.
            averaged_loss = average_losses_across_data_parallel_group([loss])

            return loss, {'lm loss': averaged_loss[0]}

        def forward_step(data_iterator, model):
            data, loss_mask = next(data_iterator)
            output = model(data)
            return output, partial(loss_func, loss_mask)


        forward_backward_func(forward_step_func=forward_step, ...)


    data_iterator (required): an iterator over the data, will be
        passed as is to forward_step_func. Expected to be a list of
        iterators in the case of interleaved pipeline parallelism.

    model (required): the actual model. Expected to be a list of modules in the case of interleaved
        pipeline parallelism. Must be a (potentially wrapped) megatron.core.models.MegatronModule.

    num_microbatches (int, required):
        The number of microbatches to go through

    seq_length (int, required): Sequence length of the current global batch. If this is a dual-stack
        transformer, this is the encoder's sequence length. This is ignored if variable_seq_lengths
        in the config is True. Otherwise, each microbatch in the current global batch size must use
        this sequence length.

    micro_batch_size (int, required): The number of sequences in a microbatch.

    decoder_seq_length (int, optional): The sequence length for the decoder in a dual-stack
        transformer. This is ignored for a single-stack transformer.

    forward_only (optional, default = False): Perform only the forward step.

    collect_non_loss_data (optional, bool, default=False): TODO.

    first_val_step (bool, optional): Is the first step of the validation phase. Used by
        Transformer Engine modules to only update their fp8 weights only on the first validation
        step.

    adjust_tensor_shapes_fn (Callable, optional): A function that adjusts the receive and send
        tensor shapes. Only applicable in forward_backward_pipelining_without_interleaving for now.
        Takes in a list of receive shapes and a list of send shapes and returns the adjusted
        respective list of shapes. Thus it is not used in the other forward-backward functions
        which have different shape handling.

    force_all_reduce (bool, optional): If true, force use of all-reduce for gradient reduction
        instead of reduce-scatter (if using distributed optimizer) in this iteration to ensure all
        data-parallel ranks have fully reduced gradients. This is useful for easier wgrad saving
        (can just inspect DP replica 0 to get full set of wgrads for entire model).

    Args:
        pp_size (Optional[int]): Pipeline model parallel size to use.
        vp_size (Optional[int]): Virtual pipeline model parallel size to use.
            If both pp_size and vp_size are None, both values fall back to parallel_state.
            Otherwise, provided values are used as-is and None is treated as an explicit input.
        schedule_pg_collection (Optional[MultiModuleProcessGroupCollection]): When a
            multi-module (cross-grid) collection is passed, select the bridge schedule.
        layer_by_layer: Schedule all microbatches at each layer before advancing.

    """
    if isinstance(schedule_pg_collection, MultiModuleProcessGroupCollection):
        if layer_by_layer:
            raise ValueError("Layer-by-layer scheduling requires a single model.")
        return forward_backward_pipelining_without_interleaving

    if pp_size is None and vp_size is None:
        pp_size = parallel_state.get_pipeline_model_parallel_world_size()
        vp_size = parallel_state.get_virtual_pipeline_model_parallel_world_size()

    if layer_by_layer:
        if pp_size != 1 or vp_size is not None:
            raise ValueError("Layer-by-layer scheduling requires PP=1 without virtual pipelining.")
        return layer_by_layer_forward_backward_no_pipelining

    if pp_size > 1:
        if vp_size is not None:
            forward_backward_func = forward_backward_pipelining_with_interleaving
        else:
            forward_backward_func = forward_backward_pipelining_without_interleaving
    else:
        forward_backward_func = forward_backward_no_pipelining
    return forward_backward_func


def deallocate_output_tensor(out, deallocate_pipeline_outputs=False):
    '''Pseudo-deallocate (i.e., set to scalar) the output tensor's '.data' field.

    This method should be called right after the output tensor has been
    sent to the next pipeline stage. At this point, the output tensor is
    only useful for its '.grad_fn' field, and not its '.data'.

    Supports multiple formats:
    - torch.Tensor: Deallocates the tensor directly
    - List[Tensor]: Recursively deallocates each element
    - Dict[str, Tensor]: Recursively deallocates each value (for multi-module pipelines)
    '''
    if (out is None) or (not deallocate_pipeline_outputs):
        return

    # Handle dict format (multi-module pipelines)
    if isinstance(out, dict):
        for value in out.values():
            deallocate_output_tensor(value, deallocate_pipeline_outputs)
        return

    # Handle list format
    if isinstance(out, list):
        for item in out:
            deallocate_output_tensor(item, deallocate_pipeline_outputs)
        return

    # Base case: deallocate tensor
    assert isinstance(out, torch.Tensor), "expected Tensor, found %s." % type(out).__name__
    assert out._base is None, "counter-productive to free a view of another tensor."
    out.data = torch.empty((1,), device=out.device, dtype=out.dtype)


def custom_backward(output, grad_output):
    '''Directly call C++ autograd engine.

    To make the 'deallocate_output_tensor' (above) optimization work, the C++
    autograd engine must be called directly, bypassing Pytorch's
    torch.autograd.backward. Pytorch's 'backward' checks that the output and
    grad have the same shape, while C++'s 'backward' does not.
    '''

    assert output.numel() == 1, "output should be pseudo-'freed' in schedule, to optimize memory"
    assert isinstance(output, torch.Tensor), "output == '%s'." % type(output).__name__
    assert isinstance(grad_output, (torch.Tensor, type(None))), (
        "grad_output == '%s'." % type(grad_output).__name__
    )

    # Handle scalar output
    if grad_output is None:
        assert output.numel() == 1, "implicit grad requires scalar output."
        grad_output = torch.ones_like(output, memory_format=torch.preserve_format)

    # Call c++ engine [ see torch/csrc/autograd/python_engine.cpp ]
    Variable._execution_engine.run_backward(
        tensors=(output,),
        grad_tensors=(grad_output,),
        keep_graph=False,
        create_graph=False,
        inputs=tuple(),
        allow_unreachable=True,
        accumulate_grad=True,
    )


def get_tensor_device(tensor: Union[torch.Tensor, Dict[str, torch.Tensor]]):
    """Get the device of a tensor or a dictionary of tensors."""
    if isinstance(tensor, dict):
        return next(iter(tensor.values())).device
    return tensor.device


def _normalize_loss_scale(loss_scale, device: torch.device, scale_func_name: str) -> torch.Tensor:
    """Normalize loss scale outputs to a size-1 tensor on the output tensor device."""
    loss_scale = torch.as_tensor(loss_scale, device=device)
    if loss_scale.numel() != 1:
        raise ValueError(
            f"{scale_func_name} must return a scalar or size-1 tensor for loss scaling, "
            f"but returned a tensor with {loss_scale.numel()} elements."
        )
    return loss_scale


def _compute_loss_scale(config, device: torch.device) -> torch.Tensor:
    """Calculate the loss scale from grad_scale_func or default to 1."""
    if config.grad_scale_func is not None:
        return _normalize_loss_scale(
            config.grad_scale_func(torch.ones(1, device=device)), device, "grad_scale_func"
        )
    return torch.ones(1, device=device)


def _get_moe_loss_scale(config, device: torch.device) -> torch.Tensor:
    """Get the MoE loss scale on the output tensor device."""
    moe_grad_scale_func = getattr(config, 'moe_grad_scale_func', None)
    if moe_grad_scale_func is not None:
        return _normalize_loss_scale(moe_grad_scale_func(), device, "moe_grad_scale_func")
    return _compute_loss_scale(config, device)


def _get_mtp_loss_scale(config, device: torch.device) -> torch.Tensor:
    """Get the MTP loss scale on the output tensor device."""
    mtp_grad_scale_func = getattr(config, 'mtp_grad_scale_func', None)
    if mtp_grad_scale_func is not None:
        return _normalize_loss_scale(mtp_grad_scale_func(), device, "mtp_grad_scale_func")
    return _compute_loss_scale(config, device)


def _get_experimental_attention_variant_loss_scale_func(config):
    """Get the loss scale hook for experimental attention variants."""
    loss_scale_func = getattr(config, 'experimental_attention_variant_loss_scale_func', None)
    if loss_scale_func is not None:
        return loss_scale_func

    if getattr(config, 'experimental_attention_variant', None) == 'dsa':
        from megatron.core.transformer.experimental_attention_variant.dsa import (
            DSAIndexerLossAutoScaler,
        )

        return DSAIndexerLossAutoScaler.set_loss_scale

    return None


def forward_step_calc_loss(
    model,
    output_tensor,
    loss_func,
    config,
    vp_stage,
    collect_non_loss_data,
    num_microbatches,
    forward_data_store,
    cp_group_size=None,
    is_last_stage=None,
):
    """Calculate the loss and number of tokens for forward_step()"""

    from megatron.core.transformer.multi_token_prediction import MTPLossAutoScaler

    model_vp_stage = getattr(model, "vp_stage", None)
    if vp_stage is not None and model_vp_stage is not None:
        assert (
            vp_stage == model_vp_stage
        ), f"vp_stage ({vp_stage}) doesn't match model_vp_stage ({model_vp_stage})"

    if cp_group_size is None and is_last_stage is None:
        # fallback to parallel state
        cp_group_size = parallel_state.get_context_parallel_world_size()
        is_last_stage = parallel_state.is_pipeline_last_stage(
            ignore_virtual=False, vp_stage=vp_stage
        )
    else:
        assert is_last_stage is not None, "is_last_stage must be provided"
        if is_last_stage:
            assert cp_group_size is not None, "cp_group_size must be provided on last stage"

    num_tokens = torch.tensor(0, dtype=torch.int)
    if is_last_stage:
        if loss_func is None:
            forward_data_store.append(output_tensor)
        elif not collect_non_loss_data:
            outputs = loss_func(output_tensor)
            if len(outputs) == 3:
                output_tensor, num_tokens, loss_reduced = outputs
                if not config.calculate_per_token_loss:
                    # Protect against division by zero when all tokens are masked
                    #   in a microbatch.
                    output_tensor /= torch.clamp(num_tokens, min=1)
                    output_tensor /= num_microbatches
            else:
                # preserve legacy loss averaging behavior (ie, over the number of microbatches)
                assert len(outputs) == 2
                output_tensor, loss_reduced = outputs
                output_tensor *= cp_group_size
                output_tensor /= num_microbatches
            forward_data_store.append(loss_reduced)
        else:
            data = loss_func(output_tensor, non_loss_data=True)
            forward_data_store.append(data)

    if config.timers is not None:
        config.timers('forward-compute').stop()

    # Set the loss scale for the auxiliary loss of the MoE layer.
    # Since we use a trick to do backward on the auxiliary loss, we need to set the scale
    # explicitly.
    if hasattr(config, 'num_moe_experts') and config.num_moe_experts is not None:
        device = get_tensor_device(output_tensor)
        loss_scale = _get_moe_loss_scale(config, device)
        # Set the loss scale
        if config.calculate_per_token_loss:
            MoEAuxLossAutoScaler.set_loss_scale(loss_scale)
        else:
            cp_size_for_scaling = cp_group_size if cp_group_size is not None else 1
            MoEAuxLossAutoScaler.set_loss_scale(loss_scale * cp_size_for_scaling / num_microbatches)

    # Set the loss scale for Multi-Token Prediction (MTP) loss.
    if hasattr(config, 'mtp_num_layers') and config.mtp_num_layers is not None:
        # Calculate the loss scale based on mtp_grad_scale_func if available,
        # else fall back to grad_scale_func, else default to 1.
        device = get_tensor_device(output_tensor)
        loss_scale = _get_mtp_loss_scale(config, device)
        # Set the loss scale
        if config.calculate_per_token_loss:
            MTPLossAutoScaler.set_loss_scale(loss_scale)
        else:
            MTPLossAutoScaler.set_loss_scale(loss_scale / num_microbatches)

    # Set the loss scale for any experimental attention-variant auxiliary loss.
    experimental_attention_variant_loss_scale_func = (
        _get_experimental_attention_variant_loss_scale_func(config)
    )
    if experimental_attention_variant_loss_scale_func is not None:
        device = get_tensor_device(output_tensor)
        loss_scale = _compute_loss_scale(config, device)
        if config.calculate_per_token_loss:
            experimental_attention_variant_loss_scale_func(loss_scale)
        else:
            # TODO: This path assumes static CP across outstanding pipeline microbatches.
            # Hybrid/dynamic CP currently requires per-token loss and no PP; if that
            # changes, carry the scale per autograd context instead of via a
            # process-wide scaler hook.
            cp_size_for_scaling = cp_group_size if cp_group_size is not None else 1
            experimental_attention_variant_loss_scale_func(
                loss_scale * cp_size_for_scaling / num_microbatches
            )

    return output_tensor, num_tokens


@contextlib.contextmanager
def _profile_step(msg: str):
    nvtx_range_push(msg=msg)
    try:
        with torch.autograd.profiler.record_function(msg):
            yield
    finally:
        nvtx_range_pop(msg=msg)


def forward_step(
    forward_step_func,
    data_iterator,
    model,
    num_microbatches,
    input_tensor,
    forward_data_store,
    config,
    cp_group_size,
    collect_non_loss_data=False,
    checkpoint_activations_microbatch=None,
    is_first_microbatch=False,
    current_microbatch=None,
    vp_stage=None,
    is_last_stage=True,
):
    """Forward step for passed-in model.

    If it is the first stage, the input tensor is obtained from the data_iterator.
    Otherwise, the passed-in input_tensor is used.

    Args:
        forward_step_func (callable):
            The forward step function for the model that takes the
            data iterator as the first argument, and model as the second.
            This user's forward step is expected to output a tuple of two elements:

                1. The output object from the forward step. This output object needs to be a
                    tensor or some kind of collection of tensors. The only hard requirement
                    for this object is that it needs to be acceptible as input into the second
                    function.
                2. A function to reduce (optionally) the output from the forward step. This
                    could be a reduction over the loss from the model, it could be a function that
                    grabs the output from the model and reformats, it could be a function that just
                    passes through the model output. This function must have one of the following
                    patterns, and depending on the pattern different things happen internally:

                        a. A tuple of reduced loss and some other data. Note that in this case
                            the first argument is divided by the number of global microbatches,
                            assuming it is a loss, so that the loss is stable as a function of
                            the number of devices the step is split across.
                        b. A triple of reduced loss, number of tokens, and some other data. This
                            is similar to case (a), but the loss is further averaged across the
                            number of tokens in the batch. If the user is not already averaging
                            across the number of tokens, this pattern is useful to use.
                        c. Any arbitrary data the user wants (eg a dictionary of tensors, a list
                            of tensors, etc in the case of inference). To trigger case 3 you need
                            to specify `collect_non_loss_data=True` and you may also want to
                            specify `forward_only=True` in the call to the parent forward_backward
                            function.
        data_iterator (iterator):
            The data iterator.
        model (nn.Module):
            The model to perform the forward step on.
        num_microbatches (int):
            The number of microbatches.
        input_tensor (Tensor or list[Tensor]):
            The input tensor(s) for the forward step.
        forward_data_store (list):
            The list to store the forward data. If you go down path 2.a or
            2.b for the return of your forward reduction function then this will store only the
            final dimension of the output, for example the metadata output by the loss function.
            If you go down the path of 2.c then this will store the entire output of the forward
            reduction function applied to the model output.
        config (object):
            The configuration object.
        collect_non_loss_data (bool, optional):
            Whether to collect non-loss data. Defaults to False.
            This is the path to use if you want to collect arbitrary output from the model forward,
            such as with inference use cases. Defaults to False.
        checkpoint_activations_microbatch (int, optional):
            The microbatch to checkpoint activations.
            Defaults to None.
        is_first_microbatch (bool, optional):
            Whether it is the first microbatch. Defaults to False.
        current_microbatch (int, optional):
            The current microbatch. Defaults to None.
        vp_stage (int, optional):
            The virtual pipeline stage. Defaults to None.
        is_last_stage (bool, optional):
            Whether it is the last stage. Defaults to True.
            Also considering virtual stages.
            In case of PP/VPP, is_last_stage/is_vp_last_stage.

    Returns:
        Tensor or list[Tensor]: The output object(s) from the forward step.
        Tensor: The number of tokens.
    """
    from megatron.core.transformer.multi_token_prediction import MTPLossAutoScaler

    msg = f"forward_step[{current_microbatch}]" if current_microbatch is not None else "forward_step"
    with _profile_step(msg):
        if config.timers is not None:
            config.timers('forward-compute', log_level=2).start()

        if is_first_microbatch and hasattr(model, 'set_is_first_microbatch'):
            model.set_is_first_microbatch()
        if current_microbatch is not None:
            set_current_microbatch(model, current_microbatch)

        unwrap_output_tensor = False
        if not isinstance(input_tensor, list):
            input_tensor = [input_tensor]
            unwrap_output_tensor = True

        set_input_tensor = get_attr_wrapped_model(model, "set_input_tensor")
        set_input_tensor(input_tensor)

        if config.enable_autocast:
            context_manager = torch.autocast("cuda", dtype=config.autocast_dtype)
        else:
            context_manager = contextlib.nullcontext()
        with context_manager:
            if checkpoint_activations_microbatch is None:
                output_tensor, loss_func = forward_step_func(data_iterator, model)
            else:
                output_tensor, loss_func = forward_step_func(
                    data_iterator, model, checkpoint_activations_microbatch
                )
        output_tensor, num_tokens = forward_step_calc_loss(
            model,
            output_tensor,
            loss_func,
            config,
            vp_stage,
            collect_non_loss_data,
            num_microbatches,
            forward_data_store,
            cp_group_size,
            is_last_stage,
        )

    setattr(output_tensor, 'current_microbatch', current_microbatch)

    if unwrap_output_tensor:
        return output_tensor, num_tokens
    return [output_tensor], num_tokens


def backward_step(input_tensor, output_tensor, output_tensor_grad, config):
    """Backward step through passed-in output tensor.

    If last stage, output_tensor_grad is None, otherwise gradient of loss
    with respect to stage's output tensor.

    Returns gradient of loss with respect to input tensor (None if first stage)."""

    # NOTE: This code currently can handle at most one skip connection. It
    # needs to be modified slightly to support arbitrary numbers of skip
    # connections.

    current_microbatch = getattr(output_tensor, 'current_microbatch', None)
    msg = f"backward_step[{current_microbatch}]" if current_microbatch is not None else "backward_step"
    with _profile_step(msg):
        if config.timers is not None:
            config.timers('backward-compute', log_level=2).start()

        # Retain the grad on the input_tensor.
        unwrap_input_tensor_grad = False
        if not isinstance(input_tensor, list):
            input_tensor = [input_tensor]
            unwrap_input_tensor_grad = True
        for x in input_tensor:
            if x is not None:
                x.retain_grad()

        if not isinstance(output_tensor, list):
            output_tensor = [output_tensor]
        if not isinstance(output_tensor_grad, list):
            output_tensor_grad = [output_tensor_grad]

        # Backward pass.
        if output_tensor_grad[0] is None and config.grad_scale_func is not None:
            output_tensor[0] = config.grad_scale_func(output_tensor[0])

        # In multi-modal models like VLM, some batches may not have images.
        # When no image is present, the vision encoder (as a separate pipeline stage)
        # will not participate in the computation.
        # This results in a tensor that does not require gradients.
        # In such cases, we intentionally skip the backward pass while preserving zero gradients.
        if output_tensor[0].requires_grad:
            if config.deallocate_pipeline_outputs:
                custom_backward(output_tensor[0], output_tensor_grad[0])
            else:
                torch.autograd.backward(output_tensor[0], grad_tensors=output_tensor_grad[0])

        # Collect the grad of the input_tensor.
        input_tensor_grad = [None]
        if input_tensor is not None:
            input_tensor_grad = []
            for x in input_tensor:
                if x is None:
                    input_tensor_grad.append(None)
                else:
                    input_tensor_grad.append(x.grad)

        if unwrap_input_tensor_grad:
            input_tensor_grad = input_tensor_grad[0]

        if config.timers is not None:
            config.timers('backward-compute').stop()
    return input_tensor_grad


def backward_step_multimodule(
    input_tensor: Dict[str, torch.Tensor],
    output_tensor: Union[torch.Tensor, Dict[str, torch.Tensor]],
    output_tensor_grad: Optional[Dict[str, torch.Tensor]],
    config,
    language_model_module_name: str,
) -> Dict[str, torch.Tensor]:
    """Backward step for multi-module pipelines.

    In multi-module pipelines, tensors are organized as dictionaries with
    module names as keys. Each module's backward pass is performed independently.
    """

    def _unwrap_single_tensor_list(tensor):
        if isinstance(tensor, list):
            assert len(tensor) == 1, "expected a single tensor for multimodule backward"
            return tensor[0]
        return tensor

    # Retain gradients on all input tensors.
    for module_name, tensor in input_tensor.items():
        if isinstance(tensor, list):
            tensor = tensor[0]
        if tensor is not None:
            tensor.retain_grad()

    # Last stage: output_tensor is a scalar loss from the language model.
    # Associate it with the language_model_module_name.
    if not isinstance(output_tensor, dict):
        output_tensor = {language_model_module_name: output_tensor}

    # Handle output_tensor_grad: None (last stage) or dict (intermediate stages).
    if not output_tensor_grad:
        output_tensor_grad = {key: None for key in output_tensor.keys()}

    # Apply grad scaling if needed (for last stage only).
    for module_name in output_tensor.keys():
        output_tensor_grad_module = _unwrap_single_tensor_list(output_tensor_grad[module_name])
        if output_tensor_grad_module is None and config.grad_scale_func is not None:
            output_tensor[module_name] = config.grad_scale_func(output_tensor[module_name])

    # Perform backward pass for each module.
    for module_name in output_tensor.keys():
        output_tensor_module = _unwrap_single_tensor_list(output_tensor[module_name])
        output_tensor_grad_module = _unwrap_single_tensor_list(output_tensor_grad[module_name])

        # In multi-modal models like VLM, some batches may not have images.
        # In such cases, skip backward while preserving zero gradients.
        if output_tensor_module is not None and output_tensor_module.requires_grad:
            if config.deallocate_pipeline_outputs:
                custom_backward(output_tensor_module, output_tensor_grad_module)
            else:
                torch.autograd.backward(
                    output_tensor_module, grad_tensors=output_tensor_grad_module
                )

    # Collect gradients for input tensors.
    input_tensor_grad = {}
    for module_name, tensor in input_tensor.items():
        if isinstance(tensor, list):
            tensor = tensor[0]
        if tensor is None:
            input_tensor_grad[module_name] = None
        else:
            input_tensor_grad[module_name] = tensor.grad

    return input_tensor_grad


def check_first_val_step(first_val_step, forward_only, cond):
    """Check if it is the first validation step."""
    if (first_val_step is not None) and forward_only:
        return first_val_step and cond
    else:
        return cond


def _build_default_pg_collection() -> ProcessGroupCollection:
    """Build a ``ProcessGroupCollection`` from the global ``parallel_state`` defaults.

    Used by the schedule entry points as the fallback when the caller does not
    supply a ``pg_collection`` explicitly.
    """
    pg_collection = ProcessGroupCollection()
    pg_collection.tp = parallel_state.get_tensor_model_parallel_group()
    pg_collection.cp = parallel_state.get_context_parallel_group()
    pg_collection.embd = parallel_state.get_embedding_group(check_initialized=False)
    pg_collection.pos_embd = parallel_state.get_position_embedding_group(check_initialized=False)
    pg_collection.pp = parallel_state.get_pipeline_model_parallel_group()
    pg_collection.dp_cp = parallel_state.get_data_parallel_group(
        with_context_parallel=True, partial_data_parallel=False
    )
    pg_collection.tp_dp_cp = parallel_state.get_tensor_and_data_parallel_group(
        with_context_parallel=True
    )
    pg_collection.dp = parallel_state.get_data_parallel_group(
        with_context_parallel=False, partial_data_parallel=False
    )
    return pg_collection

@nvtx_decorator()
def forward_backward_no_pipelining(
    *,
    forward_step_func,
    data_iterator: Union[Iterator, List[Iterator]],
    model: Union[torch.nn.Module, List[torch.nn.Module]],
    num_microbatches: int,
    seq_length: int,  # unused
    micro_batch_size: int,  # unused
    decoder_seq_length: Optional[int] = None,  # unused
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step: Optional[bool] = None,
    adjust_tensor_shapes_fn: Optional[Callable] = None,  # unused
    p2p_communicator: Optional[P2PCommunicator] = None,  # unused
    pg_collection: Optional[ProcessGroupCollection] = None,
    force_all_reduce: Optional[bool] = False,
):
    """Run forward and backward passes with no pipeline parallelism"""

    if pg_collection is None:
        pg_collection = _build_default_pg_collection()

    elif pg_collection is not None:
        assert hasattr(pg_collection, 'tp'), "pg_collection must have tp"
        assert hasattr(pg_collection, 'cp'), "pg_collection must have cp"

    if isinstance(model, list):
        assert len(model) == 1, "non-pipeline-parallel schedule does not support model chunking"
        model = model[0]
    if isinstance(data_iterator, list):
        assert (
            len(data_iterator) == 1
        ), "non-pipeline-parallel schedule does not support model chunking"
        data_iterator = data_iterator[0]
    assert (
        adjust_tensor_shapes_fn is None
    ), "adjust_tensor_shapes_fn is not supported for non-pipeline-parallel schedule"

    config = get_model_config(model)
    if config.timers is not None:
        config.timers('forward-backward', log_level=1).start(barrier=config.barrier_with_L1_time)

    if getattr(config, "moe_paged_stash", False):
        paged_stash_reset(enabled=not forward_only, config=config)

    no_sync_func = config.no_sync_func
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext

    model_type = get_model_type(model)

    forward_data_store = []
    input_tensor, output_tensor_grad = None, None
    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")

    if config.overlap_moe_expert_parallel_comm and not forward_only:
        forward_data_store, total_num_tokens = combined_1f1b_schedule_for_no_pipelining(
            forward_step_func,
            data_iterator,
            model,
            num_microbatches,
            input_tensor,
            output_tensor_grad,
            forward_data_store,
            config,
            collect_non_loss_data,
            first_val_step,
            forward_only,
            no_sync_func,
            total_num_tokens,
            partial(check_first_val_step, first_val_step, forward_only),
        )
    elif config.hybrid_context_parallel:
        forward_data_store, total_num_tokens = hybrid_context_parallel_forward_backward(
            forward_step_func,
            data_iterator,
            model,
            num_microbatches,
            input_tensor,
            output_tensor_grad,
            forward_data_store,
            config,
            collect_non_loss_data,
            first_val_step,
            forward_only,
            no_sync_func,
            total_num_tokens,
            check_first_val_step,
            model_type,
        )
    else:
        with no_sync_func():
            for i in range(num_microbatches - 1):
                output_tensor, num_tokens = forward_step(
                    forward_step_func,
                    data_iterator,
                    model,
                    num_microbatches,
                    input_tensor,
                    forward_data_store,
                    config,
                    pg_collection.cp.size(),
                    collect_non_loss_data,
                    is_first_microbatch=check_first_val_step(first_val_step, forward_only, i == 0),
                    current_microbatch=i,
                )
                total_num_tokens += num_tokens
                if not forward_only:
                    backward_step(input_tensor, output_tensor, output_tensor_grad, config)
                    # Release the autograd graph head before the next forward_step.
                    # Without this, the previous microbatch's output_tensor stays
                    # live until the next iteration rebinds the variable, deferring
                    # autograd-node teardown onto the next forward's dispatch path
                    # and triggering PyTorch's "AccumulateGrad node's stream does
                    # not match" warning. See issue #4124.
                    del output_tensor
        # Run computation for last microbatch out of context handler (want to
        # synchronize gradients).
        output_tensor, num_tokens = forward_step(
            forward_step_func,
            data_iterator,
            model,
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            pg_collection.cp.size(),
            collect_non_loss_data,
            is_first_microbatch=check_first_val_step(
                first_val_step, forward_only, num_microbatches == 1
            ),
            current_microbatch=num_microbatches - 1,
        )

        total_num_tokens += num_tokens

        if not forward_only:
            backward_step(input_tensor, output_tensor, output_tensor_grad, config)
            del output_tensor

    if config.finalize_model_grads_func is not None and not forward_only:
        # Finalize model grads (perform full grad all-reduce / reduce-scatter for
        # data parallelism and layernorm all-reduce for sequence parallelism).
        config.finalize_model_grads_func(
            [model],
            total_num_tokens if config.calculate_per_token_loss else None,
            pg_collection=pg_collection,
            force_all_reduce=force_all_reduce,
        )

    if getattr(config, 'fine_grained_activation_offloading', False):
        off_interface.reset()
    # Reset all_gather_pipeline bucket status before next validation iteration
    if forward_only:
        for model_chunk in [model]:
            if (
                hasattr(model_chunk, 'ddp_config')
                and model_chunk.ddp_config.use_megatron_fsdp
                and model_chunk.ddp_config.overlap_param_gather
            ):
                model_chunk.synchronize_param_gather()

    if config.timers is not None:
        config.timers('forward-backward').stop()

    if hasattr(config, 'cuda_graph_impl') and config.cuda_graph_impl == "local":
        create_cudagraphs(training_model=None if forward_only else model)

    return forward_data_store


class _LayerByLayerBoundary(torch.autograd.Function):
    """Collect a stage input gradient without retaining the input's activation storage."""

    @staticmethod
    def forward(ctx, _anchor, value, grad_slots, microbatch, stash_gradient):
        ctx.grad_slots = grad_slots
        ctx.microbatch = microbatch
        ctx.stash_gradient = stash_gradient
        return value

    @staticmethod
    def backward(ctx, grad):
        ctx.grad_slots[ctx.microbatch] = ctx.stash_gradient(grad)
        return None, None, None, None, None


@nvtx_decorator()
def layer_by_layer_forward_backward_no_pipelining(
    *,
    forward_step_func: Callable,
    data_iterator: Iterator | list[Iterator],
    model: torch.nn.Module | list[torch.nn.Module],
    num_microbatches: int,
    seq_length: int,  # unused
    micro_batch_size: int,  # unused
    decoder_seq_length: int | None = None,  # unused
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step: bool | None = None,
    adjust_tensor_shapes_fn: Callable | None = None,
    p2p_communicator: P2PCommunicator | None = None,  # unused
    pg_collection: ProcessGroupCollection | None = None,
    force_all_reduce: bool | None = False,
    _prepared=None,
) -> list:
    """Run a PP=CP=1 step with all microbatches grouped by model layer.

    The forward step supplies one plan and the ordinary loss callback per
    microbatch. Each plan executes preprocessing, decoder layers, and
    postprocessing using the resident model. The schedule passes detached
    activations and their gradients across those boundaries.
    """
    if isinstance(model, list):
        assert len(model) == 1, "Layer-by-layer scheduling requires one model chunk."
        model = model[0]
    if isinstance(data_iterator, list):
        assert len(data_iterator) == 1, "Layer-by-layer scheduling requires one data iterator."
        data_iterator = data_iterator[0]
    assert (
        adjust_tensor_shapes_fn is None
    ), "Layer-by-layer scheduling does not support shape adjustments."
    assert num_microbatches > 0, "Layer-by-layer scheduling requires at least one microbatch."

    if pg_collection is None:
        pg_collection = _build_default_pg_collection()
    if pg_collection.pp.size() != 1 or pg_collection.cp.size() != 1:
        raise ValueError("Layer-by-layer scheduling requires PP=CP=1.")
    config = get_model_config(model)
    if getattr(config, "moe_enable_routing_replay", False) or getattr(config, "moe_paged_stash", False):
        raise ValueError("Layer-by-layer scheduling does not support MoE routing replay or paged stash.")
    is_moe = bool(getattr(config, "num_moe_experts", None))
    activation_nvme_path = getattr(config, "layer_by_layer_activation_nvme_path", None)
    activation_nvme_backend = getattr(config, "layer_by_layer_activation_nvme_backend", "native")
    activation_policy = getattr(config, "layer_by_layer_activation_policy", "lazy")
    recompute = getattr(config, "layer_by_layer_recompute", "full")
    group_size = getattr(config, "layer_by_layer_recompute_group_size", 1)
    graph_level = 0 if forward_only else getattr(config, "layer_by_layer_cuda_graph_level", 0)
    prefetch_nvme_groups = getattr(config, "layer_by_layer_prefetch_nvme_groups", False)
    if prefetch_nvme_groups and (
        not activation_nvme_path
        or activation_nvme_backend != "native"
        or group_size <= 1
        or graph_level not in (0, 2)
    ):
        raise ValueError("Checkpoint group read-ahead requires grouped recompute with native NVMe and Graph L0 or L2.")
    if activation_nvme_backend not in ("native", "deepspeed", "rdma"):
        raise ValueError("Layer-by-layer activation storage must use native, deepspeed, or rdma.")
    if activation_policy not in ("lazy", "greedy"):
        raise ValueError("Layer-by-layer activation policy must be lazy or greedy.")
    if recompute not in ("full", "attention", "mlp", "attention-mlp", "selective"):
        raise ValueError("Invalid layer-by-layer recompute policy.")
    retains_layer_graph = recompute in ("attention", "mlp", "selective")
    if group_size < 1 or (group_size > 1 and recompute != "full"):
        raise ValueError("Layer-by-layer recompute groups require full recompute and a positive size.")
    if recompute == "selective" and getattr(config, "recompute_granularity", None) != "selective":
        raise ValueError("Layer-by-layer selective recompute requires recompute_granularity=selective.")
    grouped = (group_size > 1 or graph_level != 0) and not forward_only
    offload_activations = not forward_only and (
        getattr(config, "layer_by_layer_activation_offload", False)
        or activation_nvme_path is not None
    )

    fsdp = find_megatron_fsdp(model)
    grouped_training_enabled = getattr(config, "layer_by_layer_grouped_training", False)
    grouped_training = grouped_training_enabled and not forward_only
    if grouped_training_enabled and (
        fsdp is None
        or config.layer_by_layer_cuda_graph_level != 2
        or group_size <= 1
        or fsdp.ddp_config.fsdp_layer_by_layer_group_size != group_size
        or not fsdp.layer_by_layer_cpu_optimizer
        or fsdp.param_and_grad_buffer.copy_scheduler is None
        or pg_collection.tp is None
        or pg_collection.tp.size() != 1
    ):
        raise ValueError(
            "Grouped layer-by-layer training requires TP=1 FSDP3, CPU Adam, Graph L2 and chunked copies."
        )
    if grouped_training_enabled and (
        prefetch_nvme_groups or (activation_nvme_path and activation_nvme_backend != "native")
    ):
        raise ValueError("Grouped training uses per-microbatch read-ahead and supports native NVMe.")
    gradient_checkpoint_tier = getattr(config, "layer_by_layer_gradient_checkpoint_tier", "cpu")
    if grouped_training_enabled and gradient_checkpoint_tier not in ("cpu", "nvme", "gpu"):
        raise ValueError("Grouped gradient checkpoints require the CPU, NVMe, or GPU tier.")
    if grouped_training_enabled and gradient_checkpoint_tier == "nvme" and (
        not activation_nvme_path or not config.layer_by_layer_gradient_checkpoint_nvme_path
    ):
        raise ValueError("Grouped NVMe gradient checkpoints require NVMe activations and a scratch path.")
    graphs = None
    captured_activations = None

    def make_plans(iterator):
        with autocast():
            prepared = tuple(
                forward_step_func(iterator, model, return_schedule_plan=True)
                for _ in range(num_microbatches)
            )
        if graph_level and any(plan.packed_seq_params is not None for plan, _ in prepared):
            raise ValueError("Layer-by-layer CUDA graphs require unpacked, fixed-shape microbatches.")
        return tuple(zip(*prepared, strict=True))

    autocast = (
        partial(torch.autocast, 'cuda', dtype=config.autocast_dtype)
        if config.enable_autocast
        else contextlib.nullcontext
    )

    if graph_level:
        if (
            fsdp is None
            or is_moe
            or config.attention_dropout
            or config.hidden_dropout
            or config.gradient_accumulation_fusion
            or config.delay_wgrad_compute
            or config.recompute_granularity is not None
            or recompute != "full"
            or (group_size != 1 and graph_level != 2)
        ):
            raise ValueError(
                "Layer-by-layer CUDA graphs require dense FSDP3 layers without dropout or "
                "fused/delayed wgrad and full recompute. Grouped checkpoints require level 2."
            )
        if graph_level == 1 and (
            not fsdp.ddp_config.megatron_fsdp_cuda_graph_mode
            or fsdp.cpu_offload_grad
            or fsdp.cpu_offload_optimizer
            or fsdp.param_and_grad_buffer.copy_scheduler is not None
        ):
            raise ValueError("Level 1 requires full-iteration FSDP mode and GPU gradients and optimizer.")
        if graph_level == 1 and activation_nvme_path and activation_nvme_backend == "deepspeed":
            raise ValueError("Level 1 NVMe host callbacks cannot run DeepSpeed AIO's CUDA pin check.")
        graphs = getattr(model, "_layer_by_layer_cuda_graphs", None)
        if graphs is None:
            fsdp.param_and_grad_buffer.weight_alloc._assign_cuda_graph_slots()
            graphs = LayerByLayerCudaGraphs(
                level=graph_level,
                warmup_steps=config.cuda_graph_warmup_steps,
                nvme=activation_nvme_path is not None,
            )
            if graph_level == 1 and offload_activations:
                graphs.activation_store = LayerByLayerCapturedActivations(
                    graphs, nvme_path=activation_nvme_path,
                    nvme_backend=activation_nvme_backend, policy=activation_policy,
                )
            model._layer_by_layer_cuda_graphs = graphs
        captured_activations = graphs.activation_store
        if graph_level == 1 and _prepared is None:
            def run(prepared):
                return layer_by_layer_forward_backward_no_pipelining(
                    forward_step_func=forward_step_func, data_iterator=data_iterator, model=model,
                    num_microbatches=num_microbatches, seq_length=seq_length,
                    micro_batch_size=micro_batch_size, decoder_seq_length=decoder_seq_length,
                    collect_non_loss_data=collect_non_loss_data, first_val_step=first_val_step,
                    pg_collection=pg_collection, force_all_reduce=force_all_reduce, _prepared=prepared,
                )

            return graphs.run_iteration(
                data_iterator, make_plans, run, config=config,
                num_microbatches=num_microbatches, dp_group=pg_collection.dp,
            )

    def layer_weight_scope(layer, index, *, backward: bool, gather_prefetched_weights=True):
        executor = None
        if prefetch_executor is not None and gather_prefetched_weights:
            phase = "backward" if backward else "forward"
            (microbatches,) = graphs.microbatch_groups(num_microbatches, backward=backward)
            if graphs.has_stage((phase, index, microbatches)):
                executor = prefetch_executor
        return fsdp.layer_by_layer_unit(
            layer,
            backward=backward,
            gather_prefetched_weights=gather_prefetched_weights,
            prefetch_executor=executor,
        )

    def activation_checkpoint(group_id: int, name: str, *, microbatch: int):
        if activation_offload is not None:
            return activation_offload.checkpoint(group_id, name, microbatch=microbatch)
        return contextlib.nullcontext()

    def activation_backward_group(group_id: int, *, reuse_loaded: bool = False):
        if activation_offload is not None and captured_activations is None:
            return activation_offload.backward_group(group_id, reuse_loaded=reuse_loaded)
        return contextlib.nullcontext()

    if fsdp is not None:
        if fsdp.ddp_config.fsdp_layer_by_layer_overlap_cpu_optimizer and not forward_only:
            from megatron.core.rerun_state_machine import RerunMode, get_rerun_state_machine

            if get_rerun_state_machine().get_mode() != RerunMode.DISABLED:
                raise ValueError("Overlapped layer-by-layer GraceAdam requires reruns disabled.")
            if force_all_reduce:
                raise ValueError("Overlapped layer-by-layer GraceAdam requires reduce-scatter.")
        # The layer plans call inner modules directly, bypassing MegatronFSDP.forward.
        fsdp._replace_param_with_raw_if_needed()
    cuda_nvtx = torch.cuda.nvtx if torch.cuda.is_available() else None
    nvtx_range = cuda_nvtx.range if cuda_nvtx is not None else contextlib.nullcontext
    # Autograd can interleave microbatches, so track process-range IDs instead of
    # pushing and popping a thread-local NVTX stack from gradient hooks.
    backward_microbatch_ranges: dict[int, int] = {}

    def trace_microbatch_backward(
        microbatch: int, stage: str, output: torch.Tensor, stage_input: torch.Tensor | None = None
    ) -> None:
        if cuda_nvtx is None:
            return

        def start_range(_grad):
            backward_microbatch_ranges[microbatch] = cuda_nvtx.range_start(
                f"bwd.microbatch.{microbatch}.{stage}"
            )

        def end_range(_grad):
            range_id = backward_microbatch_ranges.pop(microbatch, None)
            if range_id is not None:
                cuda_nvtx.range_end(range_id)

        output.register_hook(start_range)
        if stage_input is not None:
            stage_input.register_hook(end_range)

    @contextlib.contextmanager
    def backward_stage(stage: str) -> Iterator[None]:
        with nvtx_range(f"backward.{stage}"):
            try:
                yield
            finally:
                if cuda_nvtx is not None:
                    for range_id in backward_microbatch_ranges.values():
                        cuda_nvtx.range_end(range_id)
                    backward_microbatch_ranges.clear()

    if config.timers is not None:
        config.timers('forward-backward', log_level=1).start(barrier=config.barrier_with_L1_time)
        config.timers('forward-compute', log_level=2).start()

    if check_first_val_step(first_val_step, forward_only, True) and hasattr(
        model, 'set_is_first_microbatch'
    ):
        model.set_is_first_microbatch()
    set_input_tensor = get_attr_wrapped_model(model, 'set_input_tensor')
    set_input_tensor([None])
    plans, loss_funcs = make_plans(data_iterator) if _prepared is None else _prepared
    with autocast():
        embedding_outputs = []
        with nvtx_range("forward.embedding"):
            for mb, plan in enumerate(plans):
                with nvtx_range(f"fwd.microbatch.{mb}.embedding"):
                    embedding_outputs.append(plan.preprocess())
                if not forward_only:
                    # The embedding's weight gradient is shared by all microbatches,
                    # so their ranges close at the grouped backward's end.
                    trace_microbatch_backward(mb, "embedding", embedding_outputs[-1])
        hidden_states = tuple(embedding_outputs)
        del embedding_outputs

    embedding_device = hidden_states[0].device
    anchor = (
        hidden_states[0].new_empty(0, requires_grad=True)
        if offload_activations or grouped_training
        else None
    )

    def stage_inputs(outputs: tuple[torch.Tensor, ...]):
        if anchor is None:
            inputs = tuple(value.detach().requires_grad_() for value in outputs)
            return inputs, lambda: tuple(value.grad for value in inputs)

        # AccumulateGrad holds its leaf tensor and therefore its GPU storage.
        # Use a storage-free gradient edge for checkpoints offloaded to CPU or NVMe.
        stash = activation_offload.stash_gradient if captured_activations is None else lambda grad: grad
        grad_slots = [None] * len(outputs)
        inputs = tuple(
            _LayerByLayerBoundary.apply(anchor, value.detach(), grad_slots, mb, stash)
            for mb, value in enumerate(outputs)
        )

        def take_gradients():
            gradients = tuple(grad_slots)
            grad_slots.clear()
            return gradients

        return inputs, take_gradients

    def backward_roots(outputs: tuple[torch.Tensor, ...]):
        if offload_activations:
            # A native view node owns the Python checkpoint node even on PyTorch
            # versions where GradientEdge doesn't carry an ownership token.
            return tuple(
                torch.autograd.graph.get_gradient_edge(value.view_as(value)) for value in outputs
            )
        return outputs

    def forward_layer(layer_index: int, *inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # The reentrant checkpoint first runs without gradients and then replays
        # with autograd enabled. Attach backward tracing only to the replay graph.
        is_recompute = not forward_only and torch.is_grad_enabled()
        phase = "recompute" if is_recompute else "fwd"
        stage = f"transformer.{layer_index}"
        outputs = []
        with autocast():
            for mb, (plan, value) in enumerate(zip(plans, inputs, strict=True)):
                with nvtx_range(f"{phase}.microbatch.{mb}.{stage}"):
                    output = plan.forward_layer(layer_index, value)
                if is_recompute:
                    trace_microbatch_backward(mb, stage, output, value)
                outputs.append(output)
        return tuple(outputs)

    def decoder_checkpoint_contexts(microbatch: int, stage: str):
        # PyTorch preserves the default CPU/CUDA RNG. Megatron also uses a
        # tracker for model-parallel random operations inside the layer.
        tracker = tensor_parallel.get_cuda_rng_tracker()
        forward_states = tracker.get_states()
        router_forward, router_recompute = (
            router_checkpoint_contexts()
            if is_moe
            else (contextlib.nullcontext(), contextlib.nullcontext())
        )

        @contextlib.contextmanager
        def forward():
            with router_forward, nvtx_range(f"fwd.microbatch.{microbatch}.{stage}"):
                yield

        @contextlib.contextmanager
        def recompute():
            current_states = tracker.get_states()
            tracker.set_states(forward_states.copy())
            try:
                with router_recompute, nvtx_range(f"recompute.microbatch.{microbatch}.{stage}"):
                    yield
            finally:
                tracker.set_states(current_states)

        return forward(), recompute()

    def make_weight_pack(unit):
        # An all-gather can rebind a parameter to a different slot before
        # backward. Keep a logical view of its live parameter, not the slot.
        offsets = {}
        for param in unit.parameters():
            if param.numel():
                storage = param.untyped_storage().data_ptr()
                offsets.setdefault(storage, []).append(param)

        def pack_weight(tensor):
            if not tensor.numel():
                return None
            params = offsets.get(tensor.untyped_storage().data_ptr(), ())
            first = tensor.storage_offset()
            last = first + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
            for param in params:
                offset = param.storage_offset()
                if tensor.dtype == param.dtype and offset <= first <= last < offset + param.numel():
                    shape, strides, delta = tensor.shape, tensor.stride(), first - offset

                    def restore():
                        return param.detach().as_strided(
                            shape, strides, param.storage_offset() + delta
                        )

                    return restore
            if params:
                raise RuntimeError("Selective recompute cannot retain this FSDP weight view.")
            return None

        return pack_weight

    def forward_partitioned(layer_index, mb, plan, value):
        stage = f"transformer.{layer_index}"

        def checkpoint_part(function, tensor, name):
            if recompute not in (name, "attention-mlp"):
                return function(tensor)
            return checkpoint(
                function,
                tensor,
                use_reentrant=False,
                context_fn=partial(decoder_checkpoint_contexts, mb, f"{stage}.{name}"),
            )

        unit = plan.layer_module(layer_index) if fsdp is not None and retains_layer_graph else None
        pack_weight = make_weight_pack(unit) if unit is not None else None

        def pack_other(tensor):
            if getattr(tensor.untyped_storage(), "_megatron_recompute_output", False):
                # The module discards this storage in forward and restores it
                # in backward. Copying would retain a redundant activation or
                # read a resized buffer with no live data.
                return tensor.detach()
            return pack_weight(tensor) if pack_weight is not None else None

        if activation_offload is not None:
            scope = activation_offload.checkpoint(
                layer_index,
                stage,
                microbatch=mb,
                pack_other=pack_other if retains_layer_graph else None,
            )
        elif pack_weight is not None:
            scope = saved_tensors_hooks(
                lambda tensor: (saved if (saved := pack_other(tensor)) is not None else tensor.detach()),
                lambda saved: saved() if callable(saved) else saved,
            )
        else:
            scope = contextlib.nullcontext()
        with scope:
            if recompute == "selective":
                return plan.forward_layer(layer_index, value)
            return plan.forward_layer(layer_index, value, checkpoint_part=checkpoint_part)

    def replay_context(value, mb, stage):
        if graphs is not None:
            @contextlib.contextmanager
            def replay(*, grad_enabled):
                with torch.set_grad_enabled(grad_enabled), autocast():
                    yield

            return contextlib.nullcontext(), replay

        # The original layer-major order differs from group replay order. Keep
        # the full per-microbatch RNG state and consume router statistics once,
        # when constructing the graph that actually computes gradients.
        tracker = tensor_parallel.get_cuda_rng_tracker()
        states = tracker.get_states().copy()
        cpu_rng = torch.get_rng_state()
        devices = [value.device] if value.is_cuda else []
        device_rng = torch.cuda.get_rng_state(value.device) if devices else None
        router_forward, router_replay = (
            router_checkpoint_contexts()
            if is_moe
            else (contextlib.nullcontext(), contextlib.nullcontext())
        )

        @contextlib.contextmanager
        def replay(*, grad_enabled):
            current_states = tracker.get_states()
            tracker.set_states(states.copy())
            try:
                with (
                    torch.random.fork_rng(devices=devices),
                    torch.set_grad_enabled(grad_enabled),
                    router_replay if grad_enabled else contextlib.nullcontext(),
                    autocast(),
                    nvtx_range(f"recompute.microbatch.{mb}.{stage}"),
                ):
                    torch.set_rng_state(cpu_rng)
                    if device_rng is not None:
                        torch.cuda.set_rng_state(device_rng, devices[0])
                    yield
            finally:
                tracker.set_states(current_states)

        return router_forward, replay

    def prime_boundary(layer_index, mb, tensor):
        if activation_offload is None:
            return
        if grouped and layer_index != num_layers and layer_index % group_size:
            return
        name = "output" if layer_index == num_layers else f"transformer.{layer_index}"
        activation_offload.prime(layer_index, name, microbatch=mb, tensor=tensor)

    def graph_layer(layer, tensor, mask, rotary):
        return layer(hidden_states=tensor, attention_mask=mask, rotary_pos_emb=rotary)[0]

    def graph_forward(layer_index, inputs, *, reconstruct=False):
        stage = f"transformer.{layer_index}"
        # Reconstruction uses the backward FSDP gather and owns its capture.
        phase = "reconstruct" if reconstruct else "forward"
        layer = plans[0].layer_module(layer_index)
        params = tuple(layer.parameters())
        outputs, boundaries = [], []

        def compute(values):
            with torch.no_grad(), autocast():
                return tuple(graph_layer(layer, *value).detach() for value in values)

        for microbatches in graphs.microbatch_groups(num_microbatches):
            args = tuple(
                (inputs[mb], plans[mb].attention_mask, plans[mb].rotary_pos_emb)
                for mb in microbatches
            )
            result = graphs.run_stage((phase, layer_index, microbatches), args, params, compute)
            outputs.extend(result)
            if reconstruct:
                continue
            for mb, output in zip(microbatches, result, strict=True):
                if layer_index % group_size == 0:
                    with activation_checkpoint(layer_index, stage, microbatch=mb) as save:
                        boundaries.append(save(inputs[mb]) if save is not None else inputs[mb])
                prime_boundary(layer_index + 1, mb, output)
        if boundaries:
            group_boundaries[layer_index] = tuple(boundaries)
        return tuple(outputs)

    def graph_backward(index, inputs, grad_outputs):
        layer = plans[0].layer_module(index)
        params = tuple(param for param in layer.parameters() if param.requires_grad)
        gradients = graphs.gradient_buffers(params)
        input_grads = [None] * num_microbatches

        def compute(values):
            with torch.enable_grad(), autocast():
                xs = tuple(value[0].detach().requires_grad_() for value in values)
                ys = tuple(
                    graph_layer(layer, x, mask, rotary)
                    for x, (_, _, mask, rotary) in zip(xs, values, strict=True)
                )
                grads = torch.autograd.grad(ys, (*xs, *params), tuple(value[1] for value in values))
            torch._foreach_add_(list(gradients), list(grads[len(xs):]))
            return grads[:len(xs)]

        for microbatches in graphs.microbatch_groups(num_microbatches, backward=True):
            group_grads = tuple(grad_outputs[mb] for mb in microbatches)
            if activation_offload is not None:
                group_grads = activation_offload.restore_gradients(group_grads)
            args = tuple(
                (
                    activation_offload.restore(inputs[mb]) if activation_offload is not None else inputs[mb],
                    grad,
                    plans[mb].attention_mask,
                    plans[mb].rotary_pos_emb,
                )
                for mb, grad in zip(microbatches, group_grads, strict=True)
            )
            result = graphs.run_stage(("backward", index, microbatches), args, params, compute)
            for mb, grad in zip(microbatches, result, strict=True):
                input_grads[mb] = (
                    activation_offload.stash_gradient(grad) if activation_offload is not None else grad
                )
        fsdp.submit_layer_by_layer_gradients(params, gradients)
        return tuple(input_grads)

    def prefetch_backward_group_input(index, mb):
        begin = index * group_size
        x = (
            activation_offload.prefetch_group_backward_input(begin, mb)
            if activation_offload is not None
            else group_boundaries[begin][mb]
        )
        return x, gradient_checkpoints.prefetch(mb)

    def graph_backward_group(index, layers, prefetched):
        # Keep one microbatch's layer graphs alive until its backward. The
        # FP32 accumulators remain live for the whole group.
        begin = index * group_size
        layer_params = tuple(
            tuple(param for param in layer.parameters() if param.requires_grad)
            for layer in reversed(layers)
        )
        params = tuple(param for group in layer_params for param in group)
        gradients = graphs.gradient_buffers(params, dtype=torch.float32)
        layer_gradients = []
        offset = 0
        for weights in layer_params:
            layer_gradients.append(gradients[offset : offset + len(weights)])
            offset += len(weights)

        def compute(values):
            value, dy, mask, rotary = values
            with torch.enable_grad(), autocast():
                intermediates = []
                for layer in layers:
                    x = value.detach().requires_grad_()
                    value = graph_layer(layer, x, mask, rotary)
                    intermediates.append((x, value))
                for (x, y), weights, accumulators in zip(
                    reversed(intermediates), layer_params, layer_gradients, strict=True
                ):
                    dy, *weight_grads = torch.autograd.grad(y, (x, *weights), dy)
                    if accumulators:
                        torch._foreach_add_(list(accumulators), weight_grads)
                    del weight_grads
            return (dy,)

        for mb in reversed(range(num_microbatches)):
            x, dy = prefetched
            if mb:
                prefetched = prefetch_backward_group_input(index, mb - 1)
            elif index and num_microbatches > 1:
                # The first microbatch in backward order was already saved as
                # this group's dx. Its slot can feed the next group's first dy.
                prefetched = prefetch_backward_group_input(index - 1, num_microbatches - 1)
            else:
                prefetched = None
            with nvtx_range(f"bwd.microbatch.{mb}.group.{begin}"):
                if activation_offload is not None:
                    x = activation_offload.take_group_input(x)
                dy = gradient_checkpoints.take(dy)
                (dx,) = graphs.run_stage(
                    ("backward_group", begin, ()),
                    (x, dy, plans[mb].attention_mask, plans[mb].rotary_pos_emb),
                    params,
                    compute,
                )
                gradient_checkpoints.save(mb, dx)
            del x, dy, dx
        return prefetched, params, gradients

    def forward_grouped(layer_index, inputs):
        if graph_level in (2, 3):
            return graph_forward(layer_index, inputs)
        stage = f"transformer.{layer_index}"
        outputs, boundaries, replay_scopes = [], [], []
        for mb, (plan, value) in enumerate(zip(plans, inputs, strict=True)):
            router_scope, replay = replay_context(value, mb, stage)
            replay_scopes.append(replay)
            value = value.detach()
            with router_scope, autocast(), nvtx_range(f"fwd.microbatch.{mb}.{stage}"):
                output = plan.forward_layer(layer_index, value).detach()
            if layer_index % group_size == 0:
                # Group replay consumes one explicit boundary per microbatch.
                # Keep the offload hooks out of the layer forward.
                with activation_checkpoint(layer_index, stage, microbatch=mb) as save:
                    boundaries.append(save(value) if save is not None else value)
            prime_boundary(layer_index + 1, mb, output)
            outputs.append(output)
        if boundaries:
            group_boundaries[layer_index] = tuple(boundaries)
        replay_layers[layer_index] = tuple(replay_scopes)
        return tuple(outputs)

    def backward_grouped(grad_outputs):
        for begin in reversed(range(0, num_layers, group_size)):
            end = min(begin + group_size, num_layers)
            if graph_level in (2, 3) and group_size == 1:
                stage = f"transformer.{begin}"
                with activation_backward_group(begin):
                    boundaries = group_boundaries.pop(begin)
                    if activation_offload is not None:
                        grad_outputs = activation_offload.prefetch_gradients(grad_outputs)
                    with layer_weight_scope(plans[0].layer_module(begin), begin, backward=True):
                        with backward_stage(stage):
                            grad_outputs = graph_backward(begin, boundaries, grad_outputs)
                continue
            with activation_backward_group(begin):
                boundaries = group_boundaries.pop(begin)
                if activation_offload is not None:
                    boundaries = tuple(
                        reversed(tuple(activation_offload.restore(saved) for saved in reversed(boundaries)))
                    )
                    if prefetch_nvme_groups and begin >= group_size:
                        activation_offload.prefetch_nvme_group(begin - group_size)
            replay_inputs = [boundaries]
            for index in range(begin, end - 1):
                scope = (
                    fsdp.layer_by_layer_replay_unit(plans[0].layer_module(index))
                    if fsdp is not None
                    else contextlib.nullcontext()
                )
                with scope:
                    if graph_level == 2:
                        replay_inputs.append(graph_forward(index, replay_inputs[-1], reconstruct=True))
                    else:
                        values = []
                        for mb, (plan, value) in enumerate(zip(plans, replay_inputs[-1], strict=True)):
                            with replay_layers[index][mb](grad_enabled=False):
                                values.append(plan.forward_layer(index, value))
                        replay_inputs.append(tuple(values))
                        del values, value
            del boundaries
            for index in reversed(range(begin, end)):
                stage = f"transformer.{index}"
                # At the group boundary, reconstruction starts with a different layer.
                scope = (
                    layer_weight_scope(
                        plans[0].layer_module(index),
                        index,
                        backward=True,
                        gather_prefetched_weights=index > begin,
                    )
                    if fsdp is not None
                    else contextlib.nullcontext()
                )
                values = replay_inputs.pop()
                if activation_offload is not None and captured_activations is None:
                    grad_outputs = activation_offload.prefetch_gradients(grad_outputs)
                if graph_level == 2:
                    with scope, backward_stage(stage):
                        grad_outputs = graph_backward(index, values, grad_outputs)
                    del values
                    continue
                inputs, take_gradients = stage_inputs(values)
                del values
                outputs = [None] * len(inputs)
                with scope, backward_stage(stage):
                    for mb in reversed(range(len(inputs))):
                        with replay_layers[index][mb](grad_enabled=True):
                            outputs[mb] = plans[mb].forward_layer(index, inputs[mb])
                        trace_microbatch_backward(mb, stage, outputs[mb], inputs[mb])
                    if activation_offload is not None and captured_activations is None:
                        grad_outputs = activation_offload.restore_gradients(grad_outputs)
                    torch.autograd.backward(outputs, grad_outputs)
                grad_outputs = take_gradients()
                del outputs, inputs
        return grad_outputs

    def wait_for_weight_group(index):
        if index not in group_ready:
            group_ready[index] = fsdp.load_layer_by_layer_group(weight_groups[index])
        torch.cuda.current_stream().wait_event(group_ready[index])

    def prefetch_weight_group(index, *, backward=False):
        if not 0 <= index < len(weight_groups) or index in group_ready:
            return None
        slot_ready = torch.cuda.current_stream().record_event()

        def load():
            phase = "backward" if backward else "forward"
            with torch.cuda.device(group_device), nvtx_range(
                f"{phase}.prefetch_group.{index * group_size}"
            ):
                return fsdp.load_layer_by_layer_group(
                    weight_groups[index], slot_ready=slot_ready, backward=backward
                )

        if prefetch_executor is not None:
            return prefetch_executor.submit(load)
        # Submit without an AG worker during warmup and first capture, when host
        # CUDA work on other threads can interfere with capture.
        group_ready[index] = load()
        return None

    def finish_weight_prefetch(index, submission):
        if submission is not None:
            # Only join submission. The consumer stream waits for GPU completion.
            group_ready[index] = submission.result()

    def release_weight_group(index):
        fsdp.release_layer_by_layer_group(weight_groups[index])
        del group_ready[index]

    def prefetch_forward_input(inputs, mb):
        source, inputs[mb] = inputs[mb], None
        return (
            activation_offload.prefetch_group_forward_input(source)
            if activation_offload is not None
            else source
        )

    def save_forward_group_input(begin, mb, value):
        if activation_offload is None:
            return value
        return activation_offload.save_group_activation(
            begin,
            mb,
            value,
            gradient_checkpoints=gradient_checkpoints,
            gradient_tier=gradient_checkpoint_tier,
            final=begin == num_layers,
        )

    def forward_weight_groups(inputs):
        if activation_offload is not None:
            for mb, value in enumerate(inputs):
                inputs[mb] = save_forward_group_input(0, mb, value)
            del value
        else:
            group_boundaries[0] = tuple(inputs)
        prefetched = prefetch_forward_input(inputs, 0)
        for index, layers in enumerate(weight_groups):
            begin = index * group_size
            next_begin = begin + len(layers)
            wait_for_weight_group(index)
            submission = prefetch_weight_group(index + 1)
            params = tuple(param for layer in layers for param in layer.parameters())
            outputs = []

            def compute(values):
                value, mask, rotary = values
                with torch.no_grad(), autocast():
                    for layer in layers:
                        value = graph_layer(layer, value, mask, rotary)
                return (value,)

            with fsdp.layer_by_layer_group_compute(layers), nvtx_range(f"forward.group.{begin}"):
                for mb, plan in enumerate(plans):
                    x = prefetched
                    if mb + 1 < num_microbatches:
                        prefetched = prefetch_forward_input(inputs, mb + 1)
                    elif mb:
                        # Keep the first output handle until we publish the
                        # first input reload for the next group (or the head).
                        prefetched = (
                            activation_offload.prefetch_group_forward_input(outputs[0])
                            if activation_offload is not None
                            else outputs[0]
                        )
                    with nvtx_range(f"fwd.microbatch.{mb}.group.{begin}"):
                        if activation_offload is not None:
                            x = activation_offload.take_group_input(x)
                        (y,) = graphs.run_stage(
                            ("forward_group", begin, ()),
                            (x, plan.attention_mask, plan.rotary_pos_emb),
                            params,
                            compute,
                        )
                        outputs.append(save_forward_group_input(next_begin, mb, y))
                    del x, y
            if activation_offload is None and index + 1 < len(weight_groups):
                group_boundaries[next_begin] = tuple(outputs)
            if num_microbatches == 1:
                prefetched = prefetch_forward_input(outputs, 0)
            else:
                # The first handle was already issued at the tail of the group.
                outputs[0] = None
            inputs = outputs
            finish_weight_prefetch(index + 1, submission)
            if index + 2 < len(weight_groups):
                release_weight_group(index)
        return inputs, prefetched

    def backward_weight_groups():
        prefetched = None
        for index in reversed(range(len(weight_groups))):
            begin, layers = index * group_size, weight_groups[index]
            if prefetched is None:
                prefetched = prefetch_backward_group_input(index, num_microbatches - 1)
            wait_for_weight_group(index)
            submission = prefetch_weight_group(index - 1, backward=True)
            with fsdp.layer_by_layer_group_compute(layers), backward_stage(f"group.{begin}"):
                prefetched, params, gradients = graph_backward_group(index, layers, prefetched)
            if activation_offload is None:
                del group_boundaries[begin]
            # AG and RS can share a communicator. Join host submission before RS.
            finish_weight_prefetch(index - 1, submission)
            fsdp.submit_layer_by_layer_group_gradients(params, gradients)
            release_weight_group(index)
        return tuple(
            gradient_checkpoints.take(gradient_checkpoints.prefetch(mb))
            for mb in range(num_microbatches)
        )

    # Acquire the swap immediately before the scope that drains it on exit.
    activation_offload = captured_activations or (
        LayerByLayerActivationOffload(
            nvme_path=activation_nvme_path,
            nvme_backend=activation_nvme_backend,
            model=model,
            policy=activation_policy,
            async_nvme=graph_level in (2, 3) or prefetch_nvme_groups,
            nvme_pending_writes=max(2, num_microbatches) if (prefetch_nvme_groups or grouped_training) else 2,
            copy_scheduler=getattr(fsdp.param_and_grad_buffer, "copy_scheduler", None)
            if fsdp is not None else None,
        )
        if offload_activations
        else None
    )
    offload_lifetime = (
        contextlib.closing(activation_offload)
        if activation_offload is not None and captured_activations is None
        else contextlib.nullcontext()
    )
    with offload_lifetime, contextlib.ExitStack() as stack:
        prefetch_executor = None
        if (
            graph_level == 2
            and graphs.steps > graphs.warmup_steps
            and fsdp.layer_by_layer_cpu_optimizer
            and fsdp.param_and_grad_buffer.copy_scheduler is not None
            and pg_collection.tp is not None
            and pg_collection.tp.size() == 1
        ):
            # A dense TP=1 replay submits no collective inside the layer body.
            # The layer scope joins this worker before subsequent collectives.
            prefetch_executor = stack.enter_context(
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="fsdp-ag")
            )

        # The layer still has one grouped backward, so AccumulateGrad sees the
        # sum over microbatches. Non-reentrant checkpoints allow that backward to
        # restore each offloaded input and recompute its microbatch on demand.
        stages = []
        input_gradients: Callable[[], tuple[torch.Tensor | None, ...]] = tuple
        unit = None
        num_layers = plans[0].num_layers()
        grouped = grouped and num_layers > 0
        group_boundaries = {}
        replay_layers = {}
        if grouped_training:
            if not num_layers:
                raise ValueError("Grouped layer-by-layer training requires decoder layers.")
            weight_groups = tuple(
                tuple(
                    plans[0].layer_module(index)
                    for index in range(begin, min(begin + group_size, num_layers))
                )
                for begin in range(0, num_layers, group_size)
            )
            group_ready = {}
            group_device = torch.cuda.current_device()
            checkpoint_config = (
                gradient_checkpoint_tier,
                config.layer_by_layer_gradient_checkpoint_nvme_path,
                num_microbatches,
            )
            if graphs.gradient_checkpoint_config != checkpoint_config:
                if graphs.gradient_checkpoints is not None:
                    graphs.gradient_checkpoints.close()
                graphs.gradient_checkpoints = LayerByLayerGradientCheckpoints(
                    tier=gradient_checkpoint_tier,
                    nvme_path=config.layer_by_layer_gradient_checkpoint_nvme_path,
                    num_microbatches=num_microbatches,
                    copy_scheduler=fsdp.param_and_grad_buffer.copy_scheduler,
                )
                graphs.gradient_checkpoint_config = checkpoint_config
            gradient_checkpoints = graphs.gradient_checkpoints
        if activation_offload is not None:
            num_boundaries = (num_layers + group_size - 1) // group_size
            if recompute == "attention-mlp":
                num_boundaries *= 2
            # In grouped CPU mode the output checkpoint stays in the gradient slots.
            head_uses_nvme = not (grouped_training and gradient_checkpoint_tier == "cpu")
            if captured_activations is None:
                activation_offload.reserve_nvme(hidden_states, num_groups=num_boundaries + int(head_uses_nvme))
            if num_layers and recompute != "selective" and not grouped_training:
                for mb, value in enumerate(hidden_states):
                    prime_boundary(0, mb, value)
                del value
        if grouped_training:
            stages.append((0, None, input_gradients, backward_roots(hidden_states)))
            hidden_states = list(hidden_states)
            head_inputs, head_prefetched = forward_weight_groups(hidden_states)
        for layer_index in range(0 if grouped_training else num_layers):
            if not forward_only and (not grouped or layer_index == 0):
                stages.append((layer_index, unit, input_gradients, backward_roots(hidden_states)))
            unit = plans[0].layer_module(layer_index) if fsdp is not None else None
            weight_scope = (
                layer_weight_scope(unit, layer_index, backward=False)
                if fsdp is not None
                else contextlib.nullcontext()
            )
            with weight_scope, nvtx_range(f"forward.transformer.{layer_index}"):
                if forward_only:
                    hidden_states = forward_layer(layer_index, *hidden_states)
                elif grouped:
                    hidden_states = forward_grouped(layer_index, hidden_states)
                elif not offload_activations and recompute == "full" and not is_moe:
                    inputs, input_gradients = stage_inputs(hidden_states)
                    hidden_states = tensor_parallel.checkpoint(
                        partial(forward_layer, layer_index), False, *inputs
                    )
                    del inputs
                else:
                    inputs, input_gradients = stage_inputs(hidden_states)
                    pending_inputs = deque(inputs)
                    del inputs, hidden_states
                    outputs = []
                    stage = f"transformer.{layer_index}"
                    with autocast(), set_checkpoint_early_stop(False):
                        for mb, plan in enumerate(plans):
                            value = pending_inputs.popleft()
                            # CPU offload overlaps reloads with the first decoder
                            # microbatch's replay from its resident input.
                            keep_input = (
                                offload_activations
                                and activation_nvme_path is None
                                and activation_policy == "lazy"
                                and recompute == "full"
                                and layer_index == num_layers - 1
                                and mb == num_microbatches - 1
                            )
                            offload_scope = (
                                contextlib.nullcontext()
                                if keep_input
                                else activation_checkpoint(layer_index, stage, microbatch=mb)
                            )
                            if recompute == "full":
                                with offload_scope:
                                    output = checkpoint(
                                        partial(plan.forward_layer, layer_index),
                                        value,
                                        use_reentrant=False,
                                        context_fn=partial(decoder_checkpoint_contexts, mb, stage),
                                    )
                            else:
                                with nvtx_range(f"fwd.microbatch.{mb}.{stage}"):
                                    output = forward_partitioned(layer_index, mb, plan, value)
                            if recompute != "selective" or layer_index + 1 == num_layers:
                                prime_boundary(layer_index + 1, mb, output)
                            trace_microbatch_backward(mb, stage, output, value)
                            outputs.append(output)
                            del value
                    hidden_states = tuple(outputs)
                    del outputs, output

        if config.timers is not None:
            config.timers('forward-compute').stop()

        if forward_only:
            head_inputs = hidden_states
        elif grouped_training:
            head_gradient_slots = [None] * num_microbatches
        else:
            if not grouped:
                stages.append((num_layers, unit, input_gradients, backward_roots(hidden_states)))
            head_inputs, input_gradients = stage_inputs(hidden_states)
        del hidden_states

        forward_data_store = []
        losses = []
        total_num_tokens = torch.zeros([], dtype=torch.int, device=embedding_device)
        with nvtx_range("forward.output"):
            for mb, (plan, loss_func) in enumerate(zip(plans, loss_funcs, strict=True)):
                if grouped_training:
                    value = head_prefetched
                    head_prefetched = (
                        prefetch_forward_input(head_inputs, mb + 1)
                        if mb + 1 < num_microbatches
                        else None
                    )
                    if activation_offload is not None:
                        value = activation_offload.take_group_input(value)
                    value = _LayerByLayerBoundary.apply(
                        anchor,
                        value.detach(),
                        head_gradient_slots,
                        mb,
                        partial(gradient_checkpoints.save, mb),
                    )
                else:
                    value = head_inputs[mb]
                if config.timers is not None:
                    config.timers('forward-compute', log_level=2).start()
                with nvtx_range(f"fwd.microbatch.{mb}.output"), autocast():
                    if forward_only:
                        output = plan.postprocess(value)
                    else:
                        # Keep large vocabulary projections out of the retained graphs.
                        head_checkpoint = (
                            activation_offload.group_head_checkpoint(num_layers, mb, value)
                            if grouped_training and activation_offload is not None
                            else activation_checkpoint(num_layers, "output", microbatch=mb)
                        )
                        with head_checkpoint:
                            output = checkpoint(
                                plan.postprocess,
                                value,
                                use_reentrant=False,
                                preserve_rng_state=graphs is None,
                            )
                loss, num_tokens = forward_step_calc_loss(
                    model,
                    output,
                    loss_func,
                    config,
                    None,
                    collect_non_loss_data,
                    num_microbatches,
                    forward_data_store,
                    pg_collection.cp.size(),
                    is_last_stage=True,
                )
                total_num_tokens += num_tokens
                if not forward_only:
                    if config.grad_scale_func is not None:
                        loss = config.grad_scale_func(loss)
                    trace_microbatch_backward(mb, "output", loss, value)
                    losses.append(loss)
        del head_inputs, value, output, loss

        if not forward_only:
            if config.timers is not None:
                config.timers('backward-compute', log_level=2).start()
            if fsdp is not None:
                # Each stage builds its own autograd graph; there is one root
                # FSDP backward lifecycle for the entire microbatch group.
                fsdp.pre_backward()
            with activation_backward_group(num_layers), backward_stage("output"):
                torch.autograd.backward(losses)
            if fsdp is not None and fsdp.layer_by_layer_cpu_optimizer:
                fsdp.reduce_completed_stage_gradients(plans[0].output_parameters())
            del losses
            if grouped_training:
                input_gradients = backward_weight_groups
            elif grouped:
                input_gradients = partial(backward_grouped, input_gradients())
            while stages:
                grad_outputs = input_gradients()
                stage_index, unit, input_gradients, outputs = stages.pop()
                weight_scope = (
                    fsdp.layer_by_layer_unit(unit, backward=True)
                    if fsdp is not None and unit is not None
                    else contextlib.nullcontext()
                )
                stage = f"transformer.{stage_index - 1}" if stage_index else "embedding"
                activation_scope = (
                    activation_backward_group(stage_index - 1, reuse_loaded=retains_layer_graph)
                    if stage_index
                    else contextlib.nullcontext()
                )
                # Publish checkpoint and dy reloads before waiting for model weights.
                with activation_scope:
                    if activation_offload is not None and captured_activations is None:
                        grad_outputs = activation_offload.prefetch_gradients(grad_outputs)
                    with weight_scope, backward_stage(stage):
                        if activation_offload is not None and captured_activations is None:
                            grad_outputs = activation_offload.restore_gradients(grad_outputs)
                        torch.autograd.backward(outputs, grad_outputs)
                del outputs, grad_outputs
    if captured_activations is not None:
        captured_activations.finish_step()
    if not forward_only:
        if fsdp is not None:
            fsdp.post_backward()
        if config.timers is not None:
            config.timers('backward-compute').stop()
        if config.finalize_model_grads_func is not None:
            config.finalize_model_grads_func(
                [model],
                total_num_tokens if config.calculate_per_token_loss else None,
                pg_collection=pg_collection,
                force_all_reduce=force_all_reduce,
            )
    elif fsdp is not None:
        fsdp.synchronize_param_gather()

    if config.timers is not None:
        config.timers('forward-backward').stop()
    if graph_level in (2, 3):
        graphs.finish_step()
    return forward_data_store


def clear_embedding_activation_buffer(config, model, is_last_stage):
    """Clear embedding activation buffer."""

    if is_last_stage and config.defer_embedding_wgrad_compute:
        if isinstance(model, list):
            embedding_module = get_attr_wrapped_model(
                model[-1], 'post_process', return_model_obj=True
            )
        else:
            embedding_module = get_attr_wrapped_model(model, 'post_process', return_model_obj=True)

        # Need to ensure no stray activations exists in this buffer
        embedding_module.embedding_activation_buffer.clear()

        return embedding_module
    else:
        return None


def finish_embedding_wgrad_compute(config, embedding_module, is_last_stage, tp_group):
    """Finish embedding wgrad compute."""
    if is_last_stage and config.defer_embedding_wgrad_compute:
        embedding_activation_buffer = embedding_module.embedding_activation_buffer
        grad_output_buffer = embedding_module.grad_output_buffer
        weight = (
            embedding_module.output_layer.weight
            if embedding_module.share_embeddings_and_output_weights
            else embedding_module.shared_embedding_or_output_weight()
        )

        drain_embedding_wgrad_compute(
            config, embedding_activation_buffer, grad_output_buffer, weight, tp_group
        )


def get_pp_rank_microbatches(
    num_microbatches,
    num_model_chunks,
    microbatch_group_size_per_vp_stage,
    forward_only=False,
    overlap_moe_expert_parallel_comm=False,
    p2p_communicator: Optional[P2PCommunicator] = None,
):
    """Get the number of total, warmup, and remaining microbatches in PP scheduling."""
    if p2p_communicator is not None:
        pipeline_parallel_size = p2p_communicator.pp_group.size()
        pipeline_parallel_rank = p2p_communicator.pp_group.rank()
        virtual_pipeline_parallel_size = p2p_communicator.virtual_pipeline_model_parallel_size
    else:
        pipeline_parallel_size = parallel_state.get_pipeline_model_parallel_world_size()
        pipeline_parallel_rank = parallel_state.get_pipeline_model_parallel_rank()
        virtual_pipeline_parallel_size = (
            parallel_state.get_virtual_pipeline_model_parallel_world_size()
        )

    total_num_microbatches = num_microbatches * num_model_chunks
    are_all_microbatches_in_warmup = False

    if forward_only:
        num_warmup_microbatches = total_num_microbatches
    elif pipeline_parallel_size > 1:
        if virtual_pipeline_parallel_size is None:
            # forward_backward_pipelining_without_interleaving
            num_warmup_microbatches = pipeline_parallel_size - pipeline_parallel_rank - 1
        else:
            # forward_backward_pipelining_with_interleaving
            # Run (num_model_chunks-1)*microbatch_group_size_per_vp_stage on
            # all workers, followed by more microbatches after depending on
            # stage ID (more forward passes for earlier stages, later stages can
            # immediately start with 1F1B).
            num_warmup_microbatches = (pipeline_parallel_size - pipeline_parallel_rank - 1) * 2
            num_warmup_microbatches += (num_model_chunks - 1) * microbatch_group_size_per_vp_stage
            # When enabling overlap_moe_expert_parallel_comm, we schedule one extra micro-batch
            # forward step before the 1f1b stages. This is needed to ensure the forward
            # and backward computations are independent in all 1f1b steps.
            if overlap_moe_expert_parallel_comm:
                num_warmup_microbatches = num_warmup_microbatches + 1
    else:
        # forward_backward_no_pipelining
        # This path is only used for cuda graph capturing compatibility for the PP=1 case.
        num_warmup_microbatches = 0

    if num_warmup_microbatches >= total_num_microbatches:
        num_warmup_microbatches = total_num_microbatches
        are_all_microbatches_in_warmup = True
    num_microbatches_remaining = total_num_microbatches - num_warmup_microbatches

    return (
        total_num_microbatches,
        are_all_microbatches_in_warmup,
        num_warmup_microbatches,
        num_microbatches_remaining,
    )


def get_schedule_table(num_microbatches, num_model_chunks, microbatch_group_size_per_vp_stage):
    """Get the schedule table for PP scheduling."""
    schedule_table = []
    for min_microbatch_id_in_group in range(
        0, num_microbatches, microbatch_group_size_per_vp_stage
    ):
        if min_microbatch_id_in_group + microbatch_group_size_per_vp_stage >= num_microbatches:
            # Construct schedule for the last microbatch group
            schedule_table.extend(
                [
                    (microbatch_id, model_chunk_id)
                    for model_chunk_id in range(num_model_chunks)
                    for microbatch_id in range(min_microbatch_id_in_group, num_microbatches)
                ]
            )
        else:
            # Construct schedule for other microbatch groups
            schedule_table.extend(
                [
                    (microbatch_id, model_chunk_id)
                    for model_chunk_id in range(num_model_chunks)
                    for microbatch_id in range(
                        min_microbatch_id_in_group,
                        min_microbatch_id_in_group + microbatch_group_size_per_vp_stage,
                    )
                ]
            )
    return schedule_table


@nvtx_decorator()
def forward_backward_pipelining_with_interleaving(
    *,
    forward_step_func,
    data_iterator: Union[Iterator, List[Iterator]],
    model: Union[torch.nn.Module, List[torch.nn.Module]],
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length: Optional[int] = None,
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step: Optional[bool] = None,
    adjust_tensor_shapes_fn: Optional[Callable] = None,  # unused
    p2p_communicator: Optional[P2PCommunicator] = None,
    pg_collection: Optional[ProcessGroupCollection] = None,
    force_all_reduce: Optional[bool] = False,
):
    """Run interleaved 1F1B schedule (model split into model chunks), with
    communication between pipeline stages as needed.

    Returns dictionary with losses if the last stage, empty dict otherwise."""

    # Convention used in this function:
    # num_microbatches for number of microbatches per pipeline stage;
    # num_model_chunks for virtual pipeline size;
    # then total_num_microbatches = num_microbatches * num_model_chunks.
    # Their corresponding index variables are
    # microbatch_id in [0, num_microbatches)
    # model_chunk_id in [0, num_model_chunks)
    # virtual_microbatch_id in [0, total_num_microbatches)

    config = get_model_config(model[0])
    if p2p_communicator is None and pg_collection is None:
        p2p_communicator = P2PCommunicator(
            pp_group=parallel_state.get_pipeline_model_parallel_group(), config=config
        )
        pg_collection = _build_default_pg_collection()
        tp_group = pg_collection.tp
        cp_group = pg_collection.cp
        cp_size = cp_group.size()

    elif p2p_communicator is not None and pg_collection is not None:
        model_type = get_model_type(model[0])
        assert hasattr(p2p_communicator, 'config'), "p2p_communicator must have a config"
        assert hasattr(pg_collection, 'tp'), "pg_collection must have tp"
        assert hasattr(pg_collection, 'cp'), "pg_collection must have cp"
        tp_group = pg_collection.tp
        cp_group = pg_collection.cp
        cp_size = cp_group.size()
    else:
        raise ValueError(
            "Invalid combination of p2p_communicator, pg_collection"
            " provide none or provide all the process groups"
        )

    assert isinstance(model, list), "interleaved pipeline parallelism expected model chunking"
    assert all(isinstance(chunk, torch.nn.Module) for chunk in model), "invalid model chunking"
    assert isinstance(
        data_iterator, list
    ), "interleaved pipeline parallelism expected each model chunk to have a data iterator"
    assert (
        adjust_tensor_shapes_fn is None
    ), "adjust_tensor_shapes_fn is not supported for interleaved pipeline parallelism"

    if getattr(config, "moe_paged_stash", False):
        paged_stash_reset(enabled=not forward_only, config=config)

    if config.overlap_p2p_comm and config.batch_p2p_comm:
        raise ValueError("Can not use both overlap_p2p_comm and batch_p2p_comm")

    # Needed only when gradients are finalized in M-Core
    if config.finalize_model_grads_func is not None and not forward_only:
        # vp is ignored for clear_embedding_activation_buffer
        embedding_module = clear_embedding_activation_buffer(
            config, model, is_pp_last_stage(p2p_communicator.pp_group)
        )

    if config.timers is not None:
        config.timers('forward-backward', log_level=1).start(barrier=config.barrier_with_L1_time)

    # Disable async grad reductions
    no_sync_func = config.no_sync_func
    if isinstance(no_sync_func, list):

        def multi_no_sync():
            stack = contextlib.ExitStack()
            for model_chunk_no_sync_func in config.no_sync_func:
                stack.enter_context(model_chunk_no_sync_func())
            return stack

        no_sync_func = multi_no_sync
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext
    no_sync_context = None

    if config.grad_sync_func is not None and not isinstance(config.grad_sync_func, list):
        config.grad_sync_func = [config.grad_sync_func for _ in model]

    if config.param_sync_func is not None and not isinstance(config.param_sync_func, list):
        config.param_sync_func = [config.param_sync_func for _ in model]

    # Disable config.grad_sync_func and config.param_sync_func if only running forward passes.
    # They will be re-enabled at the end of this function.
    grad_sync_func, param_sync_func = None, None
    if forward_only:
        grad_sync_func, param_sync_func = config.grad_sync_func, config.param_sync_func
        config.grad_sync_func, config.param_sync_func = None, None

    def disable_grad_sync():
        """Disable asynchronous grad reductions"""
        nonlocal no_sync_context
        if no_sync_context is None:
            no_sync_context = no_sync_func()
            no_sync_context.__enter__()

    def enable_grad_sync():
        """Enable asynchronous grad reductions"""
        nonlocal no_sync_context
        if no_sync_context is not None:
            no_sync_context.__exit__(None, None, None)
            no_sync_context = None

    disable_grad_sync()

    # Model chunk IDs with synchronized grads
    synchronized_model_chunks = set()

    input_tensors = [[] for _ in range(len(model))]
    output_tensors = [[] for _ in range(len(model))]
    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")

    forward_data_store = []
    output_tensor_grads = None
    if not forward_only:
        output_tensor_grads = [[] for _ in range(len(model))]
    else:
        output_tensor_grads = None

    pipeline_parallel_size = p2p_communicator.pp_group.size()
    pipeline_parallel_rank = p2p_communicator.pp_group.rank()

    if (
        config.microbatch_group_size_per_vp_stage > num_microbatches
        or config.microbatch_group_size_per_vp_stage < pipeline_parallel_size
    ):
        msg = (
            'The number of contiguous micro-batches in a virtual pipeline stage'
            f'should range in [PP={pipeline_parallel_size} , M={num_microbatches}]'
        )
        raise ValueError(msg)

    # If the final micro-batch group has fewer micro-batches than pipeline-parallel size,
    # the pipeline will have dependency bubbles.
    final_microbatch_group_size = num_microbatches % config.microbatch_group_size_per_vp_stage
    if 0 < final_microbatch_group_size < pipeline_parallel_size:
        msg = 'The remainder of M (the total micro-batches) divided by N (number of '
        msg += 'contiguous micro-batches in a virtual pipeline stage) should be 0, '
        msg += 'or larger than or equal to the pipeline-parallel size, but it is '
        msg += f'{final_microbatch_group_size}. '
        msg += 'Otherwise, it introduces dependency bubbles in the pipeline '
        msg += 'and reduces throughput.'
        raise RuntimeError(msg)

    model_type = get_model_type(model[0])

    tensor_shape = [seq_length, micro_batch_size, config.hidden_size]
    tensor_shape[0] = tensor_shape[0] // cp_group.size()
    if config.sequence_parallel:
        tensor_shape[0] = tensor_shape[0] // tp_group.size()

    # Compute number of warmup and remaining microbatches.
    # seems only used for vpp
    num_model_chunks = len(model)
    (
        total_num_microbatches,
        are_all_microbatches_in_warmup,
        num_warmup_microbatches,
        num_microbatches_remaining,
    ) = get_pp_rank_microbatches(
        num_microbatches,
        num_model_chunks,
        config.microbatch_group_size_per_vp_stage,
        forward_only=forward_only,
        overlap_moe_expert_parallel_comm=config.overlap_moe_expert_parallel_comm,
        p2p_communicator=p2p_communicator,
    )

    # Checkpoint the activations of partial Transformer layers in a number of micro-batches
    # within the maximum outstanding micro-batch backpropagations.
    # Micro-batches with the ids less than 'num_microbatches_with_partial_activation_checkpoints'
    # checkpoint partial Transformer layers (or skip checkpointing) and
    # the rest of micro-batches within a window of micro-batches checkpoint
    # all Transformer layers. The window of micro-batches is set by the maximum
    # outstanding backpropagations and becomes smaller at later pipeline stages.
    # Please refer the appendix C in https://arxiv.org/pdf/2205.05198.pdf
    max_outstanding_backprops = None
    if config.num_microbatches_with_partial_activation_checkpoints is not None:
        max_outstanding_backprops = num_warmup_microbatches + 1

    # Synchronize params for first two model chunks
    if config.param_sync_func is not None:
        config.param_sync_func[0](model[0].parameters())
        config.param_sync_func[1](model[1].parameters())

    # Create a tunable schedule lookup table.
    # The schedule lookup table uses the virtual_microbatch_id to find the corresponding
    # microbatch_id and model_chunk_id. For example, the tunable schedule table for
    # PP2 N3M5 with VP2 is constructed as below:
    # virtual_microbatch_id | 0 1 2 3 4 5 6 7 8 9
    # microbatch_id         | 0 1 2 0 1 2 3 4 3 4
    # model_chunk_id        | 0 0 0 1 1 1 0 0 1 1
    schedule_table = get_schedule_table(
        num_microbatches, len(model), config.microbatch_group_size_per_vp_stage
    )

    # Decouple individual lookup table for microbatch_id and model_chunk_id.
    # For example, the micro-batch table for PP2 N3M5 with VP2 is
    # virtual_microbatch_id | 0 1 2 3 4 5 6 7 8 9
    # microbatch_id         | 0 1 2 0 1 2 3 4 3 4
    # Similarly, the model chunk table is
    # virtual_microbatch_id | 0 1 2 3 4 5 6 7 8 9
    # model_chunk_id        | 0 0 0 1 1 1 0 0 1 1
    # Both tables are indexed with virtual_microbatch_id.
    microbatch_id_table, model_chunk_id_table = zip(*schedule_table)

    def get_model_chunk_id(virtual_microbatch_id, forward):
        """Helper method to get the model chunk ID given the iteration number."""
        model_chunk_id = model_chunk_id_table[virtual_microbatch_id % total_num_microbatches]
        if not forward:
            model_chunk_id = num_model_chunks - model_chunk_id - 1
        return model_chunk_id

    def get_microbatch_id_in_model_chunk(iteration_id, forward):
        """Helper method to get the microbatch_id within model chunk given the iteration number."""
        assert forward
        microbatch_id_in_model_chunk = microbatch_id_table[iteration_id]
        return microbatch_id_in_model_chunk

    def num_released_microbatches(virtual_microbatch_id, model_chunk_id):
        """Helper method to count number of released (i.e. popped from input_tensors)
        microbatches for a model chunk."""
        if forward_only:  # Micro-batch is released after forward prop.
            return model_chunk_id_table[:virtual_microbatch_id].count(model_chunk_id)
        else:  # Micro-batch is released after backward prop.
            # Zero backward prop in warmup.
            if virtual_microbatch_id < num_warmup_microbatches:
                return 0
            else:
                backward_microbatch_id = virtual_microbatch_id - num_warmup_microbatches
                model_chunk_id = num_model_chunks - model_chunk_id - 1
                return model_chunk_id_table[:backward_microbatch_id].count(model_chunk_id)

    def is_first_microbatch_for_model_chunk(virtual_microbatch_id: int) -> bool:
        """Check if an iteration is the first for a model chunk."""
        if virtual_microbatch_id < total_num_microbatches:
            return microbatch_id_table[virtual_microbatch_id] == 0
        else:
            return False

    def is_last_microbatch_for_model_chunk(virtual_microbatch_id: int) -> bool:
        """Check if an iteration is the last for a model chunk."""
        if virtual_microbatch_id < total_num_microbatches:
            return microbatch_id_table[virtual_microbatch_id] == num_microbatches - 1
        else:
            return False

    def recv_tensor_from_previous_stage(virtual_microbatch_id, forward):
        """Determine if peers are sending, and where in data structure
        to put received tensors.
        Return a boolean if the pipeline stage expects to recv from peers, and the
        corresponding model_chunk_id for the received tensor.
        """
        recv = True
        # The leading pipeline stage is the first rank in fwd and the last rank in bwd.
        is_leading_pipeline_stage = (
            is_pp_first_stage(p2p_communicator.pp_group)
            if forward
            else is_pp_last_stage(p2p_communicator.pp_group)
        )

        last_model_chunk = (num_model_chunks - 1) if forward else 0

        if is_leading_pipeline_stage:
            # The leading pipeline stage is ahead of the ending pipeline stage
            # (i.e. last rank in fwd and first rank in bwd) by (pipeline_parallel_size - 1).
            # Let's consider bwd as an example with PP 4:
            #       0 1 2 3 ...
            #     0 1 2 3 ...
            #   0 1 2 3 ...
            # 0 1 2 3 ...
            if virtual_microbatch_id < (pipeline_parallel_size - 1):
                # The ending stage has not produced any tensors, so no recv will be initiated.
                recv = False
                next_model_chunk_id = get_model_chunk_id(virtual_microbatch_id + 1, forward)
            else:
                # Find the model chunk of the aligned microbatches in the ending stage.
                # For example, microbatch 0 in the ending stage is aligned with microbatch 3
                # in the leading stage.
                next_model_chunk_id = get_model_chunk_id(
                    virtual_microbatch_id - (pipeline_parallel_size - 1), forward
                )
            # Last model chunk in the final stage does not produce tensors.
            if next_model_chunk_id == last_model_chunk:
                recv = False
            if forward:
                # Model chunk id increases in forward.
                next_model_chunk_id += 1
            else:
                # Model chunk id decreases in backward.
                next_model_chunk_id -= 1
        else:
            next_model_chunk_id = get_model_chunk_id(virtual_microbatch_id + 1, forward)

        return recv, next_model_chunk_id

    def forward_step_helper_preprocess(virtual_microbatch_id, model_chunk_id, microbatch_id):
        """Preprocess for forward_step_helper"""
        # launch param synchronization for next model chunk
        # Note: Asynchronous communication tends to slow down compute.
        # To reduce idling from mismatched microbatch times, we launch
        # asynchronous communication at the same time across the
        # pipeline-parallel group.
        if config.param_sync_func is not None:
            param_sync_virtual_microbatch_id = virtual_microbatch_id + pipeline_parallel_rank
            if (
                param_sync_virtual_microbatch_id < total_num_microbatches
                and is_first_microbatch_for_model_chunk(param_sync_virtual_microbatch_id)
            ):
                param_sync_chunk_id = (
                    get_model_chunk_id(param_sync_virtual_microbatch_id, forward=True) + 1
                )
                if 1 < param_sync_chunk_id < num_model_chunks:
                    config.param_sync_func[param_sync_chunk_id](
                        model[param_sync_chunk_id].parameters()
                    )

        # forward step
        if _is_vp_first_stage(vp_stage=model_chunk_id) and is_pp_first_stage(pp_group):
            if len(input_tensors[model_chunk_id]) == len(output_tensors[model_chunk_id]):
                input_tensors[model_chunk_id].append(None)

        # For non-depth-first pipeline schedules, the first rank would buffer multiple received
        # activation tensors for a model chunk until accessed during warmup.
        # This input buffering is needed to overlap the computation with the receipt of
        # the next inputs. To index the proper buffered inputs for forword_step, we use
        # microbatch_id offset with number of released microbatches that have completed backprop.
        offset = num_released_microbatches(virtual_microbatch_id, model_chunk_id)
        input_tensor = input_tensors[model_chunk_id][microbatch_id - offset]

        return input_tensor

    def forward_step_helper_postprocess(model_chunk_id, output_tensor, num_tokens):
        """Postprocess for forward_step_helper"""
        output_tensors[model_chunk_id].append(output_tensor)

        nonlocal total_num_tokens
        total_num_tokens += num_tokens

        # If forward-only, no need to save tensors for a backward pass.
        if forward_only:
            # Release the tensor that have completed forward step.
            input_tensors[model_chunk_id].pop(0)
            output_tensors[model_chunk_id].pop()

        return

    def forward_step_helper(virtual_microbatch_id, checkpoint_activations_microbatch):
        """Helper method to run forward step with model split into chunks"""
        model_chunk_id = get_model_chunk_id(virtual_microbatch_id, forward=True)
        microbatch_id = get_microbatch_id_in_model_chunk(virtual_microbatch_id, forward=True)

        input_tensor = forward_step_helper_preprocess(
            virtual_microbatch_id, model_chunk_id, microbatch_id
        )

        output_tensor, num_tokens = forward_step(
            forward_step_func,
            data_iterator[model_chunk_id],
            model[model_chunk_id],
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            cp_group_size=cp_size,
            collect_non_loss_data=collect_non_loss_data,
            checkpoint_activations_microbatch=checkpoint_activations_microbatch,
            is_first_microbatch=check_first_val_step(
                first_val_step,
                forward_only,
                is_first_microbatch_for_model_chunk(virtual_microbatch_id),
            ),
            current_microbatch=microbatch_id,
            vp_stage=model_chunk_id,
            is_last_stage=_is_vp_last_stage(vp_stage=model_chunk_id) and is_pp_last_stage(pp_group),
        )

        forward_step_helper_postprocess(model_chunk_id, output_tensor, num_tokens)

        return output_tensor

    def backward_step_helper_preprocess(virtual_microbatch_id, model_chunk_id):
        """Preprocess for backward_step_helper"""
        # launch grad synchronization (default)
        if config.grad_sync_func is None and is_last_microbatch_for_model_chunk(
            virtual_microbatch_id
        ):
            enable_grad_sync()
            synchronized_model_chunks.add(model_chunk_id)

        # pylint: disable=E0606
        if _is_vp_last_stage(vp_stage=model_chunk_id) and is_pp_last_stage(pp_group):
            if len(output_tensor_grads[model_chunk_id]) == 0:
                output_tensor_grads[model_chunk_id].append(None)
        input_tensor = input_tensors[model_chunk_id].pop(0)
        output_tensor = output_tensors[model_chunk_id].pop(0)
        output_tensor_grad = output_tensor_grads[model_chunk_id].pop(0)

        return input_tensor, output_tensor, output_tensor_grad

    def backward_step_helper_postprocess(virtual_microbatch_id):
        """Postprocess for backward_step_helper"""
        # launch grad synchronization (custom grad sync)
        # Note: Asynchronous communication tends to slow down compute.
        # To reduce idling from mismatched microbatch times, we launch
        # asynchronous communication at the same time across the
        # pipeline-parallel group.
        if config.grad_sync_func is not None:
            grad_sync_virtual_microbatch_id = virtual_microbatch_id - pipeline_parallel_rank
            if grad_sync_virtual_microbatch_id >= 0 and is_last_microbatch_for_model_chunk(
                grad_sync_virtual_microbatch_id
            ):
                grad_sync_chunk_id = get_model_chunk_id(
                    grad_sync_virtual_microbatch_id, forward=False
                )
                enable_grad_sync()
                config.grad_sync_func[grad_sync_chunk_id](model[grad_sync_chunk_id].parameters())
                synchronized_model_chunks.add(grad_sync_chunk_id)
        disable_grad_sync()

    def backward_step_helper(virtual_microbatch_id):
        """Helper method to run backward step with model split into chunks"""
        nonlocal output_tensor_grads
        model_chunk_id = get_model_chunk_id(virtual_microbatch_id, forward=False)

        input_tensor, output_tensor, output_tensor_grad = backward_step_helper_preprocess(
            virtual_microbatch_id, model_chunk_id
        )

        input_tensor_grad = backward_step(input_tensor, output_tensor, output_tensor_grad, config)

        backward_step_helper_postprocess(virtual_microbatch_id)

        return input_tensor_grad

    def forward_backward_helper_wrapper(
        f_virtual_microbatch_id=None,
        b_virtual_microbatch_id=None,
        pre_forward=None,
        pre_backward=None,
        post_forward=None,
        post_backward=None,
        checkpoint_activations_microbatch=None,
    ):
        """
        wrap forward_helper, backward_helper, and combined_forward_backward_helper in a unified way
        """
        if config.overlap_moe_expert_parallel_comm and not forward_only:  # Combined 1F1B path
            return combined_1f1b_schedule_for_interleaved_pipelining(
                config,
                forward_step_func,
                data_iterator,
                model,
                num_microbatches,
                forward_data_store,
                forward_step_helper_preprocess,
                forward_step_helper_postprocess,
                backward_step_helper_preprocess,
                backward_step_helper_postprocess,
                get_microbatch_id_in_model_chunk,
                get_model_chunk_id,
                partial(check_first_val_step, first_val_step, forward_only),
                is_first_microbatch_for_model_chunk,
                collect_non_loss_data,
                f_virtual_microbatch_id=f_virtual_microbatch_id,
                b_virtual_microbatch_id=b_virtual_microbatch_id,
                pre_forward=pre_forward,
                pre_backward=pre_backward,
                post_forward=post_forward,
                post_backward=post_backward,
            )
        else:  # Conventional interleaved 1F1B path
            forward_output_tensor = None
            backward_input_tensor_grad = None
            # forward pass
            if f_virtual_microbatch_id is not None:
                forward_model_chunk_id = get_model_chunk_id(f_virtual_microbatch_id, forward=True)
                if pre_forward is not None:
                    pre_forward()
                forward_output_tensor = forward_step_helper(
                    f_virtual_microbatch_id, checkpoint_activations_microbatch
                )
                if post_forward is not None:
                    forward_output_tensor = post_forward(forward_output_tensor)

            # Backward pass.
            if b_virtual_microbatch_id is not None:
                backward_model_chunk_id = get_model_chunk_id(b_virtual_microbatch_id, forward=False)
                if pre_backward is not None:
                    pre_backward()
                backward_input_tensor_grad = backward_step_helper(b_virtual_microbatch_id)
                if post_backward is not None:
                    backward_input_tensor_grad = post_backward(backward_input_tensor_grad)
            return forward_output_tensor, backward_input_tensor_grad

    # ==============================main logic=========================================
    _is_vp_first_stage = partial(
        is_vp_first_stage, vp_size=config.virtual_pipeline_model_parallel_size
    )
    _is_vp_last_stage = partial(
        is_vp_last_stage, vp_size=config.virtual_pipeline_model_parallel_size
    )
    pp_group = p2p_communicator.pp_group

    # Run warmup forward passes.
    nvtx_range_push(suffix="warmup")
    input_tensors[0].append(
        p2p_communicator.recv_forward(
            tensor_shape, _is_vp_first_stage(vp_stage=0) and is_pp_first_stage(pp_group)
        )
    )

    fwd_wait_handles = None
    fwd_wait_recv_handles = None
    bwd_wait_handles = None
    bwd_wait_recv_handles = None
    if is_pp_first_stage(p2p_communicator.pp_group):
        fwd_recv_buffer_size = (
            config.microbatch_group_size_per_vp_stage - pipeline_parallel_size + 1
        )
    else:
        fwd_recv_buffer_size = 1
    if is_pp_last_stage(p2p_communicator.pp_group):
        bwd_recv_buffer_size = (
            config.microbatch_group_size_per_vp_stage - pipeline_parallel_size + 1
        )
    else:
        bwd_recv_buffer_size = 1
    fwd_recv_buffer = [None] * fwd_recv_buffer_size
    bwd_recv_buffer = [None] * bwd_recv_buffer_size
    recv_prev_wait_handles = []
    send_next_wait_handle = None
    send_prev_wait_handle = None
    recv_next_wait_handles = []

    for k in range(num_warmup_microbatches):
        cur_model_chunk_id = get_model_chunk_id(k, forward=True)

        if config.overlap_p2p_comm_warmup_flush:
            if (
                not (
                    _is_vp_first_stage(vp_stage=cur_model_chunk_id) and is_pp_first_stage(pp_group)
                )
                and k != 0
            ):
                assert recv_prev_wait_handles, (
                    f'pp rank {pipeline_parallel_rank}, iteration {k},'
                    'should have registered recv handle'
                )
                recv_prev_wait_handle = recv_prev_wait_handles.pop(0)
                recv_prev_wait_handle.wait()

        # Determine if tensor should be received from previous stage.
        recv_prev, next_forward_model_chunk_id = recv_tensor_from_previous_stage(k, forward=True)

        # No receive in last iteration when recv iteration k+1.
        if k == (total_num_microbatches - 1):
            recv_prev = False

        # Prefetch recv for iteration k+1 for non-first ranks.
        if config.overlap_p2p_comm_warmup_flush and not is_pp_first_stage(
            p2p_communicator.pp_group
        ):
            fwd_recv_buffer[k % fwd_recv_buffer_size], fwd_wait_recv_handles = (
                p2p_communicator.send_forward_recv_forward(
                    output_tensor=None,  # No output_tensor to send.
                    recv_prev=recv_prev,
                    tensor_shape=tensor_shape,
                    overlap_p2p_comm=True,
                )
            )

            if fwd_wait_recv_handles:
                recv_prev_wait_handles.append(fwd_wait_recv_handles.pop("recv_prev"))

        # Decide to checkpoint all layers' activations of the current micro-batch.
        if max_outstanding_backprops is not None:
            checkpoint_activations_microbatch = (
                k % max_outstanding_backprops
                >= config.num_microbatches_with_partial_activation_checkpoints
            )
        else:
            checkpoint_activations_microbatch = None

        output_tensor, _ = forward_backward_helper_wrapper(
            f_virtual_microbatch_id=k,
            checkpoint_activations_microbatch=checkpoint_activations_microbatch,
        )

        # Don't send tensor downstream if on last stage.
        if _is_vp_last_stage(vp_stage=cur_model_chunk_id) and is_pp_last_stage(pp_group):
            output_tensor = None

        # Send and receive tensors as appropriate (send tensors computed
        # in this iteration; receive tensors for next iteration).
        if not config.overlap_p2p_comm_warmup_flush:
            if (
                k == (num_warmup_microbatches - 1)
                and not config.overlap_p2p_comm
                and not forward_only
                and not are_all_microbatches_in_warmup
            ):
                input_tensor_grad = None
                recv_next = True
                if is_pp_last_stage(p2p_communicator.pp_group):
                    recv_next = False
                (input_tensor, output_tensor_grad) = (
                    p2p_communicator.send_forward_backward_recv_forward_backward(
                        output_tensor,
                        input_tensor_grad,
                        recv_prev=recv_prev,
                        recv_next=recv_next,
                        tensor_shape=tensor_shape,
                    )
                )
                output_tensor_grads[num_model_chunks - 1].append(output_tensor_grad)
            else:
                input_tensor = p2p_communicator.send_forward_recv_forward(
                    output_tensor, recv_prev=recv_prev, tensor_shape=tensor_shape
                )
            if recv_prev:
                input_tensors[next_forward_model_chunk_id].append(input_tensor)
            deallocate_output_tensor(output_tensor, config.deallocate_pipeline_outputs)
        else:
            if not is_pp_first_stage(p2p_communicator.pp_group):
                # Send only since recv prefetched.
                _, fwd_wait_handles = p2p_communicator.send_forward_recv_forward(
                    output_tensor, recv_prev=False, tensor_shape=tensor_shape, overlap_p2p_comm=True
                )
            else:  # No prefetch for first rank, so both send and recv initiated.
                fwd_recv_buffer[k % fwd_recv_buffer_size], fwd_wait_handles = (
                    p2p_communicator.send_forward_recv_forward(
                        output_tensor,
                        recv_prev=recv_prev,
                        tensor_shape=tensor_shape,
                        overlap_p2p_comm=True,
                    )
                )
            if send_next_wait_handle is not None:
                send_next_wait_handle.wait()
            if fwd_wait_handles is not None:
                send_next_wait_handle = (
                    fwd_wait_handles.pop("send_next") if "send_next" in fwd_wait_handles else None
                )
                if "recv_prev" in fwd_wait_handles:
                    recv_prev_wait_handles.append(fwd_wait_handles.pop("recv_prev"))
            # isend() copies asynchronously; wait until the copy is done before
            # freeing the source buffer, otherwise the next PP stage gets corrupted data.
            if send_next_wait_handle is not None and config.deallocate_pipeline_outputs:
                send_next_wait_handle.wait()
                send_next_wait_handle = None

            deallocate_output_tensor(output_tensor, config.deallocate_pipeline_outputs)
            if recv_prev:
                input_tensors[next_forward_model_chunk_id].append(
                    fwd_recv_buffer[k % fwd_recv_buffer_size]
                )
                fwd_recv_buffer[(k + 1) % fwd_recv_buffer_size] = None

        if config.overlap_p2p_comm:
            if (
                k == (num_warmup_microbatches - 1)
                and not forward_only
                and not are_all_microbatches_in_warmup
            ):
                input_tensor_grad = None
                recv_next = True
                if is_pp_last_stage(p2p_communicator.pp_group):
                    recv_next = False

                (bwd_recv_buffer[-1], bwd_wait_handles) = (
                    p2p_communicator.send_backward_recv_backward(
                        input_tensor_grad,
                        recv_next=recv_next,
                        tensor_shape=tensor_shape,
                        overlap_p2p_comm=True,
                    )
                )
                if send_prev_wait_handle is not None:
                    send_prev_wait_handle.wait()
                if bwd_wait_handles is not None:
                    send_prev_wait_handle = (
                        bwd_wait_handles.pop("send_prev")
                        if "send_prev" in bwd_wait_handles
                        else None
                    )
                    if "recv_next" in bwd_wait_handles:
                        recv_next_wait_handles.append(bwd_wait_handles.pop("recv_next"))

                if recv_next:
                    output_tensor_grads[num_model_chunks - 1].append(bwd_recv_buffer[-1])
    nvtx_range_pop(suffix="warmup")

    # Run 1F1B in steady state.
    nvtx_range_push(suffix="steady")
    for k in range(num_microbatches_remaining):
        # Forward pass.
        forward_k = k + num_warmup_microbatches

        # Decide to checkpoint all layers' activations of the current micro-batch.
        if max_outstanding_backprops is not None:
            checkpoint_activations_microbatch = (
                forward_k % max_outstanding_backprops
                >= config.num_microbatches_with_partial_activation_checkpoints
            )
        else:
            checkpoint_activations_microbatch = None

        cur_model_chunk_id = get_model_chunk_id(forward_k, forward=True)
        if config.overlap_p2p_comm:

            backward_k = k

            # Sync forward recv
            def pp_pre_forward(vp_stage=None):
                if vp_stage is None:
                    vp_stage = get_model_chunk_id(forward_k, forward=True)
                if not (_is_vp_first_stage(vp_stage=vp_stage) and is_pp_first_stage(pp_group)):
                    if config.overlap_p2p_comm_warmup_flush:
                        assert recv_prev_wait_handles, (
                            f'pp rank {pipeline_parallel_rank}, fwd iteration {forward_k}, '
                            'should have registered recv handle'
                        )
                        recv_prev_wait_handle = recv_prev_wait_handles.pop(0)
                        recv_prev_wait_handle.wait()
                    else:
                        if recv_prev_wait_handles is not None and recv_prev_wait_handles:
                            recv_prev_wait_handle = recv_prev_wait_handles.pop(0)
                            recv_prev_wait_handle.wait()

                deallocate_output_tensor(output_tensor, config.deallocate_pipeline_outputs)

            # Async forward send / receive
            def pp_post_forward(output_tensor, vp_stage=None):
                nonlocal send_next_wait_handle
                nonlocal fwd_recv_buffer
                nonlocal fwd_wait_handles
                nonlocal recv_prev_wait_handles
                if vp_stage is None:
                    vp_stage = get_model_chunk_id(forward_k, forward=True)
                # Last virtual stage no activation tensor to send.
                if _is_vp_last_stage(vp_stage=vp_stage) and is_pp_last_stage(pp_group):
                    output_tensor = None

                recv_prev, next_forward_model_chunk_id = recv_tensor_from_previous_stage(
                    forward_k, forward=True
                )

                # If last iteration, don't receive; we already received one extra
                # before the start of the for loop.
                if k == (num_microbatches_remaining - 1):
                    recv_prev = False

                # Send activation tensor to the next stage and receive activation tensor from the
                # previous stage
                fwd_recv_buffer[forward_k % fwd_recv_buffer_size], fwd_wait_handles = (
                    p2p_communicator.send_forward_recv_forward(
                        output_tensor,
                        recv_prev=recv_prev,
                        tensor_shape=tensor_shape,
                        overlap_p2p_comm=True,
                    )
                )
                if send_next_wait_handle is not None:
                    send_next_wait_handle.wait()
                if fwd_wait_handles is not None:
                    send_next_wait_handle = (
                        fwd_wait_handles.pop("send_next")
                        if "send_next" in fwd_wait_handles
                        else None
                    )
                    if "recv_prev" in fwd_wait_handles:
                        recv_prev_wait_handles.append(fwd_wait_handles.pop("recv_prev"))
                # isend() copies asynchronously; wait until the copy is done before
                # freeing the source buffer, otherwise the next PP stage gets corrupted data.
                if send_next_wait_handle is not None and config.deallocate_pipeline_outputs:
                    send_next_wait_handle.wait()
                    send_next_wait_handle = None
                # assert fwd_wait_handles is not None

                # Put input_tensor and output_tensor_grad in data structures in the
                # right location.
                if recv_prev:
                    input_tensors[next_forward_model_chunk_id].append(
                        fwd_recv_buffer[forward_k % fwd_recv_buffer_size]
                    )
                    fwd_recv_buffer[(forward_k + 1) % fwd_recv_buffer_size] = None

                return output_tensor

            # Sync backward recv
            def pp_pre_backward(vp_stage=None):
                nonlocal recv_next_wait_handles
                if vp_stage is None:
                    vp_stage = get_model_chunk_id(backward_k, forward=False)
                if not (_is_vp_last_stage(vp_stage=vp_stage) and is_pp_last_stage(pp_group)):
                    if config.overlap_p2p_comm_warmup_flush:
                        assert recv_next_wait_handles, (
                            f'pp rank {pipeline_parallel_rank}, bwd iteration {backward_k}, '
                            'should have registered recv next handle'
                        )
                        recv_next_wait_handle = recv_next_wait_handles.pop(0)
                        recv_next_wait_handle.wait()
                    else:
                        if recv_next_wait_handles is not None and recv_next_wait_handles:
                            recv_next_wait_handle = recv_next_wait_handles.pop(0)
                            recv_next_wait_handle.wait()

            # Async backward send / receive
            def pp_post_backward(input_tensor_grad, vp_stage=None):
                nonlocal send_prev_wait_handle
                nonlocal bwd_wait_handles
                nonlocal recv_next_wait_handles
                if vp_stage is None:
                    vp_stage = get_model_chunk_id(backward_k, forward=False)
                # First virtual stage no activation gradient tensor to send.
                if _is_vp_first_stage(vp_stage=vp_stage) and is_pp_first_stage(pp_group):
                    input_tensor_grad = None

                recv_next, next_backward_model_chunk_id = recv_tensor_from_previous_stage(
                    backward_k, forward=False
                )

                (bwd_recv_buffer[backward_k % bwd_recv_buffer_size], bwd_wait_handles) = (
                    p2p_communicator.send_backward_recv_backward(
                        input_tensor_grad,
                        recv_next=recv_next,
                        tensor_shape=tensor_shape,
                        overlap_p2p_comm=True,
                    )
                )
                if send_prev_wait_handle is not None:
                    send_prev_wait_handle.wait()
                if bwd_wait_handles is not None:
                    send_prev_wait_handle = (
                        bwd_wait_handles.pop("send_prev")
                        if "send_prev" in bwd_wait_handles
                        else None
                    )
                    if "recv_next" in bwd_wait_handles:
                        recv_next_wait_handles.append(bwd_wait_handles.pop("recv_next"))

                # Put input_tensor and output_tensor_grad in data structures in the
                # right location.

                if recv_next:
                    output_tensor_grads[next_backward_model_chunk_id].append(
                        bwd_recv_buffer[backward_k % bwd_recv_buffer_size]
                    )
                    bwd_recv_buffer[(backward_k + 1) % bwd_recv_buffer_size] = None
                return input_tensor_grad

            output_tensor, input_tensor_grad = forward_backward_helper_wrapper(
                f_virtual_microbatch_id=forward_k,
                b_virtual_microbatch_id=backward_k,
                pre_forward=pp_pre_forward,
                pre_backward=pp_pre_backward,
                post_forward=pp_post_forward,
                post_backward=pp_post_backward,
                checkpoint_activations_microbatch=checkpoint_activations_microbatch,
            )

        else:  # No p2p overlap.
            backward_k = k
            output_tensor, input_tensor_grad = forward_backward_helper_wrapper(
                f_virtual_microbatch_id=forward_k,
                b_virtual_microbatch_id=backward_k,
                checkpoint_activations_microbatch=checkpoint_activations_microbatch,
            )
            # Send output_tensor and input_tensor_grad, receive input_tensor
            # and output_tensor_grad.

            # Determine if current stage has anything to send in either direction,
            # otherwise set tensor to None.
            forward_model_chunk_id = get_model_chunk_id(forward_k, forward=True)
            if _is_vp_last_stage(vp_stage=forward_model_chunk_id) and is_pp_last_stage(pp_group):
                output_tensor = None

            backward_model_chunk_id = get_model_chunk_id(backward_k, forward=False)
            if _is_vp_first_stage(vp_stage=backward_model_chunk_id) and is_pp_first_stage(pp_group):
                input_tensor_grad = None

            recv_prev, next_forward_model_chunk_id = recv_tensor_from_previous_stage(
                forward_k, forward=True
            )

            recv_next, next_backward_model_chunk_id = recv_tensor_from_previous_stage(
                backward_k, forward=False
            )

            # If last iteration, don't receive; we already received one extra
            # before the start of the for loop.
            if k == (num_microbatches_remaining - 1):
                recv_prev = False

            # Communicate tensors.
            (input_tensor, output_tensor_grad) = (
                p2p_communicator.send_forward_backward_recv_forward_backward(
                    output_tensor,
                    input_tensor_grad,
                    recv_prev=recv_prev,
                    recv_next=recv_next,
                    tensor_shape=tensor_shape,
                )
            )
            deallocate_output_tensor(output_tensor, config.deallocate_pipeline_outputs)
            # Put input_tensor and output_tensor_grad in data structures in the
            # right location.
            if recv_prev:
                input_tensors[next_forward_model_chunk_id].append(input_tensor)
            if recv_next:
                output_tensor_grads[next_backward_model_chunk_id].append(output_tensor_grad)

    deallocate_output_tensor(output_tensor, config.deallocate_pipeline_outputs)
    nvtx_range_pop(suffix="steady")

    # Run cooldown backward passes (flush out pipeline) for the last model chunk.
    nvtx_range_push(suffix="cooldown")
    curr_vp_stage = config.virtual_pipeline_model_parallel_size - 1
    if not forward_only:
        if bwd_wait_handles is not None:
            for bwd_wait_handle in bwd_wait_handles.values():
                bwd_wait_handle.wait()

        if are_all_microbatches_in_warmup:
            output_tensor_grads[num_model_chunks - 1].append(
                p2p_communicator.recv_backward(
                    tensor_shape,
                    is_last_stage=(
                        _is_vp_last_stage(vp_stage=curr_vp_stage) and is_pp_last_stage(pp_group)
                    ),
                )
            )
        for k in range(num_microbatches_remaining, total_num_microbatches):
            cur_model_chunk_id = get_model_chunk_id(k, forward=False)
            if (
                not (_is_vp_last_stage(vp_stage=cur_model_chunk_id) and is_pp_last_stage(pp_group))
                and k != 0
            ):
                if config.overlap_p2p_comm_warmup_flush:
                    assert recv_next_wait_handles, (
                        f'pp rank {pipeline_parallel_rank}, backward iteration {k}, '
                        'should have registered recv next handle'
                    )
                    recv_next_wait_handle = recv_next_wait_handles.pop(0)
                    recv_next_wait_handle.wait()
                else:
                    if recv_next_wait_handles is not None and recv_next_wait_handles:
                        recv_next_wait_handle = recv_next_wait_handles.pop(0)
                        recv_next_wait_handle.wait()

            recv_next, next_backward_model_chunk_id = recv_tensor_from_previous_stage(
                k, forward=False
            )

            if k == (total_num_microbatches - 1):
                recv_next = False

            # Prefetch recv for backward iteration k+1 for non last ranks.
            if config.overlap_p2p_comm_warmup_flush and not is_pp_last_stage(
                p2p_communicator.pp_group
            ):
                bwd_recv_buffer[k % bwd_recv_buffer_size], bwd_wait_recv_handles = (
                    p2p_communicator.send_backward_recv_backward(
                        input_tensor_grad=None,  # No input_tensor_grad to send.
                        recv_next=recv_next,
                        tensor_shape=tensor_shape,
                        overlap_p2p_comm=True,
                    )
                )

                if bwd_wait_recv_handles:
                    recv_next_wait_handles.append(bwd_wait_recv_handles.pop("recv_next"))

            _, input_tensor_grad = forward_backward_helper_wrapper(b_virtual_microbatch_id=k)

            # First virtual stage no activation gradient tensor to send.
            if _is_vp_first_stage(vp_stage=cur_model_chunk_id) and is_pp_first_stage(pp_group):
                input_tensor_grad = None

            if config.overlap_p2p_comm_warmup_flush:
                if not is_pp_last_stage(p2p_communicator.pp_group):
                    _, bwd_wait_handles = p2p_communicator.send_backward_recv_backward(
                        input_tensor_grad,
                        recv_next=False,
                        tensor_shape=tensor_shape,
                        overlap_p2p_comm=True,
                    )
                else:
                    bwd_recv_buffer[k % bwd_recv_buffer_size], bwd_wait_handles = (
                        p2p_communicator.send_backward_recv_backward(
                            input_tensor_grad,
                            recv_next=recv_next,
                            tensor_shape=tensor_shape,
                            overlap_p2p_comm=True,
                        )
                    )

                if send_prev_wait_handle is not None:
                    send_prev_wait_handle.wait()
                if bwd_wait_handles is not None:
                    send_prev_wait_handle = (
                        bwd_wait_handles.pop("send_prev")
                        if "send_prev" in bwd_wait_handles
                        else None
                    )
                    if "recv_next" in bwd_wait_handles:
                        recv_next_wait_handles.append(bwd_wait_handles.pop("recv_next"))
                if recv_next:
                    output_tensor_grads[next_backward_model_chunk_id].append(
                        bwd_recv_buffer[k % bwd_recv_buffer_size]
                    )
                    bwd_recv_buffer[(k + 1) % bwd_recv_buffer_size] = None

            else:
                output_tensor_grad = p2p_communicator.send_backward_recv_backward(
                    input_tensor_grad, recv_next=recv_next, tensor_shape=tensor_shape
                )

                if recv_next:
                    output_tensor_grads[next_backward_model_chunk_id].append(output_tensor_grad)

        if send_prev_wait_handle is not None:
            send_prev_wait_handle.wait()

        # Launch any remaining grad reductions.
        enable_grad_sync()
        if config.grad_sync_func is not None:
            for model_chunk_id in range(num_model_chunks):
                if model_chunk_id not in synchronized_model_chunks:
                    config.grad_sync_func[model_chunk_id](model[model_chunk_id].parameters())
                    synchronized_model_chunks.add(model_chunk_id)
    nvtx_range_pop(suffix="cooldown")

    nvtx_range_push(suffix="misc")
    assert (
        not recv_prev_wait_handles
    ), 'recv_prev_wait_handles should be cleared at the end of a step'
    assert (
        not recv_next_wait_handles
    ), 'recv_next_wait_handles should be cleared at the end of a step'

    if config.finalize_model_grads_func is not None and not forward_only:

        # If defer_embedding_wgrad_compute is enabled we need to do the
        # weight gradient GEMM's here.
        finish_embedding_wgrad_compute(
            config, embedding_module, p2p_communicator.is_pp_last_stage, tp_group
        )

        # Finalize model grads (perform full grad all-reduce / reduce-scatter for
        # data parallelism, layernorm all-reduce for sequence parallelism, and
        # embedding all-reduce for pipeline parallelism).

        config.finalize_model_grads_func(
            model,
            total_num_tokens if config.calculate_per_token_loss else None,
            pg_collection=pg_collection,
            force_all_reduce=force_all_reduce,
        )

    if getattr(config, 'fine_grained_activation_offloading', False):
        off_interface.reset()
    # Restore config.grad_sync_func and config.param_sync_func.
    if forward_only:
        config.grad_sync_func, config.param_sync_func = grad_sync_func, param_sync_func

    if config.timers is not None:
        config.timers('forward-backward').stop()

    if hasattr(config, 'cuda_graph_impl') and config.cuda_graph_impl == "local":
        create_cudagraphs()
    nvtx_range_pop(suffix="misc")

    return forward_data_store


def get_tensor_shapes(
    *,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length: int,
    config,
    tp_group: Optional[torch.distributed.ProcessGroup] = None,
    cp_group: Optional[torch.distributed.ProcessGroup] = None,
):
    """Determine tensor shapes for pipeline communication.

    Returns [()] for variable_seq_lengths mode (shapes exchanged dynamically),
    or computed shapes for fixed sequence length mode.
    """
    tensor_shapes = []

    if config.variable_seq_lengths:
        # Shapes exchanged dynamically during P2P communication
        tensor_shapes.append(())
        return tensor_shapes

    # Fixed sequence lengths - compute shape
    effective_seq_length = decoder_seq_length if decoder_seq_length is not None else seq_length
    effective_seq_length = effective_seq_length // cp_group.size()

    if config.sequence_parallel:
        effective_seq_length = effective_seq_length // tp_group.size()

    tensor_shapes.append((effective_seq_length, micro_batch_size, config.hidden_size))
    return tensor_shapes


@nvtx_decorator()
def forward_backward_pipelining_without_interleaving(
    *,
    forward_step_func,
    data_iterator: Union[Iterator, List[Iterator]],
    model: Union[torch.nn.Module, List[torch.nn.Module]],
    num_microbatches: int,
    seq_length: int,
    micro_batch_size: int,
    decoder_seq_length: Optional[int] = None,
    forward_only: bool = False,
    collect_non_loss_data: bool = False,
    first_val_step: Optional[bool] = None,
    adjust_tensor_shapes_fn: Optional[Callable] = None,
    p2p_communicator: Optional[P2PCommunicator] = None,
    pg_collection: Optional[
        Union[ProcessGroupCollection, MultiModuleProcessGroupCollection]
    ] = None,
    force_all_reduce: Optional[bool] = False,
):
    """Run non-interleaved 1F1B schedule, with communication between pipeline
    stages. Returns dictionary with losses if the last stage, empty dict otherwise."""

    if isinstance(model, list):
        assert (
            len(model) == 1
        ), "non-interleaved pipeline-parallel schedule does not support model chunking"
        model = model[0]
    if isinstance(data_iterator, list):
        assert (
            len(data_iterator) == 1
        ), "non-interleaved pipeline-parallel schedule does not support model chunking"
        data_iterator = data_iterator[0]

    config = get_model_config(model)
    if config.overlap_p2p_comm:
        raise ValueError(
            "Non-interleaved pipeline parallelism does not support overlapping p2p communication"
        )

    tp_group, cp_group, cp_size = None, None, None

    # Determine if this is a multi-module pipeline
    # (used for validation and backward function selection)
    is_multimodule = isinstance(pg_collection, MultiModuleProcessGroupCollection) or isinstance(
        p2p_communicator, MultiModulePipelineCommunicator
    )

    if p2p_communicator is None and pg_collection is None:
        # Default: single-module with parallel_state groups
        p2p_communicator = P2PCommunicator(
            pp_group=parallel_state.get_pipeline_model_parallel_group(), config=config
        )
        pg_collection = _build_default_pg_collection()
        tp_group = pg_collection.tp
        cp_group = pg_collection.cp
        cp_size = cp_group.size()

    elif p2p_communicator is not None and pg_collection is not None:
        assert hasattr(p2p_communicator, 'config'), "p2p_communicator must have a config"

        if is_multimodule:
            # Multi-module: use language model's CP size for loss scaling
            if not config.variable_seq_lengths:
                raise ValueError(
                    "config.variable_seq_lengths=True required for multi-module pipelines"
                )
            if pg_collection.has_language_model():
                cp_size = pg_collection.get_language_model_cp_size()
            else:
                # Encoder-only ranks should not use CP loss scaling.
                cp_size = None

        elif isinstance(pg_collection, ProcessGroupCollection):
            # Single-module: extract tp/cp groups and cp_size
            assert hasattr(pg_collection, 'tp'), "pg_collection must have tp"
            assert hasattr(pg_collection, 'cp'), "pg_collection must have cp"
            tp_group = pg_collection.tp
            cp_group = pg_collection.cp
            cp_size = cp_group.size()

        else:
            raise TypeError(
                f"pg_collection must be ProcessGroupCollection or "
                f"MultiModuleProcessGroupCollection, got {type(pg_collection)}"
            )
    else:
        raise ValueError("Provide both p2p_communicator and pg_collection, or neither")

    # Needed only when gradients are finalized in M-Core
    if config.finalize_model_grads_func is not None and not forward_only:
        embedding_module = clear_embedding_activation_buffer(
            config, model, p2p_communicator.is_pp_last_stage
        )

    if config.timers is not None:
        config.timers('forward-backward', log_level=1).start(barrier=config.barrier_with_L1_time)

    if getattr(config, "moe_paged_stash", False):
        paged_stash_reset(enabled=not forward_only, config=config)

    # Disable async grad reductions
    no_sync_func = config.no_sync_func
    if no_sync_func is None:
        no_sync_func = contextlib.nullcontext
    no_sync_context = None

    def disable_grad_sync():
        """Disable asynchronous grad reductions"""
        nonlocal no_sync_context
        if no_sync_context is None:
            no_sync_context = no_sync_func()
            no_sync_context.__enter__()

    def enable_grad_sync():
        """Enable asynchronous grad reductions"""
        nonlocal no_sync_context
        if no_sync_context is not None:
            no_sync_context.__exit__(None, None, None)
            no_sync_context = None

    disable_grad_sync()

    # Compute number of warmup microbatches.
    num_warmup_microbatches = p2p_communicator.total_stages - p2p_communicator.current_stage - 1
    num_warmup_microbatches = min(num_warmup_microbatches, num_microbatches)
    num_microbatches_remaining = num_microbatches - num_warmup_microbatches

    # Checkpoint the activations of partial Transformer layers in a number of micro-batches
    # within the maximum outstanding micro-batch backpropagations.
    # Micro-batches with the ids less than 'num_microbatches_with_partial_activation_checkpoints'
    # checkpoint partial Transformer layers (or skip checkpointing) and
    # the rest of micro-batches within a window of micro-batches checkpoint
    # all Transformer layers. The window of micro-batches is set by the maximum
    # outstanding backpropagations and becomes smaller at later pipeline stages.
    # Please refer the appendix C in https://arxiv.org/pdf/2205.05198.pdf
    max_outstanding_backprops = None
    if config.num_microbatches_with_partial_activation_checkpoints is not None:
        max_outstanding_backprops = num_warmup_microbatches + 1

    # Select backward function based on whether multi-module or single-module
    if is_multimodule:
        backward_func = partial(
            backward_step_multimodule,
            language_model_module_name=pg_collection.language_model_module_name,
        )
    else:
        backward_func = backward_step

    recv_tensor_shapes = get_tensor_shapes(
        seq_length=seq_length,
        micro_batch_size=micro_batch_size,
        decoder_seq_length=decoder_seq_length,
        config=config,
        tp_group=tp_group,
        cp_group=cp_group,
    )
    send_tensor_shapes = get_tensor_shapes(
        seq_length=seq_length,
        micro_batch_size=micro_batch_size,
        decoder_seq_length=decoder_seq_length,
        config=config,
        tp_group=tp_group,
        cp_group=cp_group,
    )
    if adjust_tensor_shapes_fn is not None:
        recv_tensor_shapes, send_tensor_shapes = adjust_tensor_shapes_fn(
            recv_tensor_shapes, send_tensor_shapes
        )

    # Input, output tensors only need to be saved when doing backward passes
    input_tensors = None
    output_tensors = None
    total_num_tokens = torch.zeros([], dtype=torch.int, device="cuda")

    if not forward_only:
        input_tensors = []
        output_tensors = []
    forward_data_store = []

    # Run warmup forward passes.
    for i in range(num_warmup_microbatches):
        # Decide to checkpoint all layers' activations of the current micro-batch
        if max_outstanding_backprops is not None:
            checkpoint_activations_microbatch = (
                i % max_outstanding_backprops
                >= config.num_microbatches_with_partial_activation_checkpoints
            )
        else:
            checkpoint_activations_microbatch = None

        input_tensor = p2p_communicator.recv_forward(
            recv_tensor_shapes, p2p_communicator.is_pp_first_stage
        )
        output_tensor, num_tokens = forward_step(
            forward_step_func,
            data_iterator,
            model,
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            cp_group_size=cp_size,
            collect_non_loss_data=collect_non_loss_data,
            checkpoint_activations_microbatch=checkpoint_activations_microbatch,
            is_first_microbatch=check_first_val_step(first_val_step, forward_only, i == 0),
            current_microbatch=i,
            is_last_stage=p2p_communicator.is_pp_last_stage,
        )
        p2p_communicator.send_forward(output_tensor, p2p_communicator.is_pp_last_stage)
        total_num_tokens += num_tokens

        if not forward_only:
            input_tensors.append(input_tensor)
            output_tensors.append(output_tensor)
            deallocate_output_tensor(output_tensor, config.deallocate_pipeline_outputs)

    # Before running 1F1B, need to receive first forward tensor.
    # If all microbatches are run in warmup / cooldown phase, then no need to
    # receive this tensor here.
    if num_microbatches_remaining > 0:
        input_tensor = p2p_communicator.recv_forward(
            recv_tensor_shapes, p2p_communicator.is_pp_first_stage
        )

    # Run 1F1B in steady state.
    for i in range(num_microbatches_remaining):
        last_iteration = i == (num_microbatches_remaining - 1)

        # Decide to checkpoint all layers' activations of the current micro-batch
        if max_outstanding_backprops is not None:
            checkpoint_activations_microbatch = (
                (i + num_warmup_microbatches) % max_outstanding_backprops
            ) >= config.num_microbatches_with_partial_activation_checkpoints
        else:
            checkpoint_activations_microbatch = None

        output_tensor, num_tokens = forward_step(
            forward_step_func,
            data_iterator,
            model,
            num_microbatches,
            input_tensor,
            forward_data_store,
            config,
            cp_group_size=cp_size,
            collect_non_loss_data=collect_non_loss_data,
            checkpoint_activations_microbatch=checkpoint_activations_microbatch,
            is_first_microbatch=check_first_val_step(
                first_val_step, forward_only, (i == 0) and (num_warmup_microbatches == 0)
            ),
            current_microbatch=i + num_warmup_microbatches,
            is_last_stage=p2p_communicator.is_pp_last_stage,
        )
        total_num_tokens += num_tokens

        if forward_only:
            p2p_communicator.send_forward(output_tensor, p2p_communicator.is_pp_last_stage)
            if not last_iteration:
                input_tensor = p2p_communicator.recv_forward(
                    recv_tensor_shapes, p2p_communicator.is_pp_first_stage
                )
        else:
            output_tensor_grad = p2p_communicator.send_forward_recv_backward(
                output_tensor, send_tensor_shapes, p2p_communicator.is_pp_last_stage
            )

            # Add input_tensor and output_tensor to end of list.
            input_tensors.append(input_tensor)
            output_tensors.append(output_tensor)
            deallocate_output_tensor(output_tensor, config.deallocate_pipeline_outputs)

            # Pop input_tensor and output_tensor from the start of the list for
            # the backward pass.
            input_tensor = input_tensors.pop(0)
            output_tensor = output_tensors.pop(0)

            # Enable grad sync for the last microbatch in the batch if the full
            # backward pass completes in the 1F1B stage.
            if num_warmup_microbatches == 0 and last_iteration:
                if config.grad_sync_func is None or p2p_communicator.is_pp_first_stage:
                    enable_grad_sync()

            input_tensor_grad = backward_func(
                input_tensor, output_tensor, output_tensor_grad, config
            )

            if last_iteration:
                input_tensor = None
                p2p_communicator.send_backward(
                    input_tensor_grad, p2p_communicator.is_pp_first_stage
                )
            else:
                input_tensor = p2p_communicator.send_backward_recv_forward(
                    input_tensor_grad, recv_tensor_shapes, p2p_communicator.is_pp_first_stage
                )

    # Run cooldown backward passes.
    if not forward_only:
        for i in range(num_warmup_microbatches):

            # Enable async grad reduction in the last backward pass
            # Note: If grad sync function is provided, only enable
            # async grad reduction in first pipeline stage. Other
            # pipeline stages do grad reduction during pipeline
            # bubble.
            if i == num_warmup_microbatches - 1:
                if config.grad_sync_func is None or p2p_communicator.is_pp_first_stage:
                    enable_grad_sync()

            input_tensor = input_tensors.pop(0)
            output_tensor = output_tensors.pop(0)

            output_tensor_grad = p2p_communicator.recv_backward(
                send_tensor_shapes, p2p_communicator.is_pp_last_stage
            )

            input_tensor_grad = backward_func(
                input_tensor, output_tensor, output_tensor_grad, config
            )

            p2p_communicator.send_backward(input_tensor_grad, p2p_communicator.is_pp_first_stage)

        # Launch any remaining grad reductions.
        if no_sync_context is not None:
            enable_grad_sync()
            if config.grad_sync_func is not None:
                config.grad_sync_func(model.parameters())

    if config.finalize_model_grads_func is not None and not forward_only:

        # If defer_embedding_wgrad_compute is enabled we need to do the
        # weight gradient GEMM's here.
        finish_embedding_wgrad_compute(
            config, embedding_module, p2p_communicator.is_pp_last_stage, tp_group
        )

        # Finalize model grads (perform full grad all-reduce / reduce-scatter for
        # data parallelism, layernorm all-reduce for sequence parallelism, and
        # embedding all-reduce for pipeline parallelism).
        config.finalize_model_grads_func(
            [model],
            total_num_tokens if config.calculate_per_token_loss else None,
            pg_collection=pg_collection,
            force_all_reduce=force_all_reduce,
        )

    if getattr(config, 'fine_grained_activation_offloading', False):
        off_interface.reset()

    if config.timers is not None:
        config.timers('forward-backward').stop()

    if hasattr(config, 'cuda_graph_impl') and config.cuda_graph_impl == "local":
        create_cudagraphs()

    return forward_data_store
