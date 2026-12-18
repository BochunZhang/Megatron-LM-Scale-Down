# FSDP3 persistent AG/RS warp specialization

Use the Megatron-Bridge installer `install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh`
with NCCL 2.32.3-1 (`12df1a11afad322be5a204a2db890161cbf8131d`).
The installer with the `-v2` suffix preserves the pre-warp implementation.

For Bridge, add `--fsdp3-warp-specialization 6 10` to the FSDP3 launcher.
For Megatron-LM, use `--fsdp3-ag-warps 6 --fsdp3-rs-warps 10` with
FSDP3 and registered symmetric buffers. For a direct DDP config, enable
`fsdp3_persistent_kernel_rs_ag` and `fsdp3_ag_rs_overlap`, and set
`fsdp3_ag_warps` and `fsdp3_rs_warps`. Both counts default to zero for
the existing serial or disjoint-CTA path.

Each mixed batch uses the same positive counts on every rank and task.
The first AG warps perform STMC and the remaining RS warps perform LDMC.
The counts sum to 16. `NCCL_SYM_CTAS` selects 1, 2 or 4 physical CTAs.
RS descriptors precede AG descriptors. The two directions must use disjoint
buffers. An unmatched tail keeps its assigned warps and joins the round
barrier. Single-direction batches use the original full-CTA implementation.

Eager execution calls `ncclMultimemStartWarp` and publishes FIFO tickets.
Full iteration capture calls `ncclMultimemPlanRecordWarp` with graph-owned
HBM storage. Replay uses the recorded layout, so recapture after changes.
Both modes launch `ncclSymkDevKernel_Persistent_Multimem_Kernel_warp_specialization`.

## Verification

The Bridge launcher tests and isolated CPU submission tests cover argument
propagation, plan storage, stream joins and invalid layouts. Native compilation,
multi-GPU correctness and timing require a CUDA host. From Bridge, run for
example on two Hopper GPUs with NVLink:

```bash
script=install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh
bash "$script" --arch sm_90 --smoke-test 2 --ctas 2 --warp-specialization 6 10
bash "$script" --arch sm_90 --check-only --graph-test 2 --ctas 2 --warp-specialization 6 10
```

Use `--arch sm_100` for GB200. Compare training outputs with the original
kernel on matched inputs before interpreting throughput.
