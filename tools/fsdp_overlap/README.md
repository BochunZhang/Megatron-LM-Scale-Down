# Static FSDP overlap policies (experimental)

Use one GPU per process and one symmetric FSDP communicator per training graph.
The controlled kernels are the mixed AG/RS mbarrier plans. Standard NCCL,
single-direction plans, other process groups and validation graphs keep their
scheduling. A global request suppresses paired FSDP issue on every member of
that LSA team so a foreground collective can use the links.

## Build

Start with a fresh NCCL v2.32.3-1 checkout at
`12df1a11afad322be5a204a2db890161cbf8131d`. Use the base and mbarrier patches
from Megatron-Bridge `bd06663d84a61dc3c8fc1cdda1a8d077ead7134f`.
Set MCORE, BRIDGE, NCCL, CUDA_HOME and NVBIT_CORE to absolute paths.
NVBIT_CORE points at the core directory from NVBit 1.8.2 for the host architecture.
Use an empty build directory. The following example targets GB200.

```bash
p="$BRIDGE/install/patches/nccl-2.32.3-persistent-multimem-ag-rs"
cat "$p.patch" "$p-mbarrier.patch" | git -C "$NCCL" apply -
git -C "$NCCL" apply "$MCORE/tools/fsdp_overlap/nccl.patch"
make -C "$NCCL" src.build BUILDDIR="$NCCL/build" CUDA_HOME="$CUDA_HOME" \
  NVCC_GENCODE='-gencode=arch=compute_100,code=sm_100' \
  PERSISTENT_GENCODE='-gencode=arch=compute_100a,code=sm_100a -DNCCL_PERSISTENT_FP8 -DNCCL_MULTIMEM_BF16_PLAN'
bash "$MCORE/tools/fsdp_overlap/build.sh" sm_100
nm -D "$NCCL/build/lib/libnccl.so" | grep ncclFsdpOverlapV1
export NCCL_MULTIMEM_MBARRIER=1
export LD_PRELOAD="$PWD/fsdp_overlap.so:$NCCL/build/lib/libnccl.so.2"
```

For Hopper use 90 and 90a and omit NCCL_PERSISTENT_FP8. Rebuild the full
library because plan entry size changes. Check the process loads only this
NCCL. The controller puts paired plans in the default memory sync domain and
turns off programmatic stream serialization for those launches.

## Three fresh training processes

Use the same training inputs and configuration in all stages. Start from an
existing working Megatron FSDP launch with the following settings.

```text
--use-megatron-fsdp --data-parallel-sharding-strategy optim_grads_params
--cuda-graph-impl full_iteration --cuda-graph-warmup-steps 3
--no-check-for-nan-in-loss-and-grad --fsdp3-persistent-kernel-rs-ag
--fsdp3-launch-comm-first --fsdp3-strong-sync --fsdp3-ag-warps 6 --fsdp3-rs-warps 6
```

Keep the validated forward and backward RMSNorm SM margins for the GPU and
communication CTA count. Use symmetric 4+4, 6+6 or 8+8, zero fixed pacing,
no TE TP QoS, no CE and a fixed MCORE_FSDP_PERSISTENT_CTAS. Use a fresh
shared output directory and the literal global rank placeholder below.

1. Add `--fsdp-overlap-specification 'inventory:run/r{rank}.json'` and run
   through capture. This records the source DAG and a configuration digest.
2. Select candidate names on the host. For example, the command below requests
   five repetitions and a 5% minimum median slowdown. It records skipped nodes
   and reasons. Use the mangled names from the inventory to refine the regex.

   ```bash
   python "$MCORE/tools/fsdp_overlap/calibrate.py" run/r[0-9]*.json \
     --match 'gemm|Gemm|RMSNorm|ncclDevKernel' --repeats 5 --threshold 0.05
   ```

   Launch with `--fsdp-overlap-specification 'run/r{rank}.measure.json'`
   for at least `warmup + repeats * (FSDP group size + 3)` training iterations.
   Each replay consumes a real training iteration. Never replay the same
   optimizer step solely for timing. Each GPU reserves 64 MiB per group member
   plus a control page. A probe exceeding 30 seconds invalidates the run.
   Retain the per-rank .samples.json and .policy.json files.
3. Inspect the measured actions. Launch with
   `--fsdp-overlap-specification 'run/r{rank}.measure.policy.json'`.
   The training graph must match the inventory. Each target has a node index
   and action, for example `{"node": 145, "action": "global"}`. Empty targets
   leave the rank responsive to remote requests. Graph recapture requires a
   new process. Call `close_overlap()` before destroying process groups in custom
   training loops. The standard training loop closes the window.

## Interpretation and checks

The original graph remains present in every condition. The extra long probe
uses independent symmetric buffers for synthetic multimem AG stores and RS
loads. Its parked and busy variants use the same CTA cluster and warp split.
All probe CTAs must start before the timed replay. Each rank takes a turn
parking only its own traffic. The instrument measures first observed entry to
last observed EXIT, including instrumentation cost. Compare matched medians.

| Action | Comparison | Response |
| --- | --- | --- |
| sm | All probes parked vs no probe | Finish a tile, checkpoint per warp, retire the cluster and resume after the marked kernels |
| local | All busy vs only this rank parked | Hold paired issue at the read/store boundary on this GPU |
| global | Only this rank parked vs all parked | Hold paired issue across the FSDP team |

The total busy vs no-probe slowdown must also meet the threshold. Mixed effects
are retained and prioritized global, SM, local. These are intervention-based
classifications. The local comparison alone cannot isolate HBM from cache,
power or fabric contention. Cluster CTAs are a residency proxy. Verify the
actual SM distribution and probe throughput separately.

NVBit accounts for predicated EXIT lanes across the whole launch. The last
retiring thread group increments the next request and decrements the current
one. Only fully ordered occurrences of a function with an unambiguous direct
kernel predecessor are supported. Partial edges cannot establish full
retirement. The SM continuation waits for all SM targets in its batch, so a
yield may span the gap between two targets. Pauses are asynchronous. Scalar
tails and work already issued can proceed. There is no link-drain guarantee.

Before performance use, compare against an uninstrumented run and an empty
policy with identical seeds, graph scope and data. Check exact AG/RS outputs,
loss, gradients, repeated replay and partial stripes. Check rank skew and
overlapping global requests for progress. The first application replay and
shutdown check zero request counts and equal yield/resume counts. Inspect
local_holds, global_holds and yields for actual consumption. A zero count
does not demonstrate that the requested intervention worked. Validate
end-to-end time separately from instrumented measurements.
