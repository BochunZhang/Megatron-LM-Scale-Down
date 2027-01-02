# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static, per-node FSDP overlap policies for full iteration training graphs."""

import ctypes as ct
import hashlib
import json
import logging
import math
import os
import statistics
from collections import defaultdict
from graphlib import TopologicalSorter
from pathlib import Path

PTR = ct.c_void_p
PAIRED = "ncclSymkDevKernel_Persistent_Multimem_Kernel_warp_mbarrier"
RESUME = "fsdpOverlapResume"
ACTIONS = {"local": 1, "global": 2, "sm": 3}


def classify(samples, threshold):
    """Compare matched duration samples with SM residency held fixed for pause tests."""
    if not 0 < threshold < 1 or set(samples) != {"solo", "parked", "busy", "local"}:
        raise ValueError("Expected a fractional threshold and all four probe conditions")
    if len({len(v) for v in samples.values()}) != 1 or len(samples["solo"]) < 3:
        raise ValueError("Require at least three matched repetitions")
    if any(not math.isfinite(x) or x <= 0 for row in samples.values() for x in row):
        raise ValueError("Expected positive finite durations")
    t = {k: statistics.median(v) for k, v in samples.items()}
    effects = {
        "sm": t["parked"] / t["solo"] - 1,
        "local": t["busy"] / t["local"] - 1,
        "global": t["local"] / t["parked"] - 1,
    }
    # A local stop cannot suppress traffic issued by the other ranks.
    action = next((k for k in ("global", "sm", "local") if effects[k] >= threshold), None)
    if t["busy"] < (1 + threshold) * t["solo"]:
        action = None
    return action, effects


def _check(rc):
    if rc:
        raise RuntimeError(f"FSDP overlap CUDA/NCCL/tool error {rc}")


class _Params(ct.Structure):
    _fields_ = [("func", PTR), ("dims", ct.c_uint * 7), ("rest", PTR * 4)]


def _serialize_programmatic(driver, handle, nodes, rows, attrs):
    """Replace single-input PDL edges with completion edges before graph instantiation."""
    rewrites = []
    for i, row in enumerate(rows):
        if len(row["parents"]) != 1 or not row.get("partial"):
            continue
        prev = row["parents"][0]
        attr = attrs[prev, i]
        if attr >> 16 != 1 or any(
            rows[j].get("kind") != 0 or rows[j]["name"] in (PAIRED, RESUME)
            for j in (prev, i)
        ):
            continue
        rewrites.append((prev, i, attr))
    if not rewrites:
        return
    count = len(rewrites)
    src = (PTR * count)(*(nodes[a] for a, _, _ in rewrites))
    dst = (PTR * count)(*(nodes[b] for _, b, _ in rewrites))
    original = (ct.c_uint64 * count)(*(v for _, _, v in rewrites))
    _check(driver.cuGraphRemoveDependencies_v2(handle, src, dst, original, ct.c_size_t(count)))
    _check(driver.cuGraphAddDependencies_v2(handle, src, dst, None, ct.c_size_t(count)))
    for _, i, attr in rewrites:
        rows[i]["serialized_pdl"] = attr
        del rows[i]["partial"]
    logging.getLogger(__name__).info("FSDP overlap serialized %d foreground PDL edges", count)


def _inventory(driver, graph):
    handle = PTR(graph.raw_cuda_graph())
    n = ct.c_size_t()
    _check(driver.cuGraphGetNodes(handle, None, ct.byref(n)))
    nodes = (PTR * n.value)()
    _check(driver.cuGraphGetNodes(handle, nodes, ct.byref(n)))

    def local_id(node):
        value = ct.c_uint()
        _check(driver.cuGraphNodeGetLocalId(PTR(node), ct.byref(value)))
        return value.value

    if hasattr(driver, "cuGraphNodeGetLocalId"):
        nodes = sorted(nodes, key=local_id)
    ids = {node: i for i, node in enumerate(nodes)}
    rows = []
    for node in nodes:
        kind = ct.c_int()
        _check(driver.cuGraphNodeGetType(PTR(node), ct.byref(kind)))
        row = dict(kind=kind.value, parents=[])
        if kind.value == 0:
            p, name = _Params(), ct.c_char_p()
            _check(driver.cuGraphKernelNodeGetParams_v2(PTR(node), ct.byref(p)))
            if not p.func:
                raise ValueError("Context-free kernel nodes are unsupported")
            _check(driver.cuFuncGetName(ct.byref(name), PTR(p.func)))
            row.update(name=name.value.decode(), dims=list(p.dims))
        elif kind.value in (4, 13):
            raise ValueError("Child and conditional graphs require separate occurrence tracking")
        rows.append(row)
    edges = driver.cuGraphGetEdges_v2
    _check(edges(handle, None, None, None, ct.byref(n)))
    src, dst = (PTR * n.value)(), (PTR * n.value)()
    attributes = (ct.c_uint64 * n.value)()
    _check(edges(handle, src, dst, attributes, ct.byref(n)))
    attrs = {}
    for a, b, attr in zip(src, dst, attributes):
        if attr:
            attrs[ids[a], ids[b]] = attr
            rows[ids[b]].setdefault("partial", []).append(ids[a])
        rows[ids[b]]["parents"].append(ids[a])
    _serialize_programmatic(driver, handle, nodes, rows, attrs)
    for row in rows:
        row["parents"].sort()
        row.get("partial", []).sort()
    names = [row.get("name") for row in rows]
    if not names.count(RESUME) or names.count(RESUME) != names.count(PAIRED):
        raise ValueError("No controlled multimem plan captured with the overlap extension")
    return nodes, rows


def selector(rows):
    """Build a reusable eligibility check for the captured DAG."""
    parents = {i: row["parents"] for i, row in enumerate(rows)}
    order = list(TopologicalSorter(parents).static_order())
    # Bitsets keep reachability compact even for graphs with thousands of nodes.
    ancestors = {}
    dependencies = {}
    groups = defaultdict(list)
    for i in order:
        bits = all_bits = 0
        for p in parents[i]:
            all_bits |= dependencies[p] | (1 << p)
            if p in rows[i].get("partial", []):
                continue
            bits |= ancestors[p] | (1 << p)
        ancestors[i] = bits
        dependencies[i] = all_bits
        if "name" in rows[i]:
            groups[rows[i]["name"]].append(i)

    def before(i, j):
        return bool(ancestors[j] & (1 << i))

    unordered = {
        name
        for name, uses in groups.items()
        if any(not before(a, b) for a, b in zip(uses, uses[1:]))
    }

    def select(i):
        if type(i) is not int or i not in parents or len(parents[i]) != 1:
            raise ValueError(f"Node {i} needs a unique immediate predecessor")
        if rows[i].get("partial"):
            raise ValueError(f"Invalid action or partial predecessor at node {i}")
        prev = parents[i][0]
        for j in (prev, i):
            name = rows[j].get("name")
            if not name or name.startswith("ncclSymkDevKernel_Persistent") or name == RESUME:
                raise ValueError(f"Unsupported foreground boundary {j}")
            if name in unordered:
                raise ValueError(f"Unordered uses of {name} cannot share an occurrence counter")
        candidates = []
        for resume in groups.get(RESUME, []):
            if len(parents[resume]) != 1:
                raise ValueError("Unexpected resume dependency")
            batch = parents[resume][0]
            if rows[batch].get("name") != PAIRED:
                raise ValueError("Unpaired resume")
            # Launch-first compute waits on a sibling of the paired grid.
            if (
                not (dependencies[i] & ((1 << resume) | (1 << batch)))
                and not (dependencies[batch] & (1 << i))
                and any(before(p, i) for p in parents[batch])
            ):
                candidates.append(resume)
        if not candidates:
            raise ValueError(f"Node {i} is outside an independent paired interval")
        return prev, candidates, groups

    return select


def compile_policy(rows, actions):
    """Resolve ordered occurrences, exit actions and safe continuation dependencies."""
    parents = {i: row["parents"] for i, row in enumerate(rows)}
    select = selector(rows)
    events = defaultdict(lambda: [0, 0])
    extra = []
    for i, action in actions.items():
        if action not in ACTIONS:
            raise ValueError(f"Unknown FSDP overlap action {action}")
        prev, candidates, groups = select(i)
        if events[prev][0]:
            raise ValueError("Two windows share the same predecessor")
        events[prev][0] = events[i][1] = ACTIONS[action]
        if action == "sm":
            if len(candidates) != 1:
                raise ValueError("Ambiguous SM continuation")
            extra.append((i, candidates[0]))
    # One checkpoint launch per batch. If it yields, defer resumption until all
    # SM-sensitive windows in this interval have retired.
    check = TopologicalSorter(parents)
    for i, r in extra:
        check.add(r, i)
    check.prepare()
    plans = {}
    for name in {rows[i]["name"] for i in events}:
        indices = groups[name]
        plans[name] = [(i, *events[i]) for i in indices]
    return plans, extra


def _rebind(old, rows, actions):
    """Match ordered kernel windows when unrelated MoE launches change between captures."""
    def index(graph):
        select = selector(graph)
        pairs = [i for i, r in enumerate(graph) if r.get("name") == RESUME]
        windows = defaultdict(list)
        for i, row in enumerate(graph):
            if "name" not in row:
                continue
            try:
                prev, candidates, groups = select(i)
            except ValueError:
                continue
            if len(candidates) != 1:
                continue
            resume = candidates[0]
            batch = graph[resume]["parents"][0]
            # Preserve the identities of both sides of the boundary and the
            # communicating grid. Local node indices are not stable.
            key = (
                len(pairs), pairs.index(resume),
                tuple((graph[j]["name"], tuple(graph[j]["dims"])) for j in (batch, prev, i)),
                groups[row["name"]].index(i), len(groups[row["name"]]),
            )
            windows[key].append(i)
        return windows

    prior, current = index(old), index(rows)
    matched = {}
    for key, previous in prior.items():
        new = current.get(key, [])
        if len(previous) == len(new) == 1 and previous[0] in actions:
            matched[previous[0]] = new[0]
    if actions and not matched:
        raise RuntimeError("No compatible foreground windows in the recaptured graph")
    return matched


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _dynamic(name):
    return name.startswith(("nvjet_", "cutlass3x_")) or "flash" in name.lower() or "fmha" in name.lower()


def _ptr(tensor):
    return PTR(tensor.data_ptr())


# Instrumented functions embed tool addresses for the lifetime of the CUDA context.
_live = None


class OverlapController:
    """Manage a single training graph and symmetric request window per rank."""

    def __init__(self, path, lib, comm, size, ctas, warps):
        import torch

        global _live
        if _live is not None:
            raise RuntimeError("FSDP NVBit policies require a fresh process for graph recapture")
        rank = torch.distributed.get_rank()
        self.inventory = path.startswith("inventory:")
        if torch.distributed.get_world_size() > 1 and "{rank}" not in path:
            raise ValueError("Use a {rank} placeholder for per-rank policies")
        self.path = Path(path.removeprefix("inventory:").format(rank=rank))
        self.config = dict(
            rank=rank,
            size=size,
            ctas=ctas,
            warps=warps,
            gpu=torch.cuda.get_device_name(),
            cuda=torch.version.cuda,
        )
        self.lib = lib
        self.comm = PTR(comm)
        peer = ct.c_int()
        _check(lib.ncclCommUserRank(PTR(comm), ct.byref(peer)))
        self.peer = peer.value
        self.driver = ct.CDLL("libcuda.so.1")
        self.requests, self.window, self.mc = PTR(), PTR(), PTR()
        self.bind = lib.ncclFsdpOverlapV1 if warps else lib.ncclFsdpOverlapAgV1
        self.bind.restype = None
        if lib.ncclMultimemWarpMbarrier() != 1:
            raise ValueError("Set NCCL_MULTIMEM_MBARRIER=1 with the overlap NCCL build")
        self.spec = {} if self.inventory else json.loads(self.path.read_text())
        self.measure = self.spec.get("mode") == "measure"
        self.direct_dispatch = (
            os.environ.get("FSDP_DISPATCH_ONLY") == "1" and not self.inventory and not self.measure
        )
        self.actions = {}
        for entry in self.spec.get("targets", []):
            i = entry["node"]
            if i in self.actions:
                raise ValueError(f"Duplicate target {i}")
            self.actions[i] = "local" if self.measure else entry["action"]
        if not self.inventory:
            if self.spec.get("mode") not in ("measure", "apply"):
                raise ValueError("Invalid overlap mode")
            if self.config != self.spec["config"] or self.spec["digest"] != _digest(
                [self.config, self.spec["nodes"]]
            ):
                raise ValueError("Overlap inventory or configuration mismatch")
            self.plans, self.edges = compile_policy(self.spec["nodes"], self.actions)
        contract = (self.inventory, self.measure, size, self.spec.get("repeats"))
        contracts = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(contracts, contract)
        if any(c != contract for c in contracts):
            raise ValueError(
                "All ranks must agree on overlap mode, communicator size and repetitions"
            )
        self.bytes = 4096
        if self.measure:
            self.bytes += 4 * size * (16 << 20)
        _check(lib.ncclMemAlloc(ct.byref(self.requests), ct.c_size_t(self.bytes)))
        _check(self.driver.cuMemsetD8_v2(self.requests, 0, ct.c_size_t(self.bytes)))
        _check(
            lib.ncclCommWindowRegister(
                PTR(comm), self.requests, ct.c_size_t(self.bytes), ct.byref(self.window), 1
            )
        )
        _check(lib.ncclGetLsaMultimemDevicePointer(self.window, ct.c_size_t(0), ct.byref(self.mc)))
        if not self.mc.value:
            raise RuntimeError("No LSA multicast window")
        self.graph_edges = bool(os.environ.get("FSDP_GRAPH_EDGES")) and not self.measure
        self.tables = {}
        self.verify = True
        _live = self

    def prepare(self, graph):
        """Check actual capture against the measured inventory before instantiation."""
        import torch

        nodes, rows = _inventory(self.driver, graph)
        digest = _digest([self.config, rows])
        if self.inventory:
            data = dict(config=self.config, nodes=rows, digest=digest, targets=[], mode="measure")
            self.path.write_text(json.dumps(data, indent=2))
            return
        if self.direct_dispatch:
            # A directed intervention on the actual launch-ready branch, not a
            # prediction from the synthetic contention measurements.
            self._install_dispatch_edges(graph, nodes, rows)
            return
        if self.spec["digest"] != digest:
            mapping = _rebind(self.spec["nodes"], rows, self.actions)
            dropped = sorted(set(self.actions) - set(mapping))
            self.path.with_suffix(".mapping.json").write_text(json.dumps(
                dict(original=self.spec["digest"], captured=digest, mapped=mapping, dropped=dropped,
                     nodes=rows), indent=2
            ))
            logging.getLogger(__name__).warning(
                "FSDP recapture matched %d windows, omitted %d incompatible windows",
                len(mapping), len(dropped),
            )
            self.actions = {j: self.actions[i] for i, j in mapping.items()}
            self.spec.update(nodes=rows, digest=digest)
            self.plans, self.edges = compile_policy(rows, self.actions)
        if not self.inventory and self.plans and not self.graph_edges:
            self.tool = ct.CDLL(None)
            self.active = torch.zeros(1, device="cuda", dtype=torch.int32)
            for name, plan in self.plans.items():
                # Header = cursor, retired threads, size, launches. Rows pack launch thread count above the low action byte.
                table = torch.tensor(
                    [[0, 0, len(plan), 0]] + [
                        [((0 if _dynamic(name) else math.prod(self.spec["nodes"][i]["dims"][:6])) << 8) | a, b, 0, 0]
                        for i, a, b in plan
                    ],
                    dtype=torch.int64,
                    device="cuda",
                )
                self.tables[name] = table
                _check(
                    self.tool.fsdpWatch(
                        name.encode(),
                        _ptr(table),
                        _ptr(self.active),
                        self.requests,
                        self.mc,
                        int(self.measure),
                    )
                )
        # Driver graph nodes are authoritative, including functions loaded by
        # another module with the same mangled name. Bind every distinct handle.
        ctx = PTR()
        _check(self.driver.cuCtxGetCurrent(ct.byref(ctx)))
        if self.graph_edges:
            self.tool = ct.CDLL(os.environ["FSDP_GRAPH_EDGES"])
        for name, plan in self.plans.items():
            if self.graph_edges:
                break
            seen = set()
            for index, _, _ in plan:
                params = _Params()
                _check(self.driver.cuGraphKernelNodeGetParams_v2(
                    PTR(nodes[index]), ct.byref(params)
                ))
                if params.func in seen:
                    continue
                status = self.tool.fsdpBind(name.encode(), ctx, PTR(params.func))
                if status:
                    raise RuntimeError(f"NVBit binding failed for node {index} {name}: {status}")
                seen.add(params.func)
        # Keep the original edges. Each successor with a completion dependency
        # also waits for retirement, so repeated functions see the next ordinal.
        handle = PTR(graph.raw_cuda_graph())
        children = defaultdict(list)
        for j, row in enumerate(rows):
            for parent in row["parents"]:
                if parent not in row.get("partial", []):
                    children[parent].append(j)
        finished = {}
        for name, plan in self.plans.items():
            if self.graph_edges:
                for index, acquire, release in plan:
                    if not (acquire or release):
                        continue
                    node = PTR()
                    _check(self.tool.fsdpGraphEdge(
                        handle, PTR(nodes[index]), ct.byref(node), self.requests,
                        self.mc, acquire, release,
                    ))
                    finished[index] = node
                    for child in children[index]:
                        dst = PTR(nodes[child])
                        _check(self.driver.cuGraphAddDependencies_v2(
                            handle, ct.byref(node), ct.byref(dst), None, ct.c_size_t(1)
                        ))
                continue
            if not _dynamic(name):
                continue
            for ordinal, (index, _, _) in enumerate(plan):
                node = PTR()
                _check(self.tool.fsdpFinishNode(
                    handle, PTR(nodes[index]), ct.byref(node), _ptr(self.tables[name]),
                    self.requests, self.mc, _ptr(self.active), int(self.measure), ordinal,
                ))
                finished[index] = node
                for child in children[index]:
                    dst = PTR(nodes[child])
                    _check(self.driver.cuGraphAddDependencies_v2(
                        handle, ct.byref(node), ct.byref(dst), None, ct.c_size_t(1)
                    ))
        for i, r in self.edges:
            src, dst = finished.get(i, PTR(nodes[i])), PTR(nodes[r])
            _check(
                self.driver.cuGraphAddDependencies_v2(
                    PTR(graph.raw_cuda_graph()), ct.byref(src), ct.byref(dst), None, ct.c_size_t(1)
                )
            )
        if self.measure:
            if not self.plans:
                raise ValueError("Select foreground targets before measuring")
            self.probe_stream = torch.cuda.Stream()
            self.samples = {i: defaultdict(list) for i in self.actions}
            self.step = 0
            self.repeats = self.spec["repeats"]
            self.threshold = self.spec["threshold"]
            if not (type(self.repeats) is int and self.repeats >= 3 and 0 < self.threshold < 1):
                raise ValueError("Invalid probe configuration")

    def _install_dispatch_edges(self, graph, nodes, rows):
        if not self.graph_edges or self.config["warps"]:
            raise ValueError("Dispatch-only requires the AG-only graph service")
        lib = ct.CDLL(os.environ["FSDP_GRAPH_EDGES"])
        handle = PTR(graph.raw_cuda_graph())
        resets = {tuple(r["parents"]) for r in rows if r.get("name") == PAIRED}
        children = defaultdict(list)
        for i, row in enumerate(rows):
            for parent in row["parents"]:
                if parent not in row.get("partial", []):
                    children[parent].append(i)

        def add(src, dst):
            _check(self.driver.cuGraphAddDependencies_v2(
                handle, ct.byref(src), ct.byref(dst), None, ct.c_size_t(1)
            ))

        def edge(parent, acquire, release):
            result = PTR()
            _check(lib.fsdpGraphEdge(
                handle, PTR(nodes[parent]), ct.byref(result), self.requests, self.mc,
                acquire, release,
            ))
            return result

        targets = []
        for i, row in enumerate(rows):
            if row.get("name") != "nccl_ep_jit_ht_dispatch_kernel" or row["dims"][3] != 128:
                continue
            ready = [j for j in row["parents"] if rows[j]["kind"] == 12
                     and tuple(rows[j]["parents"]) in resets]
            if len(ready) != 1 or row.get("partial") or not children[i]:
                continue
            start = edge(ready[0], ACTIONS["global"], 0)
            for parent in row["parents"]:
                if parent != ready[0]:
                    add(PTR(nodes[parent]), start)
            add(start, PTR(nodes[i]))
            stop = edge(i, 0, ACTIONS["global"])
            for child in children[i]:
                add(stop, PTR(nodes[child]))
            targets.append(i)
        if not targets:
            raise RuntimeError("No NCCL-EP Dispatch follows an AG launch-ready edge")
        self.path.with_suffix(".dispatch.json").write_text(json.dumps(targets))
        logging.getLogger(__name__).info("Directed NCCL-EP Dispatch windows: %d", len(targets))

    def replay(self, graph):
        """Activate instrumentation only over the retained training graph."""
        if self.inventory:
            graph.replay()
            return
        if self.measure:
            self._measure(graph)
            return
        if self.tables:
            self.active.fill_(1)
        try:
            graph.replay()
        finally:
            if self.tables:
                self.active.zero_()
        if self.verify:
            self._check_drain()
            # Check a full replay before trusting instrumented code in the steady state.
            for table in self.tables.values():
                row = table[0].tolist()
                if row[0] or row[1] or row[3] != row[2]:
                    raise RuntimeError("NVBit graph did not retire every expected kernel")
            self.verify = False

    def _check_drain(self):
        import torch

        torch.cuda.synchronize()
        torch.distributed.barrier()
        flags = (ct.c_uint * 10)()
        _check(self.driver.cuMemcpyDtoH_v2(flags, self.requests, ct.c_size_t(ct.sizeof(flags))))
        torch.distributed.barrier()
        logging.getLogger(__name__).info(
            "FSDP overlap rank=%d local_holds=%d global_holds=%d yields=%d resumes=%d",
            self.config["rank"],
            *flags[6:10],
        )
        if any(flags[:3]) or flags[8] != flags[9]:
            raise RuntimeError(f"Unbalanced FSDP requests after replay: {list(flags)}")

    def close(self):
        """Release the collective allocation before destroying the communicator."""
        if self.window.value:
            self._check_drain()
            _check(self.lib.ncclCommWindowDeregister(self.comm, self.window))
            self.window = PTR()
            _check(self.lib.ncclMemFree(self.requests))

    def _measure(self, graph):
        import torch

        width = self.config["size"] + 3
        if self.step >= width * self.repeats:
            graph.replay()
            return
        # Rotate order to reduce drift over training steps.
        condition = (self.step + self.step // width) % width
        phase = ("solo", "busy", "parked")[condition] if condition < 3 else "local"
        probe_rank = condition - 3
        for table in self.tables.values():
            table[1:, 2:].zero_()
            table[0, 3].zero_()
        torch.cuda.synchronize()
        torch.distributed.barrier()
        if phase != "solo":
            busy = phase == "busy" or (phase == "local" and self.peer != probe_rank)
            _check(
                self.tool.fsdpProbe(
                    self.requests,
                    self.mc,
                    self.peer,
                    self.config["size"],
                    self.config["ctas"],
                    self.config["warps"],
                    int(busy),
                    PTR(self.probe_stream.cuda_stream),
                )
            )
            _check(
                self.driver.cuStreamWaitValue32_v2(
                    PTR(torch.cuda.current_stream().cuda_stream),
                    PTR(self.requests.value + 12),
                    self.config["ctas"],
                    0,
                )
            )
            torch.cuda.current_stream().synchronize()
            torch.distributed.barrier()
        self.active.fill_(1)
        graph.replay()
        self.active.zero_()
        torch.cuda.current_stream().synchronize()
        if phase != "solo":
            torch.distributed.barrier()
            _check(
                self.driver.cuStreamWriteValue32_v2(
                    PTR(torch.cuda.current_stream().cuda_stream),
                    PTR(self.requests.value + 16),
                    1,
                    0,
                )
            )
            _check(self.tool.fsdpStop(self.requests, PTR(self.probe_stream.cuda_stream)))
        for name, table in self.tables.items():
            header, *values = table.tolist()
            if header[0] or header[1] or header[3] != header[2]:
                raise RuntimeError(f"Incomplete NVBit retirement {name[:100]} header={header}")
            for (i, _, _), (_, _, start, end) in zip(self.plans[name], values):
                if i in self.actions:
                    if not 0 < start < end:
                        raise RuntimeError(f"Missing NVBit timing for node {i}")
                    if phase != "local" or self.peer == probe_rank:
                        self.samples[i][phase].append(end - start)
        self.step += 1
        if self.step == width * self.repeats:
            out = dict(self.spec, mode="apply", targets=[], measurements={})
            for i, samples in self.samples.items():
                action, effects = classify(samples, self.threshold)
                out["measurements"][i] = dict(samples_ns=samples, effects=effects)
                if action:
                    out["targets"].append(dict(node=i, action=action))
            self.path.with_suffix(".samples.json").write_text(
                json.dumps(out["measurements"], indent=2)
            )
            compile_policy(out["nodes"], {t["node"]: t["action"] for t in out["targets"]})
            self.path.with_suffix(".policy.json").write_text(json.dumps(out, indent=2))


def close_overlap():
    """Release the registered window at the end of training."""
    if _live is not None:
        _live.close()
