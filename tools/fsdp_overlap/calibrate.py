# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Select matching nodes in per-rank inventories for a separate calibration run."""

import argparse
import importlib.util
import json
import logging
import re
from pathlib import Path


def main() -> None:
    """Create measurement specifications without loading CUDA or Megatron."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path, nargs="+")
    parser.add_argument("--match", required=True, help="Regex over captured mangled names")
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--repeats", type=int, required=True)
    args = parser.parse_args()
    if not 0 < args.threshold < 1 or args.repeats < 3:
        parser.error("Provide a fractional threshold and at least three repetitions")
    spec = importlib.util.spec_from_file_location(
        "policy", Path(__file__).resolve().parents[2] / "megatron/core/fsdp_overlap.py"
    )
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    for path in args.inventory:
        data = json.loads(path.read_text())
        rows = data["nodes"]
        if data["digest"] != policy._digest([data["config"], rows]):
            parser.error(f"Modified graph inventory {path}")
        targets = []
        skipped = {}
        select = policy.selector(rows)
        for i, row in enumerate(rows):
            if "name" not in row or not re.search(args.match, row["name"]):
                continue
            try:
                select(i)
            except ValueError as exc:
                skipped[i] = str(exc)
            else:
                targets.append({"node": i})
        if not targets:
            parser.error(f"No eligible nodes in {path}. Rejections {skipped}")
        policy.compile_policy(rows, {t["node"]: "local" for t in targets})
        data.update(
            mode="measure",
            targets=targets,
            skipped=skipped,
            threshold=args.threshold,
            repeats=args.repeats,
        )
        output = path.with_suffix(".measure.json")
        output.write_text(json.dumps(data, indent=2))
        logging.info("%s selected=%d skipped=%d", output, len(targets), len(skipped))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
