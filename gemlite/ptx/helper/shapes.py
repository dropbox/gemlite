# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""Offline reference dimensions, independent of GPU and quantization format."""
import argparse
import json
from pathlib import Path

CATALOG = Path(__file__).with_name("shapes.json")


def reference_shapes(models=None, *, path=CATALOG):
    """Map each logical (K, N) to all its (model, projection) references."""
    catalog = json.loads(Path(path).read_text())
    if catalog["schema"] != 1 or catalog["shape_order"] != ["K", "N"]:
        raise ValueError("Expected reference shapes in [K, N] order")
    entries = catalog["models"]
    selected = entries if models is None else models
    if isinstance(selected, str):
        selected = [selected]
    result = {}
    for name in selected:
        if name not in entries:
            raise ValueError(f"Unknown reference model {name!r}")
        projections = entries[name]["projections"]
        if not projections:
            raise ValueError(f"Missing reference projections for {name}")
        for projection, dims in projections.items():
            if not (isinstance(dims, list) and len(dims) == 2
                    and all(type(d) is int and d > 0 for d in dims)):
                raise ValueError(f"Invalid [K, N] for {name} {projection}")
            result.setdefault(tuple(dims), []).append((name, projection))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", help="Select a catalog entry. Repeat for multiple models.")
    args = parser.parse_args()
    for k, n in sorted(reference_shapes(args.model)):
        print(k, n)
