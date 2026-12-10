#!/usr/bin/env python3
"""Check PIConGPU's HDF5 binning output and report the hottest-bin weight share."""

import argparse
import math
from pathlib import Path

import h5py
import numpy as np


def load(directory, step, reduce_count):
    path = directory / "binningOpenPMD" / f"binningBench_{step:06}.h5"
    with h5py.File(path) as output:
        group = output[f"data/{step}"]
        if int(group.attrs["reduceCounter"]) != reduce_count:
            raise ValueError(f"{path}: expected {reduce_count} notifications in this output")
        dataset = group["meshes/Binning"]
        values = np.asarray(dataset, dtype=np.float64)
        axes = [label.decode() if isinstance(label, bytes) else str(label) for label in dataset.attrs["axisLabels"]]
        edges = [np.asarray(dataset.attrs[f"{label}_bin_edges"]) for label in axes]
    if not values.size or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{path}: expected a nonempty histogram of finite, nonnegative weights")
    total = float(values.sum())
    if not math.isfinite(total) or total <= 0:
        raise ValueError(f"{path}: no positive deposited total")
    return values, total, axes, edges


def relative_difference(a, b):
    scale = np.maximum(np.abs(a), np.abs(b))
    return np.divide(np.abs(a - b), scale, out=np.zeros_like(scale), where=scale != 0)


def check_workload(values, labels, step, reduce_count, workload):
    if workload == "hot":
        expected = list(range(step - reduce_count + 1, step + 1))
        if labels != ["step"] or np.flatnonzero(values).tolist() != expected:
            raise ValueError(f"step {step}: time-axis deposits do not occupy the expected bins {expected}")
    elif workload in ("cells", "mixed"):
        axis = labels.index("cellX")
        # Bounded particles on one rank are inside the configured global x range.
        if np.any(np.take(values, [0, -1], axis=axis)):
            raise ValueError(f"step {step}: cell-x histogram has unexpected underflow or overflow deposits")


def compare(base, candidate, steps, reduce_count, bin_rtol, total_rtol, workload="custom"):
    print("step,occupied_bins,baseline_total,candidate_total,total_rel_diff,max_bin_rel_diff,baseline_hot_share,candidate_hot_share")
    for step in steps:
        a, ta, labels, edges = load(base, step, reduce_count)
        b, tb, other_labels, other_edges = load(candidate, step, reduce_count)
        if a.shape != b.shape or labels != other_labels or any(
            x.shape != y.shape or not np.allclose(x, y, rtol=1e-6, atol=0) for x, y in zip(edges, other_edges)
        ):
            raise ValueError(f"step {step}: histogram shapes, axes or bin edges differ")
        if not np.array_equal(a != 0, b != 0):
            raise ValueError(f"step {step}: occupied bin sets differ")
        check_workload(a, labels, step, reduce_count, workload)
        check_workload(b, labels, step, reduce_count, workload)
        total_diff = abs(ta - tb) / max(ta, tb)
        bin_diff = float(relative_difference(a, b).max())
        print(f"{step},{np.count_nonzero(a)},{ta:.9g},{tb:.9g},{total_diff:.6g},{bin_diff:.6g},"
              f"{a.max() / ta:.6g},{b.max() / tb:.6g}")
        if total_diff > total_rtol or bin_diff > bin_rtol:
            raise ValueError(f"step {step}: histogram differences exceed tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--steps", type=int, nargs="+", required=True)
    parser.add_argument("--reduce-count", type=int, required=True)
    parser.add_argument("--workload", choices=("cells", "hot", "mixed", "custom"), default="custom")
    parser.add_argument("--bin-rtol", type=float, required=True)
    parser.add_argument("--total-rtol", type=float, required=True)
    args = parser.parse_args()
    try:
        compare(args.baseline, args.candidate, args.steps, args.reduce_count, args.bin_rtol, args.total_rtol, args.workload)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
