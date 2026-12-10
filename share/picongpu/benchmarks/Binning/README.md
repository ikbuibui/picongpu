# PIConGPU particle binning benchmark

Use this harness to compare optimizations in the production `ParticleBinningKernel`, including particle access, axis evaluation and global histogram atomics. It builds each Git ref in a separate detached worktree. It does not change branches in your checkout, and you can reuse a baseline build for multiple candidates.

## Quick start

Load your normal CUDA PIConGPU toolchain (CMake, NVCC, MPI, Boost, openPMD with HDF5), plus Nsight Systems (`nsys`) and Python 3.12+ with `numpy` and `h5py`. One visible CUDA GPU and one MPI rank are recommended. On clusters, build with the target architecture and run `compare` inside a GPU allocation.

From the PIConGPU checkout:

```bash
bench="$PWD/share/picongpu/benchmarks/Binning/benchmark.py"
work="$HOME/scratch/binning-cells"

python3 "$bench" --work-dir "$work" init --workload cells --cuda-arch 80
python3 "$bench" --work-dir "$work" build base my-binning-baseline --jobs 16
python3 "$bench" --work-dir "$work" build atomics branch-with-atomic-changes --jobs 16
python3 "$bench" --work-dir "$work" compare base atomics --reps 5

python3 "$bench" --work-dir "$work" build indexing branch-with-indexing-changes --jobs 16
python3 "$bench" --work-dir "$work" compare base indexing --reps 5
```

Refs are resolved to commit IDs at build time. An existing build label is never overwritten; use a new label after advancing a branch. Uncommitted edits are not part of a ref. For a local change, pass `--patch /absolute/path/to/change.diff` to `build`; it is copied, hashed and applied only to that detached worktree. For the historical mixed-axis repro, include the PMacc tuple fix in both arms (as a commit or the same `--patch`) before comparing optimizations. Do not compare a baseline that skips deposits with a candidate that performs them.

If your analysis packages live in a separate environment, pass `--analysis-python /absolute/path/to/python` to `compare`. The launcher defaults to singleton MPI; use `--launcher 'mpiexec -n 1'` if your environment requires it. Use `--cmake-arg=-DNAME=VALUE` at `init` for site-specific build options. Each experiment freezes the LaserWakefield input, its random seed configuration, and the histogram setup from one `--input-ref` (default `HEAD`); use branches with compatible parameter APIs and simulation defaults. Create a separate work directory for a different workload, grid, run length or architecture.

## Workloads

| Workload | Axis configuration | Why run it? |
| --- | --- | --- |
| `cells` (default) | Signed integer global x cell index, 63 regular bins over 128 cells by default | Deposits spread across bins while preserving actual particle ordering within supercells. The default split is not evenly divisible. |
| `hot` | Integer time-step axis, one bin per step | Every launch targets one bin; useful as a high-contention control, not a proxy for other histograms. |
| `mixed` | Integer x cell index × floating-point electron energy | Multi-axis indexing with real particle data and a more expensive attribute functor. |

All default workloads deposit normalized macro-particle weight with the plugin's default addition operation (`float_X`, FP32 in the default configuration). `init --grid X Y Z --bins N --steps S` controls the workload. Use a valid grid for the example (default `128 128 128`). For your own diagnostic, use `init --param /path/to/binningSetup.param`: it must register one binner named `binningBench`, dump HDF5 every step when `PIC_BINNING_BENCH_VALIDATE=1`, otherwise dump once after `S+1` notifications (steps `0` through `S`), and deposit nonnegative weights. Optional placeholders are `@STEPS@`, `@GRID_X@`, `@BINS@`, `@HOT@`, and `@MIXED@`. The included template shows the expected API.

## Measurement and correctness

- Before timing, run both builds unprofiled with per-step output. The check rejects non-finite or empty histograms, mismatched axes or occupied bins, and totals or per-bin weights outside tolerance. It also checks the built-in workloads for unexpected cell-x overflow or incorrectly occupied time bins. `check.log` records each preflight step's **hottest-bin share of deposited weight**, not the share of atomic operations. Use `--bin-rtol` and `--total-rtol` to set justified tolerances; for FP32, compare repeated runs of the same build before relaxing them.
- Profile AB/BA pairs with Nsight Systems. Validate the accumulated histogram from **every timed pair** before reporting speedup. The benchmark excludes warm-up steps by position (`--warmup`, default 5), not by duration; the default run expects one kernel for each notification, including step zero and the final step. For an optimization that splits or renames the kernel, use `--candidate-kernel-regex` and `--candidate-launches-per-step` to include all deposition stages. The extractor assumes a fixed number of matched launches per step, in trace order, for each arm.
- The metric is summed device time of the matched kernels per step. Initialization, buffer resets, MPI reduction and I/O are not included. `summary.md` reports the median of run medians and the median paired baseline/candidate ratio (above 1 is faster), with min–max spread. `launches.csv`, per-run profiles, histograms, and build/run metadata are retained under `runs/`. The timing result is not an end-to-end simulation speedup.

Run the CPU-side parser and correctness-gate tests with `python3 -m unittest discover -s share/picongpu/benchmarks/Binning` in the analysis environment.

For cleanup, remove each registered worktree via `git worktree remove /path/to/experiment/arms/LABEL/source` (use `--force` only if you intend to discard an applied patch), then remove the experiment directory. A failed build also owns its label; inspect its logs before removing the worktree or retrying under a new label.
