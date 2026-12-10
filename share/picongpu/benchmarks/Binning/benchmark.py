#!/usr/bin/env python3
"""Build and compare PIConGPU binning kernels from pinned Git refs."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
PARAM = Path("include/picongpu/param/binningSetup.param")
EXAMPLE = Path("share/picongpu/examples/LaserWakefield")
KERNEL = r"(?<!Leaving)ParticleBinningKernel"


def run(cmd, cwd=None, *, env=None, log=None):
    if log is None:
        return subprocess.check_output(cmd, cwd=cwd, env=env, text=True).strip()
    print(f"{shlex.join(map(str, cmd))}  (log: {log})", flush=True)
    with log.open("w") as stream:
        result = subprocess.run(cmd, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError(f"command failed ({result.returncode}); see {log}")


def git(repo, *args):
    return run(["git", "-C", repo, *args])


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_hash(directory):
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    return hashlib.sha256(
        json.dumps({str(path.relative_to(directory)): file_hash(path) for path in files}).encode()
    ).hexdigest()


def init(args):
    root = args.work_dir
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"directory is not empty: {root}")
    if any(n >= 2**31 for n in args.grid) or args.bins > 2**31 - 3 or args.steps > 2**31 - 2:
        raise ValueError("grid, bins or steps exceed the supported 32-bit sizes")
    repo = git(args.repo, "rev-parse", "--show-toplevel")
    ref = git(repo, "rev-parse", "--verify", args.input_ref + "^{commit}")
    root.mkdir(parents=True, exist_ok=True)
    source = root / "input"
    with tempfile.TemporaryFile() as archive:
        subprocess.run(["git", "-C", repo, "archive", ref, str(EXAMPLE)], stdout=archive, check=True)
        archive.seek(0)
        with tempfile.TemporaryDirectory() as tmp, tarfile.open(fileobj=archive) as tar:
            tar.extractall(tmp, filter="data")
            shutil.copytree(Path(tmp) / EXAMPLE, source)
    # Freeze the default random configuration as well as the example overrides.
    random = PARAM.with_name("random.param")
    if not (source / random).exists():
        (source / random).write_text(git(repo, "show", f"{ref}:{random}") + "\n")

    template = args.param or HERE / "binningSetup.param.in"
    text = template.read_text()
    for key, value in {
        "STEPS": args.steps,
        "GRID_X": args.grid[0],
        "BINS": args.bins,
        "HOT": int(args.workload == "hot"),
        "MIXED": int(args.workload == "mixed"),
    }.items():
        text = text.replace(f"@{key}@", str(value))
    (source / PARAM).write_text(text)
    write_json(
        root / "experiment.json",
        dict(
            repo=repo, input_commit=ref, input_hash=input_hash(source), grid=args.grid,
            steps=args.steps, bins=args.bins, workload="custom" if args.param else args.workload,
            cuda_arch=args.cuda_arch, cmake_args=args.cmake_arg,
        ),
    )
    print(f"Experiment initialized at {root}")


def experiment(root):
    config = json.loads((root / "experiment.json").read_text())
    if input_hash(root / "input") != config["input_hash"]:
        raise ValueError("frozen input was modified; initialize a new experiment instead")
    return config


def arm_path(root, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError(f"invalid build label: {name!r}")
    return root / "arms" / name


def build(args):
    root = args.work_dir
    config = experiment(root)
    repo = config["repo"]
    commit = git(repo, "rev-parse", "--verify", args.ref + "^{commit}")
    arm = arm_path(root, args.name)
    arm.mkdir(parents=True)
    tree = arm / "source"
    git(repo, "worktree", "add", "--detach", str(tree), commit)
    patches = []
    for number, path in enumerate(args.patch, 1):
        copy = arm / f"patch-{number:02d}.diff"
        shutil.copyfile(path, copy)
        git(tree, "apply", "--whitespace=nowarn", str(copy))
        patches.append(dict(file=copy.name, sha256=file_hash(copy)))
    prefix = arm / "install"
    configure = [
        "cmake", "-S", tree / "include/picongpu", "-B", arm / "build", *config["cmake_args"],
        f"-DPIC_EXTENSION_PATH={root / 'input'}", f"-DCMAKE_INSTALL_PREFIX={prefix}",
        "-DCMAKE_BUILD_TYPE=Release", "-Dalpaka_ACC_GPU_CUDA_ENABLE=ON",
        "-Dalpaka_ACC_GPU_CUDA_ONLY_MODE=ON", "-DPIC_USE_openPMD=ON",
        f"-DCMAKE_CUDA_ARCHITECTURES={config['cuda_arch']}",
    ]
    run(configure, log=arm / "configure.log")
    cache = (arm / "build/CMakeCache.txt").read_text().splitlines()
    toolchain = {}
    for kind in ("CUDA", "CXX"):
        prefix_key = f"CMAKE_{kind}_COMPILER:"
        compiler = next(line.split("=", 1)[1] for line in cache if line.startswith(prefix_key))
        toolchain[kind] = dict(path=compiler, version=run([compiler, "--version"]))
    run(["cmake", "--build", arm / "build", "--target", "install", "--parallel", str(args.jobs)], log=arm / "build.log")
    binary = prefix / "bin/picongpu"
    write_json(
        arm / "build.json",
        dict(
            ref=args.ref, commit=commit, patches=patches, toolchain=toolchain,
            experiment=config, configure=list(map(str, configure)), sha256=file_hash(binary),
        ),
    )
    print(f"{args.name}: {commit} -> {binary}")


def launch_rows(path, pattern):
    with path.open(newline="") as stream:
        for line in stream:
            if line.lstrip('"').startswith("Start (ns)"):
                rows = csv.DictReader(stream, fieldnames=next(csv.reader([line])))
                hits = [
                    (int(row["Start (ns)"]), int(row["Duration (ns)"]), row["Name"])
                    for row in rows if pattern.search(row.get("Name") or "")
                ]
                return sorted(hits)
    raise ValueError(f"missing Nsight Systems CUDA trace CSV header: {path}")


def profile(args, config, binary, target, env, pattern):
    report = target / "profile"
    nsys = args.nsys
    launcher = shlex.split(args.launcher)
    run([*launcher, nsys, "profile", "--sample=none", "--cpuctxsw=none", "--trace=cuda",
         "--output", report, *simulation(config, binary, config["steps"])],
        cwd=target, env=env, log=target / "run.log")
    raw = target / "trace.log"
    run([nsys, "stats", "--report", "cuda_gpu_trace", "--format", "csv", report.with_suffix(".nsys-rep")],
        cwd=target, log=raw)
    return launch_rows(raw, pattern)


def simulation(config, binary, steps):
    return [binary, "-d", "1", "1", "1", "-g", *map(str, config["grid"]), "-s", str(steps),
            "--periodic", "1", "1", "1"]


def check_histograms(args, output, base, candidate, steps, reduce_count, workload):
    env = os.environ.copy()
    # Avoid loading the build environment's Python packages or HDF5 into a separate analysis environment.
    if args.analysis_python:
        env.pop("PYTHONPATH", None)
        env.pop("LD_LIBRARY_PATH", None)
    run([args.analysis_python or sys.executable, HERE / "histograms.py", base, candidate,
         "--steps", *map(str, steps), "--reduce-count", str(reduce_count), "--workload", workload,
         "--bin-rtol", str(args.bin_rtol), "--total-rtol", str(args.total_rtol)], env=env, log=output)


def compare(args):
    root = args.work_dir
    config = experiment(root)
    if args.baseline == args.candidate:
        raise ValueError("use two build labels, even for an A/A test")
    if not 0 <= args.warmup < config["steps"] or args.check_steps > config["steps"]:
        raise ValueError("warmup must be less than the run length, and check-steps cannot exceed it")
    patterns = [re.compile(s) for s in (args.kernel_regex, args.candidate_kernel_regex or args.kernel_regex)]
    launches_per_step = (args.launches_per_step, args.candidate_launches_per_step or args.launches_per_step)
    paths = [arm_path(root, name) for name in (args.baseline, args.candidate)]
    builds = [json.loads((arm / "build.json").read_text()) for arm in paths]
    binaries = [arm / "install/bin/picongpu" for arm in paths]
    for details, binary in zip(builds, binaries):
        if details["experiment"] != config or details["sha256"] != file_hash(binary):
            raise ValueError(f"experiment or binary does not match the recorded build: {binary}")
    if builds[0]["toolchain"] != builds[1]["toolchain"]:
        raise ValueError("builds used different compilers; rebuild with the same toolchain")

    runs = root / "runs"
    runs.mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=f"{args.baseline}-vs-{args.candidate}-", dir=runs))
    settings = {key: value for key, value in vars(args).items() if key not in ("func", "work_dir")}
    processes = run([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader"
    ])
    if processes:
        print(f"Warning: other CUDA processes are active on this host. Check that the benchmark GPU is idle:\n{processes}",
              file=sys.stderr)
    write_json(
        directory / "run.json",
        dict(settings=settings, builds=builds, nsys=run([args.nsys, "--version"]), gpu_processes=processes,
             gpu=run(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version", "--format=csv"]),
             cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES")),
    )

    env = os.environ.copy()
    env.pop("PIC_BINNING_BENCH_VALIDATE", None)
    prefixes = ("baseline", "candidate")
    preflight = [directory / f"check-{arm}" for arm in prefixes]
    for target, binary in zip(preflight, binaries):
        target.mkdir()
        run([*shlex.split(args.launcher), *simulation(config, binary, args.check_steps)], cwd=target,
            env=dict(env, PIC_BINNING_BENCH_VALIDATE="1"), log=target / "run.log")
    checks = directory / "check.log"
    check_histograms(args, checks, *preflight, range(args.check_steps + 1), 1, config["workload"])
    with checks.open(newline="") as stream:
        preflight_rows = list(csv.DictReader(stream))
    hot_shares = [max(float(row[f"{arm}_hot_share"]) for row in preflight_rows) for arm in prefixes]

    medians = [[], []]
    with (directory / "launches.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("pair", "arm", "step", "included", "start_ns", "duration_ns", "kernel"))
        for pair in range(1, args.reps + 1):
            targets = [directory / f"pair-{pair:02d}-{arm}" for arm in prefixes]
            for i in ((0, 1) if pair % 2 else (1, 0)):
                targets[i].mkdir()
                rows = profile(args, config, binaries[i], targets[i], env, patterns[i])
                expected = (config["steps"] + 1) * launches_per_step[i]
                if len(rows) != expected or any(ns <= 0 for _, ns, _ in rows):
                    raise ValueError(
                        f"{targets[i]}: expected {expected} positive kernel durations, found {len(rows)} matches"
                    )
                step_ns = [0] * (config["steps"] + 1)
                for j, (start, ns, name) in enumerate(rows):
                    step = j // launches_per_step[i]
                    step_ns[step] += ns
                    writer.writerow((pair, prefixes[i], step, step >= args.warmup, start, ns, name))
                stream.flush()
                medians[i].append(statistics.median(step_ns[args.warmup:]))
            check_histograms(args, directory / f"pair-{pair:02d}-histograms.log", *targets,
                             [config["steps"]], config["steps"] + 1, config["workload"])

    ratios = [a / b for a, b in zip(*medians)]
    excluded = f"0–{args.warmup - 1}" if args.warmup else "none"
    results = [
        f"# {args.baseline} vs {args.candidate}",
        "",
        f"Workload: {config['workload']}; AB/BA pairs: {args.reps}; excluded steps: {excluded}.",
        "",
        "| Arm | Median µs/step | Min–max of run medians | Max preflight hot-bin weight share |",
        "|---|---:|---:|---:|",
    ]
    for name, values, hot_share in zip((args.baseline, args.candidate), medians, hot_shares):
        results.append(
            f"| {name} | {statistics.median(values) / 1000:.3f} | "
            f"{min(values) / 1000:.3f}–{max(values) / 1000:.3f} | {hot_share:.2%} |"
        )
    results += ["", f"Paired baseline/candidate speedup: **{statistics.median(ratios):.4f}×** "
                f"(min–max {min(ratios):.4f}–{max(ratios):.4f}×).", "",
                "Validation and hottest-bin weight shares: `check.log`; timed histograms: `pair-*-histograms.log`."]
    summary = directory / "summary.md"
    summary.write_text("\n".join(results) + "\n")
    print(summary.read_text(), end="")
    print(f"Saved results: {directory}")


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def tolerance(value):
    n = float(value)
    if not math.isfinite(n) or not 0 <= n < 1:
        raise argparse.ArgumentTypeError("must be finite and in [0, 1)")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=lambda s: Path(s).expanduser().resolve())
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("init", help="freeze an experiment's input and compile options")
    p.add_argument("--repo", default=HERE)
    p.add_argument("--input-ref", default="HEAD")
    p.add_argument("--workload", choices=("cells", "hot", "mixed"), default="cells")
    p.add_argument("--param", type=Path, help="custom binningSetup.param template (see README)")
    p.add_argument("--grid", type=positive, nargs=3, default=[128, 128, 128])
    p.add_argument("--bins", type=positive, default=63)
    p.add_argument("--steps", type=positive, default=50)
    p.add_argument("--cuda-arch", type=positive, default=80)
    p.add_argument("--cmake-arg", action="append", default=[])
    p.set_defaults(func=init)
    p = commands.add_parser("build", help="build a branch, tag or commit in a detached worktree")
    p.add_argument("name")
    p.add_argument("ref")
    p.add_argument("--patch", action="append", type=Path, default=[])
    p.add_argument("--jobs", type=positive, default=8)
    p.set_defaults(func=build)
    p = commands.add_parser("compare", help="correctness-gated, interleaved comparison of two build labels")
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.add_argument("--reps", type=positive, default=5)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--check-steps", type=positive, default=3)
    p.add_argument("--nsys", default="nsys")
    p.add_argument("--analysis-python", help="Python with numpy and h5py (absolute path)")
    p.add_argument("--launcher", default="", help="optional shell-split one-rank launcher, e.g. 'mpiexec -n 1'")
    p.add_argument("--kernel-regex", default=KERNEL, help="kernel name regex for both arms by default")
    p.add_argument("--launches-per-step", type=positive, default=1, help="matched launches per step in both arms by default")
    p.add_argument("--candidate-kernel-regex", help="override the kernel regex for the candidate")
    p.add_argument("--candidate-launches-per-step", type=positive, help="override the launch count for the candidate")
    p.add_argument("--bin-rtol", type=tolerance, default=5e-3)
    p.add_argument("--total-rtol", type=tolerance, default=1e-3)
    p.set_defaults(func=compare)
    args = parser.parse_args()
    try:
        args.func(args)
    except (OSError, ValueError, re.error, tarfile.TarError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
