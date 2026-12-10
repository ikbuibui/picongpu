"""CPU-side tests: python -m unittest discover -s share/picongpu/benchmarks/Binning."""

import contextlib
import io
import re
import tempfile
import unittest
from pathlib import Path

import h5py

from benchmark import KERNEL, launch_rows
from histograms import compare


class BenchmarkTest(unittest.TestCase):
    def test_trace_filters_and_sorts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.log"
            path.write_text(
                'Processing report…\n'
                '"Start (ns)","Duration (ns)","Name"\n'
                '30,10,"void ParticleBinningKernel<int, double>()"\n'
                '10,12,ParticleBinningKernel\n'
                '20,12,LeavingParticleBinningKernel\n'
                '40,12,SetValueKernel\n'
            )
            self.assertEqual(
                launch_rows(path, re.compile(KERNEL)),
                [(10, 12, "ParticleBinningKernel"), (30, 10, "void ParticleBinningKernel<int, double>()")],
            )

    def test_histogram_gate(self):
        for candidate, error in (
            ([1.001, 3.0, 0.0], None),
            ([0.0, 3.0, 1.0], "occupied bin sets differ"),
            ([1.1, 2.9, 0.0], "differences exceed tolerance"),
            ([1.0, float("nan"), 0.0], "finite, nonnegative weights"),
        ):
            with self.subTest(candidate=candidate), tempfile.TemporaryDirectory() as tmp:
                base, new = (Path(tmp) / label for label in ("base", "new"))
                for root, values in ((base, [1.0, 3.0, 0.0]), (new, candidate)):
                    directory = root / "binningOpenPMD"
                    directory.mkdir(parents=True)
                    with h5py.File(directory / "binningBench_000000.h5", "w") as output:
                        step = output.create_group("data/0")
                        step.attrs["reduceCounter"] = 1
                        bins = step.create_dataset("meshes/Binning", data=values)
                        bins.attrs["axisLabels"] = ["cells"]
                        bins.attrs["cells_bin_edges"] = [0, 1, 2, 3]
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    if error:
                        with self.assertRaisesRegex(ValueError, error):
                            compare(base, new, [0], 1, 5e-3, 1e-3)
                    else:
                        compare(base, new, [0], 1, 5e-3, 1e-3)
                        self.assertEqual(float(out.getvalue().splitlines()[1].split(",")[-2]), 0.75)
