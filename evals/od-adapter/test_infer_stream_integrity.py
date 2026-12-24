"""CPU regression tests for infer rows on a merged stdout/stderr pipe."""
from __future__ import annotations

import io
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import parse_infer  # noqa: E402
import collect_eval_only as collect  # noqa: E402

REPO = HERE.parents[1]
DIAGNOSTIC = "model diagnostic: eval_batch_pool_ok=1/1\n"
REPRO_SOURCE = r'''
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
#ifdef LINE_BUFFERED
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
#endif
    const int n = std::atoi(argv[1]);
    const int padding = std::atoi(argv[2]);
    std::printf("running eval_probs on %d examples\n", n);
    for (int i = 0; i < n; i++) {
        std::fprintf(stderr, "model diagnostic: eval_batch_pool_ok=1/1\n");
        std::printf("example %d: K=2 len=16 pred=0 probs=", i);
        std::printf("0:0.6000 1:0.4000");
        std::printf("%*s", padding, "");
        std::printf("\n");
    }
    std::printf("infer_examples:  %d\n", n);
    return 0;
}
'''


def merged_runner_output(binary: Path, rows: int, padding: int) -> str:
    """Mirror colab_run.py's merged pipe and line-based re-print exactly."""
    proc = subprocess.Popen([str(binary), str(rows), str(padding)],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace")
    sink = io.StringIO()
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", file=sink, flush=True)
    proc.stdout.close()
    rc = proc.wait()
    if rc != 0:
        raise AssertionError(f"repro exit {rc}")
    return sink.getvalue()


class InferStreamIntegrityTest(unittest.TestCase):
    def assert_clean_stream(self, text: str, rows: int) -> None:
        items = [{"labels": ["a", "b"]} for _ in range(rows)]
        strict = collect.strict_eval_examples(text, items, 16)
        self.assertEqual(set(strict), set(range(rows)))
        parsed = parse_infer.parse_infer_output(text)
        self.assertEqual(set(parsed), set(range(rows)))
        lines = text.splitlines()
        diagnostics = [line for line in lines if "eval_batch_pool_ok" in line]
        self.assertEqual(diagnostics, [DIAGNOSTIC.rstrip("\n")] * rows)
        self.assertFalse(any(line.startswith("example ") and "model diagnostic:" in line
                             for line in lines))

    def test_infer_main_enables_line_buffering_before_output(self):
        source = (REPO / "src/infer.cpp").read_text()
        main = source.index("int main(int argc, char** argv)")
        guard = source.index("std::setvbuf(stdout, nullptr, _IOLBF, 0);", main)
        first_stdout = source.index("std::printf", main)
        self.assertLess(main, guard)
        self.assertLess(guard, first_stdout)

    def test_merged_pipe_repro_and_boundary_sweep(self):
        if shutil.which("g++") is None:
            self.skipTest("g++ is required for the CPU stdio repro")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "repro.cpp"
            source.write_text(REPRO_SOURCE)
            broken = root / "broken"
            fixed = root / "fixed"
            subprocess.run(["g++", "-O2", "-std=c++17", str(source), "-o", str(broken)],
                           check=True, capture_output=True, text=True)
            subprocess.run(["g++", "-O2", "-std=c++17", "-DLINE_BUFFERED",
                            str(source), "-o", str(fixed)], check=True,
                           capture_output=True, text=True)

            # The unfixed stream must fail closed, proving the repro has teeth.
            broken_text = merged_runner_output(broken, 2311, 96)
            with self.assertRaises(ValueError):
                collect.strict_eval_examples(
                    broken_text, [{"labels": ["a", "b"]} for _ in range(2311)], 16)

            for padding in (0, 1, 63, 64, 255, 1024, 3072, 4095):
                with self.subTest(padding=padding):
                    self.assert_clean_stream(merged_runner_output(fixed, 256, padding), 256)

            # Merging must not drop or reorder bytes within either original stream.
            rows = 2311
            merged = merged_runner_output(fixed, rows, 96)
            separate = subprocess.run([str(fixed), str(rows), "96"],
                                      check=True, capture_output=True, text=True)
            merged_lines = merged.splitlines(keepends=True)
            stdout_from_merged = "".join(line for line in merged_lines
                                         if "eval_batch_pool_ok" not in line)
            stderr_from_merged = "".join(line for line in merged_lines
                                         if "eval_batch_pool_ok" in line)
            self.assertEqual(stdout_from_merged, separate.stdout)
            self.assertEqual(stderr_from_merged, separate.stderr)
            self.assert_clean_stream(merged, rows)


if __name__ == "__main__":
    unittest.main()
