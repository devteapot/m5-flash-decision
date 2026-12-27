#!/usr/bin/env python3
"""Build and run host-only checkpoint layout-identity tests with sanitizers."""

import os
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "tools" / "checkpoint_layout_identity_cpu_test.cpp"
BASELINE = "d80bfd792960b389dd6fa697591a4ce5eb47885d"


class CheckpointLayoutIdentityTest(unittest.TestCase):
    def test_cpp_cpu_controls(self):
        cxx = os.environ.get("CXX", "g++")
        if not shutil.which(cxx):
            self.skipTest("C++ compiler not available")
        with tempfile.TemporaryDirectory(prefix="checkpoint-layout-identity-") as tmp:
            executable = Path(tmp) / "checkpoint_layout_identity_cpu_test"
            command = [
                cxx, "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                "-fno-sanitize-recover=all", "-I", str(REPO), str(SRC),
                "-o", str(executable),
            ]
            compiled = subprocess.run(command, capture_output=True, text=True, timeout=300)
            sanitized = True
            if compiled.returncode != 0 and (
                "libasan" in compiled.stderr or "libubsan" in compiled.stderr
            ):
                clang = shutil.which("clang++")
                if clang:
                    compiled = subprocess.run(
                        [clang] + command[1:], capture_output=True, text=True, timeout=300
                    )
                if compiled.returncode != 0:
                    sanitized = False
                    command = [
                        cxx, "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
                        "-I", str(REPO), str(SRC), "-o", str(executable),
                    ]
                    compiled = subprocess.run(
                        command, capture_output=True, text=True, timeout=300
                    )
            self.assertEqual(compiled.returncode, 0, compiled.stdout + compiled.stderr)
            env = dict(os.environ)
            if sanitized:
                env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
                env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
            run = subprocess.run(
                [str(executable)], capture_output=True, text=True, timeout=300, env=env
            )
            print(run.stdout, flush=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn("CHECKPOINT_LAYOUT_IDENTITY_CPU_OK", run.stdout)
            self.assertIn("V2_CROSS_LOAD_NEGATIVES_OK", run.stdout)
            self.assertIn("LEGACY_KNOWN_ANSWER_OK", run.stdout)
            self.assertIn("V162_LEGACY_GATES_OK", run.stdout)
            self.assertIn("V2_WARM_START_GUARDS_OK", run.stdout)
            print("sanitizers:", "ASan+UBSan" if sanitized else "unavailable", flush=True)

    def test_warm_start_uses_v2_layout_contexts(self):
        warm_start = (REPO / "src" / "warm_start.h").read_text()
        tool = (REPO / "evals" / "od-repr" / "arm1_warmstart.cpp").read_text()
        fake_model = (REPO / "evals" / "od-repr" / "arm1_initfrom_cpu_test.cpp").read_text()
        self.assertIn("warm-start requires checkpoint identity version 2", warm_start)
        self.assertIn("source context layout SHA mismatch vs derived layout", warm_start)
        self.assertIn("target context layout SHA mismatch vs derived layout", warm_start)
        self.assertIn("param_init::checkpoint_context_from_layout(cfg, layout)", tool)
        self.assertIn("WARMSTART_SOURCE_LAYOUT_SHA256=", tool)
        self.assertIn("WARMSTART_TARGET_LAYOUT_SHA256=", tool)
        self.assertIn("param_init::checkpoint_context_from_layout(config, layout)", fake_model)
        self.assertNotIn("checkpoint_context_from_config(config, num_params)", fake_model)
        print("WARM_START_V2_CONTEXT_MARKERS_OK", flush=True)

    def test_untouched_baseline_decoder_rejects_v2(self):
        cxx = os.environ.get("CXX", "g++")
        if not shutil.which(cxx):
            self.skipTest("C++ compiler not available")
        config_cpp = r'''
    ModelConfig cfg;
    cfg.vocab_size = 32;
    cfg.d_model = 64;
    cfg.n_heads = 2;
    cfg.n_kv_heads = 2;
    cfg.n_layers = 3;
    cfg.d_ff = 128;
    cfg.max_seq_len = 64;
    cfg.k_max = 2;
    cfg.pad_id = 0;
    cfg.sep_id = 1;
    cfg.decide_id = 2;
    cfg.option_roles.role_image_sha256 = std::string(64, 'a');
    cfg.vocab_sha256 = std::string(64, 'b');
'''
        writer_cpp = textwrap.dedent(r'''
            #include "src/model.h"
            #include "src/param_init.h"
            #include <cstdio>
            #include <string>
            #include <vector>
            int main(int argc, char** argv) {
                if (argc != 2) return 2;
''') + config_cpp + textwrap.dedent(r'''
                    const auto layout = param_init::compute_layout(cfg);
                    const auto ctx = param_init::checkpoint_context_from_layout(cfg, layout);
                    std::vector<float> payload(layout.num_params, 0.0f);
                    const auto bytes = option_roles_detail::encode_checkpoint(
                        ctx, payload.data(), payload.size() * sizeof(float));
                    write_bytes(argv[1], bytes.data(), bytes.size());
                    std::printf("V2_WRITER_OK bytes=%zu sha256=%s\n", bytes.size(),
                                option_roles_detail::sha256_hex(bytes).c_str());
                    return 0;
                }
''')
        decoder_cpp = textwrap.dedent(r'''
            #include "src/model.h"
            #include "src/param_init.h"
            #include <cstdio>
            #include <string>
            #include <vector>
            int main(int argc, char** argv) {
                if (argc != 2) return 2;
''') + config_cpp + textwrap.dedent(r'''
                    const auto layout = param_init::compute_layout(cfg);
                    const auto ctx = checkpoint_context_from_config(cfg, layout.num_params);
                    try {
                        const auto data = read_bytes(argv[1]);
                        const auto payload = option_roles_detail::decode_checkpoint(data, ctx);
                        std::fprintf(stderr, "BASELINE_ACCEPTED_V2 bytes=%zu\n", payload.size);
                        return 1;
                    } catch (const std::exception& error) {
                        std::printf("BASELINE_V1_DECODER_REJECTS_V2_OK error=%s\n",
                                    error.what());
                        return 0;
                    }
                }
''')
        with tempfile.TemporaryDirectory(prefix="checkpoint-version-regression-") as tmp_name:
            tmp = Path(tmp_name)
            base = tmp / "base"
            (base / "src").mkdir(parents=True)
            for name in ("common.h", "option_roles.h", "model.h", "param_init.h"):
                shown = subprocess.run(
                    ["git", "show", f"{BASELINE}:src/{name}"], cwd=REPO,
                    capture_output=True, text=True, timeout=60)
                self.assertEqual(shown.returncode, 0, shown.stdout + shown.stderr)
                (base / "src" / name).write_text(shown.stdout)
            writer_source = tmp / "writer.cpp"
            decoder_source = tmp / "decoder.cpp"
            writer_source.write_text(writer_cpp)
            decoder_source.write_text(decoder_cpp)
            writer = tmp / "writer"
            decoder = tmp / "decoder"
            checkpoint = tmp / "v2.bin"
            flags = ["-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror"]
            built_writer = subprocess.run(
                [cxx, *flags, "-I", str(REPO), str(writer_source), "-o", str(writer)],
                capture_output=True, text=True, timeout=180)
            self.assertEqual(built_writer.returncode, 0,
                             built_writer.stdout + built_writer.stderr)
            built_decoder = subprocess.run(
                [cxx, *flags, "-I", str(base), str(decoder_source), "-o", str(decoder)],
                capture_output=True, text=True, timeout=180)
            self.assertEqual(built_decoder.returncode, 0,
                             built_decoder.stdout + built_decoder.stderr)
            written = subprocess.run([str(writer), str(checkpoint)],
                                     capture_output=True, text=True, timeout=60)
            self.assertEqual(written.returncode, 0, written.stdout + written.stderr)
            self.assertEqual(checkpoint.read_bytes()[:8], b"M5CKPT2\x00")
            rejected = subprocess.run([str(decoder), str(checkpoint)],
                                      capture_output=True, text=True, timeout=60)
            print(written.stdout, flush=True)
            print(rejected.stdout, flush=True)
            self.assertEqual(rejected.returncode, 0,
                             rejected.stdout + rejected.stderr)
            self.assertIn("BASELINE_V1_DECODER_REJECTS_V2_OK", rejected.stdout)
            print(f"BASELINE_PIN={BASELINE}", flush=True)

    def test_train_and_eval_preflight_markers(self):
        train = (REPO / "src" / "train.cpp").read_text()
        infer = (REPO / "src" / "infer.cpp").read_text()
        model = (REPO / "src" / "model.cu").read_text()
        options = (REPO / "src" / "option_roles.h").read_text()
        for name, source, load_marker in (
            ("train", train, "model->load(args.init_from)"),
            ("infer", infer, "model->load(args.checkpoint)"),
        ):
            with self.subTest(driver=name):
                self.assertIn("param_init::checkpoint_context_from_layout", source)
                self.assertIn("checkpoint_identity_version:", source)
                # The payload-version marker must be DERIVED from the layout
                # (param_init::layout_payload_version), never a hardcoded
                # literal, so an R>0 (v2 payload) run prints the true version.
                self.assertIn("checkpoint_layout_payload_version: %s", source)
                self.assertIn("param_init::layout_payload_version(ckpt_layout)", source)
                self.assertNotIn("payload_version: m5-host-parameter-layout-v1", source)
                self.assertIn("checkpoint_layout_sha256:", source)
                self.assertIn("checkpoint_identity_sha256:", source)
                self.assertLess(source.index("checkpoint_layout_sha256:"), source.index(load_marker))
        self.assertLess(train.index("checkpoint_layout_sha256:"), train.index("model->save("))
        self.assertIn("layout_sha256_ = param_init::layout_sha256(lay);", model)
        self.assertIn("current_layout_sha != layout_sha256_", model)
        self.assertIn("param_init::checkpoint_context_from_layout(", model)
        self.assertEqual(model.count("checkpoint_context_for_io()"), 3)
        self.assertNotIn("checkpoint_context_from_config(config, num_params)", model)
        self.assertIn("m5-checkpoint-identity-v2\\n", options)
        self.assertIn("kCheckpointMagicV2", options)
        print("TRAIN_EVAL_PREFLIGHT_MARKERS_OK layout_before_load_and_save=true", flush=True)


if __name__ == "__main__":
    unittest.main()
