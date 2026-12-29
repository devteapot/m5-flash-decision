// CPU-only, manifest-bound LM->decision STRIP caller for the O4 fixture.
//
// Usage (no architecture/identity/count overrides are accepted):
//   lm_strip_manifest --manifest FIXTURE.json --manifest-sha256 SHA256
//     --source SYNTHETIC_LM.bin --output SYNTHETIC_DECISION.bin
//     --expect-arm line3 --expect-source-job cpu-o4-synthetic
//     --expect-training-head E014D347... --expect-seed 42 --fixture-only
//
// The architecture comes ONLY from the SHA-pinned manifest. The real strip is
// src/lm_bridge.h; this tools/ caller is not linked into production. Output is
// created O_EXCL mode 0600 only after every manifest/source/layout/decode and
// byte-verbatim check passes. This assignment runs --fixture-only mode only;
// non-fixture mode requires a LEAD_REVIEWED manifest and a separate exact GO.

#include "tools/lm_transfer_manifest.h"

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

[[noreturn]] void cli_fail(const std::string& message) {
    throw std::runtime_error("lm_strip_manifest: " + message);
}

uint64_t parse_seed(const std::string& text) {
    if (text.empty()) cli_fail("empty --expect-seed");
    for (char c : text) {
        if (c < '0' || c > '9') cli_fail("invalid --expect-seed");
    }
    size_t used = 0;
    unsigned long long value = 0;
    try {
        value = std::stoull(text, &used, 10);
    } catch (const std::exception&) {
        cli_fail("invalid --expect-seed");
    }
    if (used != text.size()) cli_fail("invalid --expect-seed");
    return static_cast<uint64_t>(value);
}

void write_oexcl_0600(const std::string& path, const std::vector<uint8_t>& bytes) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) cli_fail("output O_EXCL create failed: " + std::string(std::strerror(errno)));
    size_t offset = 0;
    bool ok = true;
    while (offset < bytes.size()) {
        const ssize_t written = ::write(fd, bytes.data() + offset, bytes.size() - offset);
        if (written < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        if (written == 0) {
            ok = false;
            break;
        }
        offset += static_cast<size_t>(written);
    }
    if (::close(fd) != 0) ok = false;
    if (!ok) {
        ::unlink(path.c_str());
        cli_fail("output write/close failed");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::map<std::string, std::string> args;
        bool fixture_only = false;
        const std::set<std::string> valued = {
            "--manifest", "--manifest-sha256", "--source", "--output",
            "--expect-arm", "--expect-source-job", "--expect-training-head",
            "--expect-seed"
        };
        for (int i = 1; i < argc;) {
            const std::string key = argv[i];
            if (key == "--fixture-only") {
                if (fixture_only) cli_fail("duplicate --fixture-only");
                fixture_only = true;
                ++i;
                continue;
            }
            if (!valued.count(key)) cli_fail("unknown argument: " + key);
            if (args.count(key)) cli_fail("duplicate argument: " + key);
            if (i + 1 >= argc) cli_fail("missing value for " + key);
            args[key] = argv[i + 1];
            i += 2;
        }
        for (const auto& key : valued) {
            if (!args.count(key)) cli_fail("missing required argument: " + key);
        }
        if (args.size() != valued.size()) cli_fail("argument count mismatch");

        const std::string& output = args["--output"];
        if (file_exists(output)) cli_fail("output already exists");
        const std::vector<uint8_t> manifest_bytes = read_bytes(args["--manifest"]);
        const std::vector<uint8_t> source_bytes = read_bytes(args["--source"]);
        const lm_transfer_manifest::StripOutcome out =
            lm_transfer_manifest::strip_bytes(
                manifest_bytes, args["--manifest-sha256"], source_bytes,
                args["--expect-arm"], args["--expect-source-job"],
                args["--expect-training-head"], parse_seed(args["--expect-seed"]),
                fixture_only);

        // All rejection paths above precede this first output creation.
        write_oexcl_0600(output, out.bridge.bytes);

        std::cout << "LM_STRIP_MANIFEST_OK\n"
                  << "schema=" << out.manifest.schema << "\n"
                  << "arm=" << out.manifest.arm << "\n"
                  << "source_job=" << out.manifest.source_job << "\n"
                  << "source_step=" << out.manifest.source_step << "\n"
                  << "training_head=" << out.manifest.training_head << "\n"
                  << "seed=" << out.manifest.seed << "\n"
                  << "arch=d" << out.manifest.arch.d_model
                  << ",H" << out.manifest.arch.n_heads
                  << ",L" << out.manifest.arch.n_layers
                  << ",ff" << out.manifest.arch.d_ff
                  << ",K" << out.manifest.arch.k_max
                  << ",T" << out.manifest.arch.max_seq_len
                  << ",lm" << out.manifest.lm_mode << "\n"
                  << "vocab_size=" << out.manifest.vocab_size << "\n"
                  << "lm_num_params=" << out.lm_num_params << "\n"
                  << "dec_num_params=" << out.dec_num_params << "\n"
                  << "off_lm_head=" << out.off_lm_head << "\n"
                  << "dropped_tail_floats=" << out.dropped_tail_floats << "\n"
                  << "manifest_sha256=" << out.manifest_sha256 << "\n"
                  << "source_sha256=" << out.source_sha256 << "\n"
                  << "stripped_sha256=" << out.stripped_sha256 << "\n"
                  << "source_identity=" << out.bridge.source_identity << "\n"
                  << "target_identity=" << out.bridge.target_identity << "\n"
                  << "prefix_verbatim=PASS\n"
                  << "dropped_tail_exact=PASS\n"
                  << "source_lm_decode=PASS source_decision_reject=PASS\n"
                  << "output_decision_decode=PASS output_lm_reject=PASS\n"
                  << "fresh_optimizer_step0=PASS\n"
                  << "fixture_only=" << (fixture_only ? 1 : 0) << "\n"
                  << "attach_path=NOT_INCLUDED\n"
                  << "actual_checkpoint_strip="
                  << (fixture_only ? "POST_CHECKPOINT_GATES_PENDING"
                                   : "MANIFEST_BOUND_STRIP_COMPLETE") << "\n"
                  << "stage2_step0_load=NOT_EXECUTED\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
