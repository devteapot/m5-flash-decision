// tools/derive_checkpoint_cli.cpp — CPU-only Arm E derive_checkpoint CLI
// (seat pod-readout-derive). Exposes the existing src/iterative_readout.h
// derive_checkpoint header through a small host-only CLI with a FIXED derive
// seed of 42 (no tuning): the target is always the designed R=3
// (kA1IterativeDesignedR) layout with a1_pool=1, and the source must be the
// R=0 V2 incumbent checkpoint of the SAME geometry (fail closed on any
// geometry/layout/identity/mode mismatch, per the header contract).
//
// No CUDA, no GPU, no training, no eval, no network. Host-only derivation
// through the exact production encode/decode path (src/option_roles.h) and
// parameter layout (src/param_init.h).
//
// Usage:
//   derive_checkpoint_cli --vocab-size V --vocab-sha256 HEX64
//     --role-image-sha256 HEX64 --k-max K --d-model D --n-heads H
//     --n-layers L --d-ff F --source SRC.bin --out OUT.bin
//
// Fixed internally (not user-tunable):
//   derive seed = 42, target a1_iterative = 3 (kA1IterativeDesignedR),
//   target a1_pool = 1, source mode = R=0 V2 incumbent of the same geometry.
//
// Output: OUT.bin written mode 0600 O_EXCL (parent dir must be 0700), then a
// single parseable summary line on stdout:
//   DERIVE_OK src_params=N tgt_params=M delta=D src_identity=HEX tgt_identity=HEX
//   src_layout=HEX tgt_layout=HEX out_sha256=HEX
// Exit 0 on success; exit 1 with the fail-closed reason on stderr otherwise.
//
// Build: g++ -std=c++17 -O1 -g -Wall -Wextra -I. -o /tmp/derive_cli tools/derive_checkpoint_cli.cpp

#include "src/model.h"
#include "src/param_init.h"
#include "src/iterative_readout.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint64_t kDeriveSeed = 42;  // fixed; no tuning

struct CliArgs {
    int vocab_size = 0;
    std::string vocab_sha256;
    std::string role_image_sha256;
    int k_max = 0;
    int d_model = 0;
    int n_heads = 0;
    int n_layers = 0;
    int d_ff = 0;
    std::string source_path;
    std::string out_path;
};

[[noreturn]] void usage(const char* argv0) {
    std::fprintf(stderr,
        "usage: %s --vocab-size V --vocab-sha256 HEX64 --role-image-sha256 HEX64\n"
        "          --k-max K --d-model D --n-heads H --n-layers L --d-ff F\n"
        "          --source SRC.bin --out OUT.bin\n"
        "fixed: derive seed=42, target R=3 (kA1IterativeDesignedR), a1_pool=1\n",
        argv0);
    std::exit(2);
}

int parse_int(const std::string& flag, const std::string& value) {
    size_t pos = 0;
    int v = 0;
    try {
        v = std::stoi(value, &pos);
    } catch (const std::exception&) {
        throw std::runtime_error("bad integer for " + flag + ": " + value);
    }
    if (pos != value.size())
        throw std::runtime_error("bad integer for " + flag + ": " + value);
    return v;
}

CliArgs parse_args(int argc, char** argv) {
    CliArgs a;
    bool have_vocab_size = false, have_vocab_sha = false, have_role_sha = false;
    bool have_k_max = false, have_d = false, have_h = false, have_l = false;
    bool have_ff = false, have_src = false, have_out = false;
    for (int i = 1; i < argc; i++) {
        const std::string flag = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc)
                throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };
        if (flag == "--vocab-size") { a.vocab_size = parse_int(flag, next("--vocab-size")); have_vocab_size = true; }
        else if (flag == "--vocab-sha256") { a.vocab_sha256 = next("--vocab-sha256"); have_vocab_sha = true; }
        else if (flag == "--role-image-sha256") { a.role_image_sha256 = next("--role-image-sha256"); have_role_sha = true; }
        else if (flag == "--k-max") { a.k_max = parse_int(flag, next("--k-max")); have_k_max = true; }
        else if (flag == "--d-model") { a.d_model = parse_int(flag, next("--d-model")); have_d = true; }
        else if (flag == "--n-heads") { a.n_heads = parse_int(flag, next("--n-heads")); have_h = true; }
        else if (flag == "--n-layers") { a.n_layers = parse_int(flag, next("--n-layers")); have_l = true; }
        else if (flag == "--d-ff") { a.d_ff = parse_int(flag, next("--d-ff")); have_ff = true; }
        else if (flag == "--source") { a.source_path = next("--source"); have_src = true; }
        else if (flag == "--out") { a.out_path = next("--out"); have_out = true; }
        else usage(argv[0]);
    }
    if (!have_vocab_size || !have_vocab_sha || !have_role_sha || !have_k_max ||
        !have_d || !have_h || !have_l || !have_ff || !have_src || !have_out)
        usage(argv[0]);
    return a;
}

ModelConfig make_src_cfg(const CliArgs& a) {
    ModelConfig cfg;
    cfg.vocab_size = a.vocab_size;
    cfg.d_model = a.d_model;
    cfg.n_heads = a.n_heads;
    cfg.n_layers = a.n_layers;
    cfg.d_ff = a.d_ff;
    cfg.k_max = a.k_max;
    cfg.vocab_sha256 = a.vocab_sha256;
    cfg.option_roles.role_image_sha256 = a.role_image_sha256;
    cfg.a1_pool = 1;
    cfg.a1_iterative = 0;  // source is the R=0 incumbent of this geometry
    return cfg;
}

void require_parent_0700(const std::string& path) {
    auto parent = std::filesystem::path(path).parent_path();
    if (parent.empty()) parent = ".";
    struct stat info {};
    if (lstat(parent.c_str(), &info) != 0 || !S_ISDIR(info.st_mode) ||
        (info.st_mode & 0777) != 0700)
        throw std::runtime_error("output parent is not a real mode-0700 directory: " +
                                 parent.string());
}

void write_new_secure_0600(const std::string& path, const std::vector<uint8_t>& bytes) {
    require_parent_0700(path);
    int descriptor;
    do {
        descriptor = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    } while (descriptor < 0 && errno == EINTR);
    if (descriptor < 0)
        throw std::runtime_error("output already exists or cannot be created: " + path);
    size_t offset = 0;
    try {
        while (offset < bytes.size()) {
            const ssize_t count = write(descriptor, bytes.data() + offset,
                                        bytes.size() - offset);
            if (count > 0) offset += static_cast<size_t>(count);
            else if (count < 0 && errno == EINTR) continue;
            else throw std::runtime_error("short output write: " + path);
        }
        if (close(descriptor) != 0) {
            descriptor = -1;
            throw std::runtime_error("output close failed: " + path);
        }
        descriptor = -1;
        struct stat info {};
        if (lstat(path.c_str(), &info) != 0 || !S_ISREG(info.st_mode) ||
            (info.st_mode & 0777) != 0600)
            throw std::runtime_error("output is not regular mode 0600: " + path);
        if (read_bytes(path) != bytes)
            throw std::runtime_error("output readback mismatch: " + path);
    } catch (...) {
        if (descriptor >= 0) close(descriptor);
        throw;
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const CliArgs args = parse_args(argc, argv);

        // Source context: the R=0 V2 incumbent layout of the target geometry.
        const ModelConfig src_cfg = make_src_cfg(args);
        const param_init::Layout lay_src = param_init::compute_layout(src_cfg);
        const auto source_ctx = param_init::checkpoint_context_from_layout(src_cfg, lay_src);

        // Target config: fixed designed R=3 with a1_pool=1 (seed fixed at 42).
        ModelConfig tgt_cfg = src_cfg;
        tgt_cfg.a1_iterative = kA1IterativeDesignedR;
        tgt_cfg.a1_pool = 1;

        const std::vector<uint8_t> source_bytes = read_bytes(args.source_path);
        const iterative_readout::DeriveResult result = iterative_readout::derive_checkpoint(
            source_bytes, source_ctx, tgt_cfg, kDeriveSeed);

        write_new_secure_0600(args.out_path, result.bytes);

        std::printf("DERIVE_OK src_params=%llu tgt_params=%llu delta=%llu "
                    "src_identity=%s tgt_identity=%s src_layout=%s tgt_layout=%s "
                    "out_sha256=%s\n",
                    (unsigned long long)result.num_params_src,
                    (unsigned long long)result.num_params_tgt,
                    (unsigned long long)(result.num_params_tgt - result.num_params_src),
                    result.source_identity.c_str(), result.target_identity.c_str(),
                    result.source_layout_sha.c_str(), result.target_layout_sha.c_str(),
                    option_roles_detail::sha256_hex(result.bytes).c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "DERIVE_FAIL %s\n", e.what());
        return 1;
    }
}
