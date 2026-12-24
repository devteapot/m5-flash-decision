// Strict, payload-preserving V1 -> V2 checkpoint migration for the reviewed
// B-best init. Host-only: no CUDA, training, network, or OD data is used.
#include "src/model.h"
#include "src/param_init.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

std::string sha(const std::vector<uint8_t>& bytes) {
    return option_roles_detail::sha256_hex(bytes);
}

std::vector<uint8_t> read_secure(const std::string& path,
                                 const std::string& expected_sha = "") {
    struct stat before {};
    if (lstat(path.c_str(), &before) != 0 || !S_ISREG(before.st_mode) ||
        (before.st_mode & 0777) != 0600)
        throw std::runtime_error("input is not regular mode 0600: " + path);
    const auto bytes = read_bytes(path);
    struct stat after {};
    if (lstat(path.c_str(), &after) != 0 || !S_ISREG(after.st_mode) ||
        (after.st_mode & 0777) != 0600 || after.st_size != before.st_size)
        throw std::runtime_error("input changed during read: " + path);
    if (!expected_sha.empty() && sha(bytes) != expected_sha)
        throw std::runtime_error("input SHA-256 mismatch: " + path);
    return bytes;
}

void require_parent(const std::string& path) {
    auto parent = std::filesystem::path(path).parent_path();
    if (parent.empty()) parent = ".";
    struct stat info {};
    if (lstat(parent.c_str(), &info) != 0 || !S_ISDIR(info.st_mode) ||
        (info.st_mode & 0777) != 0700)
        throw std::runtime_error("output parent is not a real mode-0700 directory");
}

void write_new_secure(const std::string& path, const std::vector<uint8_t>& bytes) {
    require_parent(path);
    int descriptor;
    do {
        descriptor = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    } while (descriptor < 0 && errno == EINTR);
    if (descriptor < 0)
        throw std::runtime_error("output already exists or cannot be created: " + path);
    size_t offset = 0;
    try {
        while (offset < bytes.size()) {
            const ssize_t count = write(descriptor, bytes.data() + offset, bytes.size() - offset);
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

std::vector<uint8_t> payload_bytes(const option_roles_detail::CheckpointPayload& payload) {
    if (!payload.data || payload.size == 0) throw std::runtime_error("empty checkpoint payload");
    return std::vector<uint8_t>(payload.data, payload.data + payload.size);
}

std::string json_string(const std::string& value) {
    std::string out = "\"";
    for (const char c : value) {
        if (c == '\\' || c == '\"') out += '\\';
        if (c == '\n' || c == '\r' || c == '\t') out += ' ';
        else out += c;
    }
    out += "\"";
    return out;
}

std::map<std::string, std::string> parse_args(int argc, char** argv) {
    std::map<std::string, std::string> args;
    for (int i = 1; i < argc; i++) {
        const std::string key = argv[i];
        if (key.rfind("--", 0) != 0 || i + 1 >= argc)
            throw std::runtime_error("invalid argument: " + key);
        if (args.count(key)) throw std::runtime_error("duplicate argument: " + key);
        args[key] = argv[++i];
    }
    return args;
}

const std::string& required(const std::map<std::string, std::string>& args,
                            const std::string& key) {
    const auto it = args.find(key);
    if (it == args.end() || it->second.empty())
        throw std::runtime_error("missing required argument: " + key);
    return it->second;
}

template <typename Function>
void require_reject(Function&& fn, const std::string& message) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("negative control was accepted: " + message);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto args = parse_args(argc, argv);
        const auto source_path = required(args, "--source-checkpoint");
        const auto source_report_path = required(args, "--source-report");
        const auto target_data = required(args, "--target-data-dir");
        const auto output_path = required(args, "--output");
        const auto report_path = required(args, "--report");
        const auto source_bytes = read_secure(
            source_path, required(args, "--expected-source-checkpoint-sha256"));
        read_secure(source_report_path, required(args, "--expected-source-report-sha256"));
        const auto meta_bytes = read_secure(
            target_data + "/meta.json", required(args, "--expected-target-meta-sha256"));
        const auto vocab_bytes = read_secure(
            target_data + "/vocab.json", required(args, "--expected-target-vocab-sha256"));

        MetaInfo meta = load_meta(target_data);
        if (read_bytes(target_data + "/meta.json") != meta_bytes)
            throw std::runtime_error("target meta changed during load");
        if (meta.vocab_size != 16384 || meta.max_seq_len != 1024 || meta.k_max != 8)
            throw std::runtime_error("target meta shape mismatch");
        ModelConfig cfg = model_config_from_meta(meta);
        cfg.d_model = 128;
        cfg.n_heads = 4;
        cfg.n_kv_heads = 0;
        cfg.native_tc_attn = 0;
        cfg.native_bwd_splitk = 0;
        cfg.n_layers = 4;
        cfg.d_ff = 512;
        cfg.compute_dtype = ComputeDtype::BF16;
        cfg.a1_pool = 1;
        if (cfg.vocab_sha256 != sha(vocab_bytes) ||
            cfg.vocab_sha256 != required(args, "--expected-target-vocab-sha256"))
            throw std::runtime_error("target vocab identity mismatch");
        if (cfg.option_roles.role_image_sha256 !=
            required(args, "--expected-target-role-image-sha256"))
            throw std::runtime_error("target role image mismatch");

        const auto layout = param_init::compute_layout(cfg);
        if (layout.num_params != 3017856)
            throw std::runtime_error("target parameter count mismatch");
        const auto layout_sha = param_init::layout_sha256(layout);
        if (layout_sha != required(args, "--expected-target-layout-sha256"))
            throw std::runtime_error("target layout SHA-256 mismatch");
        const auto v1 = checkpoint_context_from_config(cfg, layout.num_params);
        const auto v1_identity = option_roles_detail::checkpoint_identity_sha256(v1);
        if (v1_identity != required(args, "--expected-source-identity-sha256"))
            throw std::runtime_error("source V1 identity mismatch");
        const auto v2 = param_init::checkpoint_context_from_layout(cfg, layout);
        const auto v2_identity = option_roles_detail::checkpoint_identity_sha256(v2);
        if (v2_identity != required(args, "--expected-target-identity-sha256"))
            throw std::runtime_error("target V2 identity mismatch");

        if (source_bytes.size() != 12071516 ||
            !std::equal(option_roles_detail::kCheckpointMagic.begin(),
                        option_roles_detail::kCheckpointMagic.end(), source_bytes.begin()))
            throw std::runtime_error("source is not the pinned V1 checkpoint shape");
        const auto source_payload = option_roles_detail::decode_checkpoint(source_bytes, v1);
        const auto source_payload_bytes = payload_bytes(source_payload);
        if (source_payload_bytes.size() != 12071424 ||
            sha(source_payload_bytes) != required(args, "--expected-source-payload-sha256"))
            throw std::runtime_error("source payload identity mismatch");
        std::vector<float> params(layout.num_params);
        std::memcpy(params.data(), source_payload_bytes.data(), source_payload_bytes.size());
        for (const float value : params)
            if (!std::isfinite(value)) throw std::runtime_error("nonfinite source parameter");

        // The unmodified V1 source must fail under the production V2 context.
        require_reject([&] { (void)option_roles_detail::decode_checkpoint(source_bytes, v2); },
                       "V1 source decoded as V2");
        const auto output_bytes = option_roles_detail::encode_checkpoint(
            v2, params.data(), source_payload_bytes.size());
        if (output_bytes.size() != source_bytes.size() ||
            !std::equal(option_roles_detail::kCheckpointMagicV2.begin(),
                        option_roles_detail::kCheckpointMagicV2.end(), output_bytes.begin()))
            throw std::runtime_error("V2 output shape/magic mismatch");
        write_new_secure(output_path, output_bytes);
        const auto output_sha = sha(output_bytes);
        const auto readback = read_secure(output_path, output_sha);
        const auto output_payload = option_roles_detail::decode_checkpoint(readback, v2);
        if (payload_bytes(output_payload) != source_payload_bytes)
            throw std::runtime_error("migration changed parameter payload bytes");
        require_reject([&] { (void)option_roles_detail::decode_checkpoint(readback, v1); },
                       "V2 output decoded as V1");
        auto wrong_cfg = cfg;
        wrong_cfg.d_model = 160;
        wrong_cfg.n_heads = 5;
        wrong_cfg.n_layers = 7;
        wrong_cfg.d_ff = 576;
        const auto wrong_layout = param_init::compute_layout(wrong_cfg);
        const auto wrong_v2 = param_init::checkpoint_context_from_layout(wrong_cfg, wrong_layout);
        require_reject([&] { (void)option_roles_detail::decode_checkpoint(readback, wrong_v2); },
                       "wrong-layout V2 load");

        const std::string report =
            "{\n"
            " \"status\": \"PASS\",\n"
            " \"source_checkpoint\": " + json_string(source_path) + ",\n"
            " \"source_checkpoint_sha256\": " + json_string(sha(source_bytes)) + ",\n"
            " \"source_report_sha256\": " + json_string(required(args, "--expected-source-report-sha256")) + ",\n"
            " \"source_identity_sha256\": " + json_string(v1_identity) + ",\n"
            " \"source_payload_sha256\": " + json_string(sha(source_payload_bytes)) + ",\n"
            " \"target_layout_sha256\": " + json_string(layout_sha) + ",\n"
            " \"target_identity_sha256\": " + json_string(v2_identity) + ",\n"
            " \"output\": " + json_string(output_path) + ",\n"
            " \"output_sha256\": " + json_string(output_sha) + ",\n"
            " \"bytes\": 12071516,\n"
            " \"payload_bytes\": 12071424,\n"
            " \"finite_values\": 3017856,\n"
            " \"payload_byte_identical\": true,\n"
            " \"v1_source_rejected_by_v2\": true,\n"
            " \"v2_output_rejected_by_v1\": true,\n"
            " \"wrong_layout_rejected\": true,\n"
            " \"mode\": \"0600\"\n"
            "}\n";
        write_new_secure(report_path, std::vector<uint8_t>(report.begin(), report.end()));
        std::printf("CHECKPOINT_V1_TO_V2_MIGRATION_PASS output_sha256=%s "
                    "layout_sha256=%s identity=%s finite_values=3017856 "
                    "payload_byte_identical=true wrong_layout_rejected=true\n",
                    output_sha.c_str(), layout_sha.c_str(), v2_identity.c_str());
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "MIGRATION_ERROR: %s\n", error.what());
        return 1;
    }
}
