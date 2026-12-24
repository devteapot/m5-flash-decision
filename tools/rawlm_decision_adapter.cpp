// Fail-closed host CLI for the reviewed step-32768 Raw-LM -> decision adapter.
// Build: g++ -std=c++17 -O2 -Wall -Wextra -Werror -I . tools/rawlm_decision_adapter.cpp -o rawlm_decision_adapter
#include "tools/rawlm_decision_adapter.h"

#include <cerrno>
#include <fcntl.h>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <vector>

namespace {

using rawlm_decision_adapter::AdaptOptions;
using rawlm_decision_adapter::RawConfig;
using rawlm_decision_adapter::SourceMeta;

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error("rawlm_decision_adapter_cli: " + message);
}

std::string parent_path(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    if (slash == 0) return "/";
    return path.substr(0, slash);
}

std::string base_name(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

void require_absolute_file_path(const std::string& path, const std::string& name) {
    if (path.empty() || path[0] != '/' || base_name(path).empty() ||
        base_name(path) == "." || base_name(path) == "..")
        fail("invalid absolute file path for " + name);
}

void require_private_parent(const std::string& path) {
    const std::string parent = parent_path(path);
    struct stat st {};
    if (::lstat(parent.c_str(), &st) != 0) fail("cannot lstat parent " + parent);
    if (!S_ISDIR(st.st_mode) || S_ISLNK(st.st_mode)) fail("parent is not a real directory: " + parent);
    if ((st.st_mode & 0777) != 0700) fail("parent mode is not 0700: " + parent);
}

struct InputBytes {
    std::vector<uint8_t> bytes;
};

InputBytes read_secure(const std::string& path, size_t max_bytes) {
    require_absolute_file_path(path, "input");
    require_private_parent(path);
    struct stat before {};
    if (::lstat(path.c_str(), &before) != 0) fail("cannot lstat input " + path);
    if (!S_ISREG(before.st_mode) || S_ISLNK(before.st_mode)) fail("input is not a regular non-symlink: " + path);
    if ((before.st_mode & 0777) != 0600) fail("input mode is not 0600: " + path);
    if (before.st_size < 0 || static_cast<uint64_t>(before.st_size) > max_bytes)
        fail("input exceeds byte cap: " + path);
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) fail("cannot open input " + path + ": " + std::strerror(errno));
    try {
        struct stat opened {};
        if (::fstat(fd, &opened) != 0) fail("cannot fstat input " + path);
        if (!S_ISREG(opened.st_mode) || (opened.st_mode & 0777) != 0600 ||
            opened.st_dev != before.st_dev || opened.st_ino != before.st_ino ||
            opened.st_size != before.st_size)
            fail("input changed between lstat and open: " + path);
        InputBytes out;
        out.bytes.resize(static_cast<size_t>(opened.st_size));
        size_t done = 0;
        while (done < out.bytes.size()) {
            const ssize_t n = ::read(fd, out.bytes.data() + done, out.bytes.size() - done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) fail("short read or read error: " + path);
            done += static_cast<size_t>(n);
        }
        uint8_t extra = 0;
        const ssize_t n = ::read(fd, &extra, 1);
        if (n < 0 && errno == EINTR) fail("interrupted final read: " + path);
        if (n != 0) fail("input grew or final read failed: " + path);
        if (::close(fd) != 0) fail("cannot close input " + path);
        return out;
    } catch (...) {
        ::close(fd);
        throw;
    }
}

struct CreatedFile {
    std::string path;
    dev_t dev = 0;
    ino_t ino = 0;
    bool active = false;
};

void remove_created(CreatedFile& file) {
    if (!file.active) return;
    struct stat st {};
    if (::lstat(file.path.c_str(), &st) == 0 && S_ISREG(st.st_mode) &&
        st.st_dev == file.dev && st.st_ino == file.ino)
        (void)::unlink(file.path.c_str());
    file.active = false;
}

CreatedFile write_secure(const std::string& path, const std::vector<uint8_t>& bytes) {
    require_absolute_file_path(path, "output");
    require_private_parent(path);
    struct stat existing {};
    if (::lstat(path.c_str(), &existing) == 0) fail("output already exists: " + path);
    if (errno != ENOENT) fail("cannot inspect output path: " + path);
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) fail("cannot exclusively create output " + path + ": " + std::strerror(errno));
    CreatedFile created;
    created.path = path;
    created.active = true;
    try {
        struct stat st {};
        if (::fstat(fd, &st) != 0) fail("cannot fstat new output " + path);
        if (!S_ISREG(st.st_mode) || (st.st_mode & 0777) != 0600)
            fail("new output mode/type mismatch: " + path);
        created.dev = st.st_dev;
        created.ino = st.st_ino;
        size_t done = 0;
        while (done < bytes.size()) {
            const ssize_t n = ::write(fd, bytes.data() + done, bytes.size() - done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) fail("short write or write error: " + path);
            done += static_cast<size_t>(n);
        }
        if (::fsync(fd) != 0) fail("cannot fsync output " + path);
        if (::close(fd) != 0) fail("cannot close output " + path);
        struct stat after {};
        if (::lstat(path.c_str(), &after) != 0 || !S_ISREG(after.st_mode) ||
            S_ISLNK(after.st_mode) || (after.st_mode & 0777) != 0600 ||
            after.st_dev != created.dev || after.st_ino != created.ino ||
            static_cast<size_t>(after.st_size) != bytes.size())
            fail("output post-write verification failed: " + path);
        return created;
    } catch (...) {
        ::close(fd);
        remove_created(created);
        throw;
    }
}

std::string json_quote(const std::string& value) {
    std::string out = "\"";
    char buffer[7];
    for (unsigned char c : value) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
                    out += buffer;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out + "\"";
}

std::map<std::string, std::string> parse_args(int argc, char** argv) {
    static const std::set<std::string> allowed = {
        "--source-checkpoint", "--source-meta", "--source-vocab", "--target-data-dir",
        "--output", "--report", "--expected-source-checkpoint-sha256",
        "--expected-source-meta-sha256", "--expected-source-vocab-sha256",
        "--expected-target-meta-sha256", "--expected-target-vocab-sha256",
        "--expected-target-role-image-sha256", "--expected-target-identity-sha256"};
    std::map<std::string, std::string> args;
    for (int i = 1; i < argc; i++) {
        const std::string key = argv[i];
        if (!allowed.count(key)) fail("unknown argument " + key);
        if (args.count(key)) fail("duplicate argument " + key);
        if (i + 1 >= argc) fail("missing value for " + key);
        args[key] = argv[++i];
    }
    for (const auto& key : allowed)
        if (!args.count(key)) fail("missing required argument " + key);
    if (args["--output"] == args["--report"]) fail("output and report paths must differ");
    return args;
}

std::string raw_config_json(const RawConfig& c) {
    std::ostringstream out;
    out << "{\"vocab_size\":" << c.vocab_size << ",\"d_model\":" << c.d_model
        << ",\"n_heads\":" << c.n_heads << ",\"n_layers\":" << c.n_layers
        << ",\"d_ff\":" << c.d_ff << ",\"max_seq_len\":" << c.max_seq_len
        << ",\"pad_id\":" << c.pad_id << ",\"unk_id\":" << c.unk_id
        << ",\"bos_id\":" << c.bos_id << ",\"eos_id\":" << c.eos_id
        << ",\"rejected_decide_id\":" << c.rejected_decide_id
        << ",\"seed\":" << c.seed << ",\"step\":" << c.step << "}";
    return out.str();
}

std::string make_report(const std::map<std::string, std::string>& args,
                        const RawConfig& source_config, const SourceMeta& source_meta,
                        const ModelConfig& target_config, uint64_t source_num_params,
                        uint64_t target_num_params, const std::string& target_meta_sha256,
                        const rawlm_decision_adapter::AdaptResult& result) {
    std::ostringstream o;
    o << "{\n\"schema\":\"pod-oov-rawlm-decision-adapter-report-v1\",\n";
    o << "\"source\":{\"checkpoint_path\":" << json_quote(args.at("--source-checkpoint"))
      << ",\"checkpoint_sha256\":" << json_quote(result.source_sha256)
      << ",\"meta_path\":" << json_quote(args.at("--source-meta"))
      << ",\"meta_sha256\":" << json_quote(args.at("--expected-source-meta-sha256"))
      << ",\"vocab_path\":" << json_quote(args.at("--source-vocab"))
      << ",\"vocab_sha256\":" << json_quote(args.at("--expected-source-vocab-sha256"))
      << ",\"config\":" << raw_config_json(source_config)
      << ",\"num_params\":" << source_num_params << ",\"meta_identity\":{"
      << "\"schema\":" << json_quote(source_meta.schema)
      << ",\"model_interface\":" << json_quote(source_meta.model_interface)
      << ",\"data_class\":" << json_quote(source_meta.data_class)
      << ",\"apply_rule\":" << json_quote(source_meta.apply_rule)
      << ",\"identity_class\":" << json_quote(source_meta.identity_class) << "}},\n";
    o << "\"target\":{\"data_dir\":" << json_quote(args.at("--target-data-dir"))
      << ",\"meta_sha256\":" << json_quote(target_meta_sha256)
      << ",\"vocab_sha256\":" << json_quote(args.at("--expected-target-vocab-sha256"))
      << ",\"role_image_sha256\":" << json_quote(args.at("--expected-target-role-image-sha256"))
      << ",\"checkpoint_identity_sha256\":" << json_quote(result.target_identity)
      << ",\"vocab_size\":" << target_config.vocab_size << ",\"d_model\":" << target_config.d_model
      << ",\"n_heads\":" << target_config.n_heads << ",\"n_layers\":" << target_config.n_layers
      << ",\"d_ff\":" << target_config.d_ff << ",\"max_seq_len\":" << target_config.max_seq_len
      << ",\"k_max\":" << target_config.k_max << ",\"pad_id\":" << target_config.pad_id
      << ",\"sep_id\":" << target_config.sep_id << ",\"decide_id\":" << target_config.decide_id
      << ",\"num_params\":" << target_num_params << ",\"init_seed\":42"
      << ",\"optimizer_state\":\"fresh_adamw_checkpoint_contains_parameters_only\"},\n";
    o << "\"output\":{\"path\":" << json_quote(args.at("--output"))
      << ",\"sha256\":" << json_quote(result.output_sha256)
      << ",\"bytes\":" << result.bytes.size() << ",\"payload_bytes\":"
      << target_num_params * sizeof(float) << ",\"mode\":\"0600\"},\n";
    o << "\"accounting\":{\"copied_floats\":" << result.copied_floats
      << ",\"fresh_floats\":" << result.fresh_floats
      << ",\"unused_source_floats\":" << result.unused_source_floats
      << ",\"copied_embedding_rows\":" << result.copied_embedding_rows
      << ",\"fresh_embedding_rows\":" << result.fresh_embedding_rows
      << ",\"unused_source_embedding_rows\":" << result.unused_source_embedding_rows << "},\n";
    o << "\"embedding_map_sha256\":" << json_quote(result.embedding_map_sha256) << ",\n";
    o << "\"aliases\":[";
    for (size_t i = 0; i < result.aliases.size(); i++) {
        const auto& a = result.aliases[i];
        if (i) o << ",";
        o << "{\"id\":" << a.id << ",\"source_id\":" << a.source_id
          << ",\"target_id\":" << a.target_id << ",\"source_token\":" << json_quote(a.source_token)
          << ",\"target_token\":" << json_quote(a.target_token)
          << ",\"action\":" << json_quote(a.action) << "}";
    }
    o << "],\n\"embedding_rows\":[";
    for (size_t i = 0; i < result.embedding_rows.size(); i++) {
        const auto& row = result.embedding_rows[i];
        if (i) o << ",";
        o << "{\"target_id\":" << row.target_id << ",\"source_id\":" << row.source_id
          << ",\"action\":" << (row.action == 'C' ? "\"copy\"" : "\"fresh_seed42\"") << "}";
    }
    o << "],\n\"source_unused_embedding_rows\":[";
    for (size_t i = 0; i < result.source_unused_embedding_rows.size(); i++) {
        if (i) o << ",";
        o << result.source_unused_embedding_rows[i];
    }
    o << "],\n\"blocks\":[";
    for (size_t i = 0; i < result.blocks.size(); i++) {
        const auto& b = result.blocks[i];
        if (i) o << ",";
        o << "{\"name\":" << json_quote(b.name) << ",\"action\":" << json_quote(b.action)
          << ",\"source_offset\":" << b.source_offset << ",\"target_offset\":" << b.target_offset
          << ",\"floats\":" << b.floats << "}";
    }
    o << "]\n}\n";
    const std::string text = o.str();
    return text;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<CreatedFile> created;
    try {
        const auto args = parse_args(argc, argv);
        for (const auto& key : {"--source-checkpoint", "--source-meta", "--source-vocab",
                                "--output", "--report"})
            require_absolute_file_path(args.at(key), key);
        require_absolute_file_path(args.at("--target-data-dir") + "/meta.json", "target data dir");
        const std::string target_dir = args.at("--target-data-dir");
        struct stat target_dir_stat {};
        if (::lstat(target_dir.c_str(), &target_dir_stat) != 0 ||
            !S_ISDIR(target_dir_stat.st_mode) || S_ISLNK(target_dir_stat.st_mode) ||
            (target_dir_stat.st_mode & 0777) != 0700)
            fail("target data dir must be a real mode-0700 directory");

        const auto source_bytes = read_secure(args.at("--source-checkpoint"), 64 * 1024 * 1024).bytes;
        const auto source_meta_bytes = read_secure(args.at("--source-meta"), 4 * 1024 * 1024).bytes;
        const auto source_vocab_bytes = read_secure(args.at("--source-vocab"), 16 * 1024 * 1024).bytes;
        const auto target_meta_bytes = read_secure(target_dir + "/meta.json", 4 * 1024 * 1024).bytes;
        const auto target_vocab_bytes = read_secure(target_dir + "/vocab.json", 16 * 1024 * 1024).bytes;

        const std::string source_sha = option_roles_detail::sha256_hex(source_bytes);
        const std::string source_meta_sha = option_roles_detail::sha256_hex(source_meta_bytes);
        const std::string target_meta_sha = option_roles_detail::sha256_hex(target_meta_bytes);
        if (source_sha != args.at("--expected-source-checkpoint-sha256")) fail("source checkpoint SHA pin mismatch");
        if (source_meta_sha != args.at("--expected-source-meta-sha256")) fail("source meta SHA pin mismatch");
        if (target_meta_sha != args.at("--expected-target-meta-sha256")) fail("target meta SHA pin mismatch");

        const auto source_vocab = rawlm_decision_adapter::parse_vocab_bytes(source_vocab_bytes);
        const auto target_vocab = rawlm_decision_adapter::parse_vocab_bytes(target_vocab_bytes);
        if (source_vocab.sha256 != args.at("--expected-source-vocab-sha256")) fail("source vocab SHA pin mismatch");
        if (target_vocab.sha256 != args.at("--expected-target-vocab-sha256")) fail("target vocab SHA pin mismatch");

        // load_meta is the production decision meta+role validator. Re-read both
        // files below to ensure the bytes validated here are the bytes it used.
        const MetaInfo meta = load_meta(target_dir);
        const auto target_meta_after = read_secure(target_dir + "/meta.json", 4 * 1024 * 1024).bytes;
        const auto target_vocab_after = read_secure(target_dir + "/vocab.json", 16 * 1024 * 1024).bytes;
        if (target_meta_after != target_meta_bytes || target_vocab_after != target_vocab_bytes)
            fail("target meta/vocab changed during production validation");
        if (meta.vocab_sha256 != target_vocab.sha256) fail("production target vocab identity mismatch");

        ModelConfig target_config = model_config_from_meta(meta);
        target_config.d_model = 128;
        target_config.n_heads = 4;
        target_config.n_layers = 4;
        target_config.d_ff = 512;
        if (target_config.vocab_size != 16384 || target_config.max_seq_len != 1024 ||
            target_config.k_max != 8 || target_config.pad_id != 0 ||
            target_config.sep_id != 3 || target_config.decide_id != 4 || meta.cls_id != 2)
            fail("target decision shape/special-ID contract mismatch");
        if (target_config.option_roles.role_image_sha256 != args.at("--expected-target-role-image-sha256"))
            fail("target role-image SHA pin mismatch");
        const uint64_t target_num_params = param_init::compute_layout(target_config).num_params;
        if (target_num_params != 3017856) fail("target parameter count is not 3017856");
        const auto target_ctx = checkpoint_context_from_config(target_config, target_num_params);
        if (option_roles_detail::checkpoint_identity_sha256(target_ctx) !=
            args.at("--expected-target-identity-sha256"))
            fail("target checkpoint identity pin mismatch");

        RawConfig expected_source;
        expected_source.vocab_size = 16374; expected_source.d_model = 128;
        expected_source.n_heads = 4; expected_source.n_layers = 4; expected_source.d_ff = 512;
        expected_source.max_seq_len = 1024; expected_source.pad_id = 0; expected_source.unk_id = 1;
        expected_source.bos_id = 2; expected_source.eos_id = 3; expected_source.rejected_decide_id = 4;
        expected_source.seed = 44; expected_source.step = 32768;
        SourceMeta expected_meta;
        expected_meta.schema = "pod-oov-stage1-rawlm-pack-v1";
        expected_meta.model_interface = "MODEL_INTERFACE_RAWLM_V1";
        expected_meta.data_class = "pmc-derived";
        expected_meta.apply_rule = "arm2-greedy-longest-match-v1";
        expected_meta.identity_class = "accepted-candidate";
        expected_meta.vocab_sha256 = args.at("--expected-source-vocab-sha256");
        expected_meta.vocab_size = 16374; expected_meta.max_seq_len = 1024;
        expected_meta.payload_capacity = 1022; expected_meta.pad_id = 0; expected_meta.unk_id = 1;
        expected_meta.bos_id = 2; expected_meta.eos_id = 3; expected_meta.rejected_decide_id = 4;

        AdaptOptions options;
        options.source_config = expected_source;
        options.source_meta = expected_meta;
        options.source_checkpoint_sha256 = args.at("--expected-source-checkpoint-sha256");
        options.source_meta_sha256 = args.at("--expected-source-meta-sha256");
        options.source_vocab_sha256 = args.at("--expected-source-vocab-sha256");
        options.target_config = target_config;
        options.target_num_params = target_num_params;
        options.init_seed = 42;
        options.target_vocab_sha256 = args.at("--expected-target-vocab-sha256");
        options.target_role_image_sha256 = args.at("--expected-target-role-image-sha256");
        options.target_checkpoint_identity_sha256 = args.at("--expected-target-identity-sha256");
        const auto result = rawlm_decision_adapter::adapt(
            source_bytes, source_meta_bytes, source_vocab, target_vocab, options);
        const uint64_t source_num_params = rawlm_decision_adapter::compute_raw_layout(expected_source).num_params;
        if (source_num_params != 5241472 || result.bytes.size() != 12071516 ||
            result.copied_embedding_rows != 7443 || result.fresh_embedding_rows != 8941 ||
            result.unused_source_embedding_rows != 8931)
            fail("reviewed real-artifact size or embedding accounting mismatch");

        created.push_back(write_secure(args.at("--output"), result.bytes));
        const std::string report = make_report(args, expected_source, expected_meta, target_config,
                                               source_num_params, target_num_params, target_meta_sha, result);
        created.push_back(write_secure(args.at("--report"),
            std::vector<uint8_t>(report.begin(), report.end())));

        // Prove all five inputs remained byte-identical after creating outputs.
        if (read_secure(args.at("--source-checkpoint"), 64 * 1024 * 1024).bytes != source_bytes ||
            read_secure(args.at("--source-meta"), 4 * 1024 * 1024).bytes != source_meta_bytes ||
            read_secure(args.at("--source-vocab"), 16 * 1024 * 1024).bytes != source_vocab_bytes ||
            read_secure(target_dir + "/meta.json", 4 * 1024 * 1024).bytes != target_meta_bytes ||
            read_secure(target_dir + "/vocab.json", 16 * 1024 * 1024).bytes != target_vocab_bytes)
            fail("an input artifact changed during adaptation");

        const std::string report_sha = option_roles_detail::sha256_hex(
            std::vector<uint8_t>(report.begin(), report.end()));
        std::cout << "RAWLM_DECISION_ADAPTER_PASS output_sha256=" << result.output_sha256
                  << " report_sha256=" << report_sha
                  << " target_identity=" << result.target_identity
                  << " copied_rows=" << result.copied_embedding_rows
                  << " fresh_rows=" << result.fresh_embedding_rows
                  << " unused_source_rows=" << result.unused_source_embedding_rows
                  << " copied_floats=" << result.copied_floats
                  << " fresh_floats=" << result.fresh_floats
                  << " unused_source_floats=" << result.unused_source_floats << "\n";
        for (auto& file : created) file.active = false;  // Successful outputs are intentional.
        return 0;
    } catch (const std::exception& e) {
        for (auto it = created.rbegin(); it != created.rend(); ++it) remove_created(*it);
        std::cerr << e.what() << "\n";
        return 1;
    }
}
