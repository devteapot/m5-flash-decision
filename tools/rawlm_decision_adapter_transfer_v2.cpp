// Fail-closed host CLI for the mission-pinned Raw-LM -> decision V2 transfer.
// The reviewed mapping is reused with explicit layout-bound V2 output.
// Build: g++ -std=c++17 -O2 -Wall -Wextra -Werror -I . tools/rawlm_decision_adapter_transfer_v2.cpp -o rawlm_decision_adapter_transfer_v2
#include "tools/rawlm_decision_adapter.h"
#include "tools/rawlm_decision_transfer_accounting.h"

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

void require_evidence_parent(const std::string& path) {
    const std::string parent = parent_path(path);
    if (parent != "/home/carlid/dev/m5-rig/logs")
        fail("evidence parent must be the shared m5-rig logs directory: " + parent);
    struct stat st {};
    if (::lstat(parent.c_str(), &st) != 0) fail("cannot lstat evidence parent " + parent);
    if (!S_ISDIR(st.st_mode) || S_ISLNK(st.st_mode)) fail("evidence parent is not a real directory: " + parent);
    if ((st.st_mode & 0777) != 0755) fail("evidence parent mode is not 0755: " + parent);
}

struct InputBytes {
    std::vector<uint8_t> bytes;
};

InputBytes read_secure(const std::string& path, size_t max_bytes, bool shared_evidence = false) {
    require_absolute_file_path(path, "input");
    if (shared_evidence) require_evidence_parent(path);
    else require_private_parent(path);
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
        "--source-checkpoint", "--source-evidence", "--source-meta", "--source-vocab", "--target-data-dir",
        "--output", "--report", "--expected-source-name", "--expected-source-step",
        "--expected-source-global-step", "--expected-source-checkpoint-sha256",
        "--expected-source-evidence-sha256",
        "--expected-source-meta-sha256", "--expected-source-vocab-sha256",
        "--expected-target-meta-sha256", "--expected-target-vocab-sha256",
        "--expected-target-role-image-sha256", "--expected-target-layout-sha256",
        "--expected-target-identity-sha256"};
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

const char kSourceMetaSha[] = "e4ec9733b42d7fbdd6da86db1db48374e3d1bf904bc3e027766083ae92014cd5";
const char kSourceVocabSha[] = "fb4e0399e85d833d01b53d5d59fb107fedb8e49a6b1b33704929082e6557c565";
// Target vocab/role/V1-identity are shared byte-identical constants across the
// pinned Stage-2 target packs (synthetic2357 and ORDER_R1 v14-calls1-24); the
// target META identity is per-source-pin below because each preserved
// materialization was produced against its own pack meta.
const char kTargetVocabSha[] = "7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac";
const char kTargetRoleSha[] = "05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a";
const char kTargetV1Identity[] = "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874";
// Byte cap for checkpoint reads (source input and output readback). Raised from
// 64 MiB for the F1280 -> D320 bridge geometry (source 107,480,400 B, output
// 78,127,452 B), then 128 -> 256 MiB for the same-geometry D448 Stage-2 source:
// the pinned source is 187,172,688 bytes (80 + 46,793,152 * 4) and the pinned
// target output is 141,261,660 bytes (92 + 35,315,392 * 4). Both stay far below
// this cap and are additionally bound by exact SHA-256 pins, so the cap remains
// defense-in-depth only.
const size_t kMaxCheckpointBytes = 256 * 1024 * 1024;

struct SourcePin {
    const char* name;
    uint64_t step;
    uint64_t global_step;
    const char* sha256;
    const char* evidence_sha256;
    int d_model;
    int n_heads;
    int n_layers;
    int d_ff;
    const char* target_meta_sha256;
    const char* target_layout_sha256;
    const char* target_identity_sha256;
};

// Local header step and external global step are separate identities. Parameter
// counts and all mapping totals are derived from the actual payloads below;
// these pins bind only the reviewed source and target identities. The L8 entry
// is a technical transfer unlock, not a matched efficacy control. Each pin also
// binds the exact target pack meta it was materialized against: the D128/D256/L8
// pins bind the synthetic2357 pack meta their preserved artifacts were produced
// under, and the d320-f1280-best38912 and d448-best36864 pins bind the ORDER_R1
// v14-calls1-24 pack meta (1398c8c1...); the packs share byte-identical
// vocab/role images, so the vocab/role/V1-identity constants above are common
// to both.
const SourcePin kSourcePins[] = {
    {"d256-best36864", 8192, 36864,
     "df6504dfd5fc78d8236d8c94a63b77b66e9e51fd82449ef9a96712d64d1cbce9",
     "06c8044fd57db633b7373aa4abde17100dba333b85220ca14e0ff954420938d5",
     256, 8, 4, 1024,
     "452c5878bc322525c8b2f5a3067af5fa0ea6336f9178a900317447459a1dced1",
     "9bb4e46913aff7e09b95a1c8f01bf39765079812405ec0c69135876d251733fa",
     "45219d24ce885299a3b7081e2e441832880925c5b5b93726b3e1ca9105fa6cfa"},
    {"d256-l8-best32768", 4096, 36864,
     "196d795e36dc22e188a39d499d67c524fc537294f7ee76f85cd72daf4d6fc98b",
     "063e0f234ac74f241ad290faac01555e97ccae1502d35aa01ba560170ca14f86",
     256, 8, 8, 341,
     "452c5878bc322525c8b2f5a3067af5fa0ea6336f9178a900317447459a1dced1",
     "9d4864bde686bfa73de2233aa6fc70aa95eea2a2937492300bc7f85f3342aa4c",
     "4880e9aa0969c3388cfd53890e21ef3775afb82c9f3f87829e99090a533c2546"},
    {"d128-best141312", 10240, 141312,
     "1a185d572cf33cad6713ff4a5a90887b2b91215f6fb4f797fbe2036d3b7fb47f",
     "fb6a196be0d2f762c67a4ba9634edb8715fbc95c5636d5acb994f738f15f0623",
     128, 4, 4, 512,
     "452c5878bc322525c8b2f5a3067af5fa0ea6336f9178a900317447459a1dced1",
     "d1a7250e4fcae2913c24a2fd2e600509eaf882c80e10edf7f9b2d165ae82f504",
     "559c9c36ca1658a41cf16c27959a00c89f7188769844dbe62cb29ebf83d6c1d4"},
    {"d128-step36864", 36864, 36864,
     "3ad607cad9e25acc15c4c6aec1b4b9c13dca2486484b5abb18e46545c77b0a27",
     "6baec54bb7f68419a8e9baea70b42aa959004880f6eee82ef238650348816f2d",
     128, 4, 4, 512,
     "452c5878bc322525c8b2f5a3067af5fa0ea6336f9178a900317447459a1dced1",
     "d1a7250e4fcae2913c24a2fd2e600509eaf882c80e10edf7f9b2d165ae82f504",
     "559c9c36ca1658a41cf16c27959a00c89f7188769844dbe62cb29ebf83d6c1d4"},
    // F1280 -> D320 Stage-2 bridge init. Source is the job-1543163b best
    // (header local step 2048, provenance global step 38912, val_lm_nll
    // 4.339271455); the artifact directory name "best36864" reflects the run
    // profile (continuation from global 36864), not the best step -- wire by
    // SHA/provenance, never directory name. Target is the Stage-1 shape
    // D320/H10/L10/F1280 on the ORDER_R1 v14-calls1-24 pack (V16384, k_max 8);
    // layout/identity confirmed by CPU dump before pinning (19,531,840 target
    // params). Technical transfer unlock only: transfer efficacy is UNPROVEN
    // and no promotion claim is made.
    {"d320-f1280-best38912", 2048, 38912,
     "22c5d209cc74998ad547c3da328fdaa1666cf686fcb91931ad8db2523d5084d5",
     "3d16f9f6ddb4f1b3b8a751158e312c9fa5c8004a2716dbb1329c50b3d9310f28",
     320, 10, 10, 1280,
     "1398c8c115c970778c89e90c5dbc81f9a5dd9b5155cd33c4f30690598a58a076",
     "1c4fd456e959caebe34b7152cd554cec0d178692f9a62a81f9effeead711f043",
     "18e48d4949653bebfce6c77cae7d7af219fa4295922231c6bfe3087da4a8fee0"},
    // D448 same-geometry Stage-2 init. Source is the job-0f7eaa65 best from the
    // from-scratch run profile scale-d448-h14-l10-f1792-cos40960 (header local
    // step equals global step 36864, val_lm_nll 4.249984315; wire by SHA and
    // provenance, never directory name). Target is the SAME geometry
    // D448/H14/L10/F1792 on the ORDER_R1 v14-calls1-24 pack (V16384, k_max 8) --
    // the approved non-OD Stage-2 pack used by pair arm C; no geometry mapping
    // or cross-geometry init. Layout/identity confirmed before pinning by the
    // production CPU dump and an independent Python reimplementation, which
    // agree exactly (35,315,392 target params, 141,261,660 output bytes).
    // Technical transfer unlock only: transfer efficacy is UNPROVEN and no
    // promotion claim is made.
    {"d448-best36864", 36864, 36864,
     "5ad8ae3933dac3e381dc884c254e8cc330a8c9a0601acdeb479ccf273a7b9f4e",
     "f2343db1e6b2fd37f6481aa87e2bac9a0b3e6d4d65dab3154a11859cb77d4700",
     448, 14, 10, 1792,
     "1398c8c115c970778c89e90c5dbc81f9a5dd9b5155cd33c4f30690598a58a076",
     "8fee689a18b0651e8a3785ec817e98c7faf8dc9127da75ee9c3c16959ab3aa23",
     "0beebd692f6431b439db72c86564a27d8688ed541b475702362eaeee2af2d036"},
};

uint64_t parse_source_step(const std::string& text) {
    if (text.empty()) fail("expected source step is empty");
    uint64_t value = 0;
    for (char c : text) {
        if (c < '0' || c > '9') fail("expected source step is not unsigned decimal");
        const unsigned digit = static_cast<unsigned>(c - '0');
        if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10)
            fail("expected source step overflows uint64");
        value = value * 10 + digit;
    }
    return value;
}

const SourcePin& source_pin_for(const std::string& name) {
    for (const auto& pin : kSourcePins) if (name == pin.name) return pin;
    fail("unlisted expected source name");
}

void require_exact_pin(const std::string& actual, const std::string& expected,
                       const std::string& name) {
    if (actual != expected) fail("unlisted or mismatched " + name + " SHA-256 pin");
}

void require_absent_output(const std::string& path) {
    require_absolute_file_path(path, "output");
    require_private_parent(path);
    struct stat existing {};
    if (::lstat(path.c_str(), &existing) == 0) fail("output already exists: " + path);
    if (errno != ENOENT) fail("cannot inspect output path: " + path);
}

std::string make_report(const std::map<std::string, std::string>& args,
                        const SourcePin& source_pin,
                        const RawConfig& source_config, const SourceMeta& source_meta,
                        const ModelConfig& target_config, uint64_t source_num_params,
                        uint64_t target_num_params, const std::string& target_meta_sha256,
                        uint64_t shared_token_strings,
                        const rawlm_decision_adapter::AdaptResult& result) {
    std::ostringstream o;
    o << "{\n\"schema\":\"pod-arch-d256-stage2-adapter-report-v2\",\n";
    o << "\"adapter_version\":\"reviewed-mapping-v1-transfer-v2\",\n";
    o << "\"source\":{\"name\":" << json_quote(source_pin.name)
      << ",\"global_step\":" << source_pin.global_step
      << ",\"evidence_sha256\":" << json_quote(source_pin.evidence_sha256)
      << ",\"checkpoint_path\":" << json_quote(args.at("--source-checkpoint"))
      << ",\"checkpoint_sha256\":" << json_quote(result.source_sha256)
      << ",\"meta_path\":" << json_quote(args.at("--source-meta"))
      << ",\"meta_sha256\":" << json_quote(kSourceMetaSha)
      << ",\"vocab_path\":" << json_quote(args.at("--source-vocab"))
      << ",\"vocab_sha256\":" << json_quote(kSourceVocabSha)
      << ",\"config\":" << raw_config_json(source_config)
      << ",\"num_params\":" << source_num_params << ",\"meta_identity\":{"
      << "\"schema\":" << json_quote(source_meta.schema)
      << ",\"model_interface\":" << json_quote(source_meta.model_interface)
      << ",\"data_class\":" << json_quote(source_meta.data_class)
      << ",\"apply_rule\":" << json_quote(source_meta.apply_rule)
      << ",\"identity_class\":" << json_quote(source_meta.identity_class) << "}},\n";
    o << "\"target\":{\"data_dir\":" << json_quote(args.at("--target-data-dir"))
      << ",\"meta_sha256\":" << json_quote(target_meta_sha256)
      << ",\"vocab_sha256\":" << json_quote(kTargetVocabSha)
      << ",\"role_image_sha256\":" << json_quote(kTargetRoleSha)
      << ",\"identity_version\":2"
      << ",\"layout_sha256\":" << json_quote(result.target_layout_sha256)
      << ",\"checkpoint_identity_sha256\":" << json_quote(result.target_identity)
      << ",\"vocab_size\":" << target_config.vocab_size << ",\"d_model\":" << target_config.d_model
      << ",\"n_heads\":" << target_config.n_heads << ",\"n_layers\":" << target_config.n_layers
      << ",\"d_ff\":" << target_config.d_ff << ",\"max_seq_len\":" << target_config.max_seq_len
      << ",\"k_max\":" << target_config.k_max << ",\"pad_id\":" << target_config.pad_id
      << ",\"unk_id\":1,\"cls_id\":2,\"sep_id\":" << target_config.sep_id
      << ",\"decide_id\":" << target_config.decide_id
      << ",\"num_params\":" << target_num_params << ",\"init_seed\":42"
      << ",\"optimizer_state\":\"fresh_adamw_checkpoint_contains_parameters_only\"},\n";
    o << "\"output\":{\"path\":" << json_quote(args.at("--output"))
      << ",\"sha256\":" << json_quote(result.output_sha256)
      << ",\"bytes\":" << result.bytes.size() << ",\"payload_bytes\":"
      << target_num_params * sizeof(float) << ",\"mode\":\"0600\"},\n";
    o << "\"accounting\":{\"shared_token_strings\":" << shared_token_strings
      << ",\"copied_floats\":" << result.copied_floats
      << ",\"fresh_floats\":" << result.fresh_floats
      << ",\"unused_source_floats\":" << result.unused_source_floats
      << ",\"copied_embedding_rows\":" << result.copied_embedding_rows
      << ",\"fresh_embedding_rows\":" << result.fresh_embedding_rows
      << ",\"unused_source_embedding_rows\":" << result.unused_source_embedding_rows
      << ",\"target_embedding_rows\":" << result.embedding_rows.size()
      << ",\"block_records\":" << result.blocks.size()
      << ",\"alias_records\":" << result.aliases.size() << "},\n";
    o << "\"embedding_map_sha256\":" << json_quote(result.embedding_map_sha256) << ",\n";
    // Numeric interface aliases only: no vocab token strings or per-row map arrays.
    o << "\"aliases\":[";
    for (size_t i = 0; i < result.aliases.size(); i++) {
        const auto& a = result.aliases[i];
        if (i) o << ",";
        o << "{\"id\":" << a.id << ",\"source_id\":" << a.source_id
          << ",\"target_id\":" << a.target_id
          << ",\"action\":" << json_quote(a.action) << "}";
    }
    o << "],\n\"blocks\":[";
    for (size_t i = 0; i < result.blocks.size(); i++) {
        const auto& b = result.blocks[i];
        if (i) o << ",";
        o << "{\"name\":" << json_quote(b.name) << ",\"action\":" << json_quote(b.action)
          << ",\"source_offset\":" << b.source_offset << ",\"target_offset\":" << b.target_offset
          << ",\"floats\":" << b.floats << "}";
    }
    o << "],\n\"verification\":{\"identity_version\":2,\"v1_rejected\":true,"
      "\"wrong_layout_rejected\":true,\"source_domain_rejected\":true}\n}\n";
    return o.str();
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<CreatedFile> created;
    try {
        const auto args = parse_args(argc, argv);
        for (const auto& key : {"--source-checkpoint", "--source-evidence", "--source-meta", "--source-vocab",
                                "--output", "--report"})
            require_absolute_file_path(args.at(key), key);
        require_absolute_file_path(args.at("--target-data-dir") + "/meta.json", "target data dir");
        const std::string target_dir = args.at("--target-data-dir");
        struct stat target_dir_stat {};
        if (::lstat(target_dir.c_str(), &target_dir_stat) != 0 ||
            !S_ISDIR(target_dir_stat.st_mode) || S_ISLNK(target_dir_stat.st_mode) ||
            (target_dir_stat.st_mode & 0777) != 0700)
            fail("target data dir must be a real mode-0700 directory");

        const SourcePin& source_pin = source_pin_for(args.at("--expected-source-name"));
        const uint64_t expected_step = parse_source_step(args.at("--expected-source-step"));
        const uint64_t expected_global_step =
            parse_source_step(args.at("--expected-source-global-step"));
        if (expected_step != source_pin.step) fail("source local step mismatch");
        if (expected_global_step != source_pin.global_step) fail("source global step mismatch");
        require_exact_pin(args.at("--expected-source-checkpoint-sha256"), source_pin.sha256,
                          "source checkpoint identity");
        require_exact_pin(args.at("--expected-source-evidence-sha256"), source_pin.evidence_sha256,
                          "source evidence");
        require_exact_pin(args.at("--expected-source-meta-sha256"), kSourceMetaSha, "source meta");
        require_exact_pin(args.at("--expected-source-vocab-sha256"), kSourceVocabSha, "source vocab");
        require_exact_pin(args.at("--expected-target-meta-sha256"), source_pin.target_meta_sha256,
                          "target meta");
        require_exact_pin(args.at("--expected-target-vocab-sha256"), kTargetVocabSha, "target vocab");
        require_exact_pin(args.at("--expected-target-role-image-sha256"), kTargetRoleSha, "target role");
        require_exact_pin(args.at("--expected-target-layout-sha256"), source_pin.target_layout_sha256,
                          "target layout");
        require_exact_pin(args.at("--expected-target-identity-sha256"), source_pin.target_identity_sha256,
                          "target V2 identity");

        require_absent_output(args.at("--output"));
        require_absent_output(args.at("--report"));

        const auto source_bytes = read_secure(args.at("--source-checkpoint"), kMaxCheckpointBytes).bytes;
        const auto source_evidence_bytes = read_secure(args.at("--source-evidence"), 4 * 1024 * 1024, true).bytes;
        const auto source_meta_bytes = read_secure(args.at("--source-meta"), 4 * 1024 * 1024).bytes;
        const auto source_vocab_bytes = read_secure(args.at("--source-vocab"), 16 * 1024 * 1024).bytes;
        const auto target_meta_bytes = read_secure(target_dir + "/meta.json", 4 * 1024 * 1024).bytes;
        const auto target_vocab_bytes = read_secure(target_dir + "/vocab.json", 16 * 1024 * 1024).bytes;

        const std::string source_sha = option_roles_detail::sha256_hex(source_bytes);
        const std::string source_evidence_sha = option_roles_detail::sha256_hex(source_evidence_bytes);
        require_exact_pin(source_evidence_sha, source_pin.evidence_sha256, "actual source evidence");
        const std::string source_meta_sha = option_roles_detail::sha256_hex(source_meta_bytes);
        const std::string target_meta_sha = option_roles_detail::sha256_hex(target_meta_bytes);
        require_exact_pin(source_sha, source_pin.sha256, "actual source checkpoint");
        require_exact_pin(source_meta_sha, kSourceMetaSha, "actual source meta");
        require_exact_pin(target_meta_sha, source_pin.target_meta_sha256, "actual target meta");

        const auto source_vocab = rawlm_decision_adapter::parse_vocab_bytes(source_vocab_bytes);
        const auto target_vocab = rawlm_decision_adapter::parse_vocab_bytes(target_vocab_bytes);
        require_exact_pin(source_vocab.sha256, kSourceVocabSha, "actual source vocab");
        require_exact_pin(target_vocab.sha256, kTargetVocabSha, "actual target vocab");
        if (source_vocab.by_id.size() != source_vocab.tokens.size() ||
            target_vocab.by_id.size() != target_vocab.tokens.size())
            fail("source/target vocab ID coverage mismatch");
        uint64_t shared_token_strings = 0;
        for (const auto& item : source_vocab.tokens)
            if (target_vocab.tokens.count(item.first)) shared_token_strings++;

        const JsonValue target_meta_json = parse_json(
            std::string(target_meta_bytes.begin(), target_meta_bytes.end()));
        option_roles_detail::validate_unique_keys(target_meta_json);
        if (rawlm_decision_adapter::json_string(target_meta_json, "checkpoint_identity_sha256") !=
            kTargetV1Identity)
            fail("target meta V1 identity cross-check mismatch");

        const MetaInfo meta = load_meta(target_dir);
        const auto target_meta_after = read_secure(target_dir + "/meta.json", 4 * 1024 * 1024).bytes;
        const auto target_vocab_after = read_secure(target_dir + "/vocab.json", 16 * 1024 * 1024).bytes;
        if (target_meta_after != target_meta_bytes || target_vocab_after != target_vocab_bytes)
            fail("target meta/vocab changed during production validation");
        if (meta.vocab_sha256 != target_vocab.sha256) fail("production target vocab identity mismatch");

        ModelConfig target_config = model_config_from_meta(meta);
        target_config.d_model = source_pin.d_model;
        target_config.n_heads = source_pin.n_heads;
        target_config.n_kv_heads = 0;
        target_config.native_tc_attn = 0;
        target_config.native_bwd_splitk = 0;
        target_config.n_layers = source_pin.n_layers;
        target_config.d_ff = source_pin.d_ff;
        target_config.compute_dtype = ComputeDtype::FP32;
        target_config.a1_pool = 1;
        if (target_config.vocab_size != static_cast<int>(target_vocab.tokens.size()) ||
            target_config.max_seq_len != 1024 ||
            target_config.k_max != 8 || target_config.pad_id != 0 || meta.unk_id != 1 ||
            meta.cls_id != 2 || target_config.sep_id != 3 || target_config.decide_id != 4)
            fail("unlisted target decision shape/special-ID contract");
        require_exact_pin(target_config.option_roles.role_image_sha256, kTargetRoleSha,
                          "production target role");
        const auto target_layout = param_init::compute_layout(target_config);
        const uint64_t target_num_params = static_cast<uint64_t>(target_layout.num_params);
        const std::string target_layout_sha = param_init::layout_sha256(target_layout);
        require_exact_pin(target_layout_sha, source_pin.target_layout_sha256,
                          "production target layout");
        const auto target_ctx = param_init::checkpoint_context_from_layout(target_config, target_layout);
        require_exact_pin(option_roles_detail::checkpoint_identity_sha256(target_ctx),
                          source_pin.target_identity_sha256, "production target V2 identity");

        RawConfig expected_source;
        expected_source.vocab_size = static_cast<int>(source_vocab.tokens.size());
        expected_source.d_model = source_pin.d_model;
        expected_source.n_heads = source_pin.n_heads;
        expected_source.n_layers = source_pin.n_layers;
        expected_source.d_ff = source_pin.d_ff;
        expected_source.max_seq_len = 1024;
        expected_source.pad_id = 0;
        expected_source.unk_id = 1;
        expected_source.bos_id = 2;
        expected_source.eos_id = 3;
        expected_source.rejected_decide_id = 4;
        expected_source.seed = 44;
        expected_source.step = source_pin.step;
        SourceMeta expected_meta;
        expected_meta.schema = "pod-oov-stage1-rawlm-pack-v1";
        expected_meta.model_interface = "MODEL_INTERFACE_RAWLM_V1";
        expected_meta.data_class = "pmc-derived";
        expected_meta.apply_rule = "arm2-greedy-longest-match-v1";
        expected_meta.identity_class = "accepted-candidate";
        expected_meta.vocab_sha256 = kSourceVocabSha;
        expected_meta.vocab_size = expected_source.vocab_size;
        expected_meta.max_seq_len = expected_source.max_seq_len;
        expected_meta.payload_capacity = expected_source.max_seq_len - 2;
        expected_meta.pad_id = expected_source.pad_id;
        expected_meta.unk_id = expected_source.unk_id;
        expected_meta.bos_id = expected_source.bos_id;
        expected_meta.eos_id = expected_source.eos_id;
        expected_meta.rejected_decide_id = expected_source.rejected_decide_id;

        AdaptOptions options;
        options.source_config = expected_source;
        options.source_meta = expected_meta;
        options.source_checkpoint_sha256 = source_pin.sha256;
        options.source_meta_sha256 = kSourceMetaSha;
        options.source_vocab_sha256 = kSourceVocabSha;
        options.target_config = target_config;
        options.target_num_params = target_num_params;
        options.init_seed = 42;
        options.target_vocab_sha256 = kTargetVocabSha;
        options.target_role_image_sha256 = kTargetRoleSha;
        options.target_checkpoint_identity_sha256 = source_pin.target_identity_sha256;
        options.emit_v2 = true;
        options.target_layout_sha256 = target_layout_sha;
        const auto result = rawlm_decision_adapter::adapt(
            source_bytes, source_meta_bytes, source_vocab, target_vocab, options);
        const uint64_t source_num_params =
            rawlm_decision_adapter::compute_raw_layout(expected_source).num_params;
        const auto derived = rawlm_decision_transfer_accounting::derive(
            expected_source, target_config, source_vocab, target_vocab);
        rawlm_decision_transfer_accounting::require_match(derived, result);
        if (source_num_params != derived.source_num_params ||
            target_num_params != derived.target_num_params ||
            shared_token_strings != derived.shared_token_strings ||
            result.target_params.size() != target_num_params ||
            result.bytes.size() != 92 + target_num_params * sizeof(float) ||
            result.target_layout_sha256 != target_layout_sha ||
            result.target_identity != source_pin.target_identity_sha256 ||
            !std::equal(option_roles_detail::kCheckpointMagicV2.begin(),
                        option_roles_detail::kCheckpointMagicV2.end(), result.bytes.begin()))
            fail("transfer real-artifact size, identity, or derived accounting mismatch");

        const auto v1_ctx = checkpoint_context_from_config(target_config, target_num_params);
        require_exact_pin(option_roles_detail::checkpoint_identity_sha256(v1_ctx),
                          kTargetV1Identity, "production target V1 identity");
        bool v1_rejected = false;
        try {
            (void)option_roles_detail::decode_checkpoint(result.bytes, v1_ctx);
        } catch (const std::exception&) {
            v1_rejected = true;
        }
        if (!v1_rejected) fail("V2 output decoded under the colliding V1 identity");

        size_t cross_layout_rejections = 0;
        for (const auto& other_pin : kSourcePins) {
            if (std::string(other_pin.target_identity_sha256) == source_pin.target_identity_sha256)
                continue;
            ModelConfig wrong_config = target_config;
            wrong_config.d_model = other_pin.d_model;
            wrong_config.n_heads = other_pin.n_heads;
            wrong_config.n_layers = other_pin.n_layers;
            wrong_config.d_ff = other_pin.d_ff;
            const auto wrong_layout = param_init::compute_layout(wrong_config);
            const auto wrong_ctx = param_init::checkpoint_context_from_layout(wrong_config, wrong_layout);
            require_exact_pin(param_init::layout_sha256(wrong_layout),
                              other_pin.target_layout_sha256, "cross-load layout");
            require_exact_pin(option_roles_detail::checkpoint_identity_sha256(wrong_ctx),
                              other_pin.target_identity_sha256, "cross-load identity");
            bool rejected = false;
            try {
                (void)option_roles_detail::decode_checkpoint(result.bytes, wrong_ctx);
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected) fail("alternate pinned layout accepted the V2 output: " +
                                std::string(other_pin.name));
            cross_layout_rejections++;
        }
        if (cross_layout_rejections == 0) fail("no distinct cross-load negative was exercised");

        const std::string report = make_report(args, source_pin, expected_source, expected_meta,
                                               target_config, source_num_params, target_num_params,
                                               target_meta_sha, shared_token_strings, result);
        const std::vector<uint8_t> report_bytes(report.begin(), report.end());
        created.push_back(write_secure(args.at("--output"), result.bytes));
        created.push_back(write_secure(args.at("--report"), report_bytes));

        if (read_secure(args.at("--source-checkpoint"), kMaxCheckpointBytes).bytes != source_bytes ||
            read_secure(args.at("--source-evidence"), 4 * 1024 * 1024, true).bytes != source_evidence_bytes ||
            read_secure(args.at("--source-meta"), 4 * 1024 * 1024).bytes != source_meta_bytes ||
            read_secure(args.at("--source-vocab"), 16 * 1024 * 1024).bytes != source_vocab_bytes ||
            read_secure(target_dir + "/meta.json", 4 * 1024 * 1024).bytes != target_meta_bytes ||
            read_secure(target_dir + "/vocab.json", 16 * 1024 * 1024).bytes != target_vocab_bytes)
            fail("an input artifact changed during adaptation");
        const auto output_readback = read_secure(args.at("--output"), kMaxCheckpointBytes).bytes;
        if (output_readback != result.bytes ||
            read_secure(args.at("--report"), 16 * 1024 * 1024).bytes != report_bytes)
            fail("created output/report changed before completion");
        const auto decoded = option_roles_detail::decode_checkpoint(output_readback, target_ctx);
        if (decoded.size != target_num_params * sizeof(float) ||
            std::memcmp(decoded.data, result.target_params.data(), decoded.size) != 0)
            fail("V2 output readback payload mismatch");

        const std::string report_sha = option_roles_detail::sha256_hex(report_bytes);
        std::cout << "RAWLM_DECISION_ADAPTER_TRANSFER_V2_PASS name=" << source_pin.name
                  << " local_step=" << source_pin.step
                  << " global_step=" << source_pin.global_step
                  << " output_sha256=" << result.output_sha256
                  << " report_sha256=" << report_sha
                  << " layout_sha256=" << target_layout_sha
                  << " target_identity=" << result.target_identity
                  << " num_params=" << target_num_params
                  << " shared_strings=" << shared_token_strings
                  << " copied_rows=" << result.copied_embedding_rows
                  << " fresh_rows=" << result.fresh_embedding_rows
                  << " unused_source_rows=" << result.unused_source_embedding_rows
                  << " blocks=" << result.blocks.size()
                  << " copied_floats=" << result.copied_floats
                  << " fresh_floats=" << result.fresh_floats
                  << " unused_source_floats=" << result.unused_source_floats
                  << " v1_rejected=true wrong_layout_rejected=true\n";
        for (auto& file : created) file.active = false;
        return 0;
    } catch (const std::exception& e) {
        for (auto it = created.rbegin(); it != created.rend(); ++it) remove_created(*it);
        std::cerr << "rawlm_decision_adapter_transfer_v2: " << e.what() << "\n";
        return 1;
    }
}
