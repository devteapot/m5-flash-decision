// CPU-only seed-42 reference dump for independent transfer verification.
#include "src/model.h"
#include "src/param_init.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

void write_new_secure(const std::string& path, const std::vector<uint8_t>& bytes) {
    const size_t slash = path.find_last_of('/');
    const std::string parent = slash == std::string::npos ? "." : path.substr(0, slash);
    struct stat parent_info {};
    if (lstat(parent.c_str(), &parent_info) != 0 || !S_ISDIR(parent_info.st_mode) ||
        (parent_info.st_mode & 0777) != 0700)
        throw std::runtime_error("output parent is not mode 0700");
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) throw std::runtime_error("output already exists or cannot be created");
    bool fd_open = true;
    size_t offset = 0;
    try {
        while (offset < bytes.size()) {
            const ssize_t count = write(fd, bytes.data() + offset, bytes.size() - offset);
            if (count > 0) offset += static_cast<size_t>(count);
            else if (count < 0 && errno == EINTR) continue;
            else throw std::runtime_error("short output write");
        }
        const int close_result = close(fd);
        fd_open = false;
        if (close_result != 0) throw std::runtime_error("output close failed");
        struct stat info {};
        if (lstat(path.c_str(), &info) != 0 || !S_ISREG(info.st_mode) ||
            (info.st_mode & 0777) != 0600 || static_cast<size_t>(info.st_size) != bytes.size())
            throw std::runtime_error("output mode/size mismatch");
    } catch (...) {
        if (fd_open) close(fd);
        unlink(path.c_str());
        throw;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 7) {
        std::fprintf(stderr, "usage: %s TARGET_DATA_DIR D_MODEL N_HEADS N_LAYERS D_FF OUTPUT\n", argv[0]);
        return 2;
    }
    try {
        const MetaInfo meta = load_meta(argv[1]);
        ModelConfig cfg = model_config_from_meta(meta);
        cfg.d_model = std::stoi(argv[2]);
        cfg.n_heads = std::stoi(argv[3]);
        cfg.n_kv_heads = 0;
        cfg.native_tc_attn = 0;
        cfg.native_bwd_splitk = 0;
        cfg.n_layers = std::stoi(argv[4]);
        cfg.d_ff = std::stoi(argv[5]);
        cfg.compute_dtype = ComputeDtype::FP32;
        cfg.a1_pool = 1;
        const auto layout = param_init::compute_layout(cfg);
        std::vector<float> values;
        param_init::fill_host_params(cfg, layout, 42, values);
        if (values.size() != static_cast<size_t>(layout.num_params))
            throw std::runtime_error("parameter count mismatch");
        for (const float value : values)
            if (!std::isfinite(value)) throw std::runtime_error("nonfinite init value");
        std::vector<uint8_t> bytes(values.size() * sizeof(float));
        std::memcpy(bytes.data(), values.data(), bytes.size());
        write_new_secure(argv[6], bytes);
        const auto v2 = param_init::checkpoint_context_from_layout(cfg, layout);
        std::printf("PARAM_INIT_DUMP_PASS num_params=%d bytes=%zu layout_sha256=%s "
                    "v2_identity=%s payload_sha256=%s\n",
                    layout.num_params, bytes.size(), param_init::layout_sha256(layout).c_str(),
                    option_roles_detail::checkpoint_identity_sha256(v2).c_str(),
                    option_roles_detail::sha256_hex(bytes).c_str());
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "PARAM_INIT_DUMP_ERROR: %s\n", error.what());
        return 1;
    }
}
