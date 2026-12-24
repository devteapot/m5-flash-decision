#pragma once

#include "rawlm_common.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace rawlm {

class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    void open(const std::string& path);
    void close();
    const uint8_t* bytes() const { return static_cast<const uint8_t*>(data_); }
    size_t size() const { return size_; }
    const std::string& path() const { return path_; }
private:
    void* data_ = nullptr;
    size_t size_ = 0;
    int fd_ = -1;
    std::string path_;
};

struct Split {
    Config config;
    MappedFile tokens_file, offsets_file, lengths_file, flags_file;
    const uint16_t* tokens = nullptr;
    const uint64_t* offsets = nullptr;
    const int32_t* lengths = nullptr;
    const uint8_t* flags = nullptr;
    size_t rows = 0;
    size_t token_count = 0;
    size_t mapped_rows = 0;

    void load(const std::string& root, const std::string& prefix,
              const Config& cfg, size_t row_limit, bool validate_contents);
    Batch make_batch(size_t start, int batch_size, int seq_len,
                     bool allow_truncate, bool wrap) const;
};

struct Pack {
    Config config;
    Split train;
    Split val;

    Pack(const std::string& root, const Config& expected,
         size_t train_row_limit = 0, size_t val_row_limit = 0,
         bool validate_contents = false);
};

// Read the small amount of pack metadata needed by the native loader.  The
// accepted pack is a flat JSON object with nested split statistics; these
// helpers intentionally extract only schema/model/special-token fields.
Config read_pack_config(const std::string& root);

}  // namespace rawlm
