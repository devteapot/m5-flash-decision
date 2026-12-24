#include "rawlm_data.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <regex>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>

namespace rawlm {
namespace {

std::string slurp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw Error("cannot read " + path);
    std::ostringstream out;
    out << in.rdbuf();
    if (!in.good() && !in.eof()) throw Error("cannot read " + path);
    return out.str();
}

int json_int(const std::string& text, const std::string& key) {
    const std::regex pattern("\\\"" + key + "\\\"\\s*:\\s*(-?[0-9]+)");
    std::smatch match;
    if (!std::regex_search(text, match, pattern))
        throw Error("missing meta field " + key);
    try {
        return std::stoi(match[1].str());
    } catch (const std::exception&) {
        throw Error("invalid meta field " + key);
    }
}

std::string json_string(const std::string& text, const std::string& key) {
    const std::regex pattern("\\\"" + key + "\\\"\\s*:\\s*\\\"([^\\\"]*)\\\"");
    std::smatch match;
    if (!std::regex_search(text, match, pattern))
        throw Error("missing meta field " + key);
    return match[1].str();
}

bool json_bool(const std::string& text, const std::string& key) {
    const std::regex pattern("\\\"" + key + "\\\"\\s*:\\s*(true|false)");
    std::smatch match;
    if (!std::regex_search(text, match, pattern))
        throw Error("missing meta field " + key);
    return match[1].str() == "true";
}

void require(bool condition, const std::string& message) {
    if (!condition) throw Error(message);
}

}  // namespace

MappedFile::~MappedFile() { close(); }

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(other.data_), size_(other.size_), fd_(other.fd_),
      path_(std::move(other.path_)) {
    other.data_ = nullptr;
    other.size_ = 0;
    other.fd_ = -1;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
        data_ = other.data_;
        size_ = other.size_;
        fd_ = other.fd_;
        path_ = std::move(other.path_);
        other.data_ = nullptr;
        other.size_ = 0;
        other.fd_ = -1;
    }
    return *this;
}

void MappedFile::open(const std::string& path) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw Error("open failed: " + path + ": " + std::strerror(errno));
    struct stat st {};
    if (fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
        close();
        throw Error("invalid regular file: " + path);
    }
    size_ = size_t(st.st_size);
    data_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (data_ == MAP_FAILED) {
        data_ = nullptr;
        close();
        throw Error("mmap failed: " + path);
    }
    path_ = path;
}

void MappedFile::close() {
    if (data_ != nullptr) {
        munmap(data_, size_);
        data_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    size_ = 0;
    path_.clear();
}

Config read_pack_config(const std::string& root) {
    const std::string text = slurp(root + "/meta.json");
    require(json_string(text, "schema") == "pod-oov-stage1-rawlm-pack-v1",
            "unexpected pack schema");
    require(json_string(text, "model_interface") == MODEL_INTERFACE,
            "unexpected model interface");
    require(json_string(text, "data_class") == "pmc-derived" ||
            json_string(text, "data_class") == "synthetic-fixture",
            "unexpected data class");
    require(!json_bool(text, "output_side_special_mask"),
            "output-side special mask is not supported");
    Config cfg;
    cfg.vocab_size = json_int(text, "vocab_size");
    cfg.max_seq_len = json_int(text, "max_seq_len");
    cfg.pad_id = json_int(text, "pad_id");
    cfg.unk_id = json_int(text, "unk_id");
    cfg.bos_id = json_int(text, "bos_id");
    cfg.eos_id = json_int(text, "eos_id");
    cfg.rejected_decide_id = json_int(text, "rejected_decide_id");
    require(json_int(text, "payload_capacity") == cfg.max_seq_len - 2,
            "payload capacity mismatch");
    validate_config(cfg);
    return cfg;
}

void Split::load(const std::string& root, const std::string& prefix,
                 const Config& cfg, size_t row_limit, bool validate_contents) {
    config = cfg;
    tokens_file.open(root + "/" + prefix + "_tokens.bin");
    offsets_file.open(root + "/" + prefix + "_offsets.bin");
    lengths_file.open(root + "/" + prefix + "_lengths.bin");
    flags_file.open(root + "/" + prefix + "_flags.bin");
    require(tokens_file.size() % sizeof(uint16_t) == 0, "token byte size mismatch");
    require(offsets_file.size() % sizeof(uint64_t) == 0, "offset byte size mismatch");
    require(lengths_file.size() % sizeof(int32_t) == 0, "length byte size mismatch");
    tokens = reinterpret_cast<const uint16_t*>(tokens_file.bytes());
    offsets = reinterpret_cast<const uint64_t*>(offsets_file.bytes());
    lengths = reinterpret_cast<const int32_t*>(lengths_file.bytes());
    flags = flags_file.bytes();
    token_count = tokens_file.size() / sizeof(uint16_t);
    mapped_rows = lengths_file.size() / sizeof(int32_t);
    require(mapped_rows > 0, "empty split");
    require(flags_file.size() == mapped_rows, "flag row count mismatch");
    require(offsets_file.size() / sizeof(uint64_t) == mapped_rows + 1,
            "offset row count mismatch");
    require(offsets[0] == 0 && offsets[mapped_rows] == token_count,
            "offset/token count mismatch");
    rows = row_limit == 0 ? mapped_rows : std::min(row_limit, mapped_rows);
    require(rows > 0, "empty requested split");

    bool active = false;
    for (size_t r = 0; r < mapped_rows; ++r) {
        const uint64_t begin = offsets[r], end = offsets[r + 1];
        const int32_t n = lengths[r];
        require(end > begin && end - begin == uint64_t(n),
                "row length/offset mismatch");
        require(n >= 1 && n <= cfg.max_seq_len, "row length out of range");
        const uint8_t flag = flags[r];
        require((flag & ~FLAG_MASK) == 0, "invalid row flags");
        const bool start = (flag & FLAG_ARTICLE_START) != 0;
        const bool finish = (flag & FLAG_ARTICLE_END) != 0;
        if (validate_contents) {
            if (!active) require(start, "article start missing");
            else require(!start, "nested article start");
            const uint16_t first = tokens[begin];
            const uint16_t last = tokens[end - 1];
            require(start == (first == cfg.bos_id), "BOS flag mismatch");
            require(finish == (last == cfg.eos_id), "EOS flag mismatch");
            for (uint64_t p = begin; p < end; ++p) {
                const uint16_t token = tokens[p];
                require(token < cfg.vocab_size, "token id out of range");
                require(token != cfg.pad_id && token != cfg.rejected_decide_id,
                        "forbidden special token in row");
                const size_t j = size_t(p - begin);
                if (token == cfg.bos_id)
                    require(start && j == 0, "unexpected BOS token");
                if (token == cfg.eos_id)
                    require(finish && j == size_t(n - 1), "unexpected EOS token");
            }
            const size_t payload = size_t(n) - size_t(start) - size_t(finish);
            require(payload > 0, "empty article payload");
            if (!finish) require(payload == size_t(cfg.max_seq_len - 2),
                                 "nonfinal payload capacity mismatch");
            active = !finish;
        }
    }
    if (validate_contents) require(!active, "article end missing");
}

Batch Split::make_batch(size_t start, int batch_size, int seq_len,
                        bool allow_truncate, bool wrap) const {
    require(batch_size > 0 && seq_len > 0 && seq_len <= config.max_seq_len,
            "invalid requested batch shape");
    require(start < rows, "batch start outside split");
    Batch batch;
    batch.batch = batch_size;
    batch.seq_len = seq_len;
    batch.tokens.assign(checked_mul(size_t(batch_size), size_t(seq_len)),
                        uint16_t(config.pad_id));
    batch.lengths.assign(size_t(batch_size), 0);
    batch.flags.assign(size_t(batch_size), 0);
    for (int b = 0; b < batch_size; ++b) {
        size_t row = start + size_t(b);
        if (row >= rows) {
            if (!wrap) {
                batch.batch = b;
                batch.tokens.resize(checked_mul(size_t(b), size_t(seq_len)));
                batch.lengths.resize(size_t(b));
                batch.flags.resize(size_t(b));
                break;
            }
            row %= rows;
        }
        const uint64_t begin = offsets[row];
        const int32_t full_n = lengths[row];
        const int n = std::min(full_n, seq_len);
        if (full_n > seq_len && !allow_truncate)
            throw Error("row exceeds requested seq_len; use --allow-truncate explicitly");
        std::copy_n(tokens + begin, n, batch.tokens.begin() + size_t(b) * seq_len);
        batch.lengths[b] = n;
        uint8_t flag = flags[row];
        if (full_n > seq_len) flag &= uint8_t(~FLAG_ARTICLE_END);
        batch.flags[b] = flag;
    }
    require(batch.batch > 0, "empty batch");
    validate_batch(config, batch);
    return batch;
}

Pack::Pack(const std::string& root, const Config& expected,
           size_t train_row_limit, size_t val_row_limit, bool validate_contents) {
    config = read_pack_config(root);
    require(config.vocab_size == expected.vocab_size &&
            config.max_seq_len == expected.max_seq_len &&
            config.pad_id == expected.pad_id && config.unk_id == expected.unk_id &&
            config.bos_id == expected.bos_id && config.eos_id == expected.eos_id &&
            config.rejected_decide_id == expected.rejected_decide_id,
            "pack/config mismatch");
    // Architecture dimensions and the seed are trainer choices; the pack
    // supplies only vocabulary, sequence, and special-token identity.
    config.d_model = expected.d_model;
    config.n_heads = expected.n_heads;
    config.n_layers = expected.n_layers;
    config.d_ff = expected.d_ff;
    config.seed = expected.seed;
    config.seed_set = expected.seed_set;
    train.load(root, "train", config, train_row_limit, validate_contents);
    val.load(root, "val", config, val_row_limit, validate_contents);
}

}  // namespace rawlm
