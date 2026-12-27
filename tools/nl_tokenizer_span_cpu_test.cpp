// nl_tokenizer_span_cpu_test.cpp — hermetic CPU harness for the NL1 tokenizer
// interface (pod-nl-tokenizer Stage-0 package C). Exercises PRODUCTION code
// (src/option_roles.h via src/model.h), not re-implementations:
//
//   span   <vocab.json> <meta.json> <cases.jsonl>
//          Loads vocab+meta through production load_roles (which recomputes
//          derive_roles from the vocab and require_same-matches every meta
//          option_roles field, incl. the recomputed role_image_sha256), then
//          runs production validate_sequence_spans on each case
//          {"ids":[...],"k":N,"expect_ok":bool,"expect_error":"..."}
//          and fail-closed-compares ok flag AND error string.
//
//   derive <vocab.json> <k_max>
//          Prints the production derive_roles role_image_sha256 and
//          numeric_value_ids for cross-check against the Python mirror.
//
//   apply  <vocab.json> <tokens.jsonl>
//          Reference native apply (byte-exact port of the pinned apply API in
//          docs/nl1-tokenizer-interface.md): each input line is a JSON string
//          base token; output line is the JSON id array. Differential-tested
//          against tools/nl_tokenizer.py by tools/test_nl_tokenizer.py.
//
// Build (from repo root), mirroring tools/*_cpu_test.cpp conventions:
//   g++ -std=c++17 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined
//       -fno-omit-frame-pointer -I. tools/nl_tokenizer_span_cpu_test.cpp
//       -o /tmp/nl_tok_span_test

#include "src/model.h"

#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

void check(bool condition, const std::string& message) {
    g_checks++;
    if (!condition) throw std::runtime_error("CHECK FAILED: " + message);
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// ---------------------------------------------------------------------------
// Native apply tables (classified exactly like tools/nl_tokenizer.py load)
// ---------------------------------------------------------------------------
struct ApplyTables {
    std::map<std::string, int> end_ids;     // end-piece spelling bytes -> id
    std::map<std::string, int> mid_ids;      // "\x02"+content bytes -> id
    std::map<std::string, int> single_ids;   // 1-byte content -> id
    std::vector<int> byte_ids = std::vector<int>(256, -1);
    std::set<std::string> force_atomic;
    int unk_id = -1;
};

bool is_hex_lower(const std::string& s) {
    for (char c : s)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    return true;
}

ApplyTables build_apply_tables(const std::map<std::string, int>& vocab) {
    ApplyTables t;
    const std::string specials[] = {"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[DECIDE]"};
    const std::string fa[] = {"option", ":", "-", ".",
                              "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"};
    for (const auto& s : fa) t.force_atomic.insert(s);
    for (const auto& item : vocab) {
        const std::string& sp = item.first;
        int id = item.second;
        if (sp == "[UNK]") t.unk_id = id;
        bool is_special = false;
        for (const auto& s : specials) if (sp == s) is_special = true;
        if (is_special || t.force_atomic.count(sp)) continue;  // bare class
        if (sp.size() >= 1 && sp[0] == '\x03') {
            std::string hexs = sp.substr(1);
            if (hexs.size() != 2 || !is_hex_lower(hexs))
                throw std::runtime_error("malformed byte-entry spelling");
            int b = std::stoi(hexs, nullptr, 16);
            if (t.byte_ids[b] != -1) throw std::runtime_error("duplicate byte entry");
            t.byte_ids[b] = id;
            continue;
        }
        if (sp.size() >= 1 && sp[0] == '\x02') {
            std::string content = sp.substr(1);
            if (content.empty()) throw std::runtime_error("empty mid content");
            for (char c : content)
                if (c == '\x01' || c == '\x02' || c == '\x03')
                    throw std::runtime_error("namespace byte in mid content");
            if (content.size() == 1) {
                if (t.single_ids.count(content))
                    throw std::runtime_error("duplicate single-char entry");
                t.single_ids[content] = id;
            } else {
                for (char c : content)
                    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z')))
                        throw std::runtime_error("mid content not pure [a-z0-9]");
                t.mid_ids[sp] = id;
            }
            continue;
        }
        if (sp.size() >= 1 && sp[sp.size() - 1] == '\x01') {
            std::string content = sp.substr(0, sp.size() - 1);
            if (content.empty()) throw std::runtime_error("empty end content");
            for (char c : content)
                if (c == '\x01' || c == '\x02' || c == '\x03')
                    throw std::runtime_error("namespace byte in end content");
            t.end_ids[sp] = id;
            continue;
        }
        throw std::runtime_error("unclassifiable bare spelling: " + sp);
    }
    for (int b = 0; b < 256; b++)
        if (t.byte_ids[b] < 0) throw std::runtime_error("missing byte entry");
    if (t.unk_id < 0) throw std::runtime_error("missing [UNK]");
    return t;
}

// Minimal fail-closed UTF-8 decoder: splits into code-point byte strings.
std::vector<std::string> split_codepoints(const std::string& bytes) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < bytes.size()) {
        unsigned char c = (unsigned char)bytes[i];
        size_t len = 0;
        if (c < 0x80) len = 1;
        else if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        else throw std::runtime_error("invalid UTF-8 lead byte");
        if (i + len > bytes.size()) throw std::runtime_error("truncated UTF-8");
        for (size_t j = 1; j < len; j++)
            if (((unsigned char)bytes[i + j] & 0xC0) != 0x80)
                throw std::runtime_error("invalid UTF-8 continuation");
        // overlong / surrogate / out-of-range reject
        if (len == 2 && c < 0xC2) throw std::runtime_error("overlong UTF-8");
        if (len == 3 && c == 0xE0 && (unsigned char)bytes[i + 1] < 0xA0)
            throw std::runtime_error("overlong UTF-8");
        if (len == 4 && c == 0xF0 && (unsigned char)bytes[i + 1] < 0x90)
            throw std::runtime_error("overlong UTF-8");
        if (len == 3 && c == 0xED && (unsigned char)bytes[i + 1] >= 0xA0)
            throw std::runtime_error("surrogate UTF-8");
        if (len == 4 && c > 0xF4) throw std::runtime_error("out-of-range UTF-8");
        out.push_back(bytes.substr(i, len));
        i += len;
    }
    return out;
}

std::vector<int> native_apply_token(const ApplyTables& t, const std::string& tok) {
    if (tok.empty()) throw std::runtime_error("empty base token");
    for (char c : tok)
        if (c == '\x01' || c == '\x02' || c == '\x03')
            throw std::runtime_error("namespace byte in base token");
    std::vector<std::string> cps = split_codepoints(tok);
    const int n = (int)cps.size();
    std::vector<int> out;
    int i = 0;
    while (i < n) {
        // Level 1a: end piece covering the whole remaining suffix (byte-exact).
        std::string suffix;
        for (int j = i; j < n; j++) suffix += cps[j];
        auto it = t.end_ids.find(suffix + "\x01");
        if (it != t.end_ids.end()) {
            out.push_back(it->second);
            i = n;
            break;
        }
        // Level 1b: mid piece, longest first (strictly interior: i+L < n).
        bool matched = false;
        for (int L = n - i - 1; L >= 2; L--) {
            std::string content;
            for (int j = i; j < i + L; j++) content += cps[j];
            auto mit = t.mid_ids.find("\x02" + content);
            if (mit != t.mid_ids.end()) {
                out.push_back(mit->second);
                i += L;
                matched = true;
                break;
            }
        }
        if (matched) continue;
        // Level 2: single-char fallback (1-byte content entries only).
        auto sit = t.single_ids.find(cps[i]);
        if (sit != t.single_ids.end()) {
            out.push_back(sit->second);
            i += 1;
            continue;
        }
        // Level 3: UTF-8 byte fallback.
        for (char c : cps[i]) out.push_back(t.byte_ids[(unsigned char)c]);
        i += 1;
    }
    for (int id : out)
        if (id == t.unk_id) throw std::runtime_error("UNK emitted (unreachable)");
    return out;
}

// ---------------------------------------------------------------------------
// Modes
// ---------------------------------------------------------------------------
int mode_derive(const std::string& vocab_path, int k_max) {
    std::string vocab_text = read_file(vocab_path);
    JsonValue vocab_root = parse_json(vocab_text);
    const auto vocab = option_roles_detail::parse_vocab(vocab_root);
    const OptionRoles roles = option_roles_detail::derive_roles(vocab, k_max);
    std::cout << "{\"role_image_sha256\":\"" << roles.role_image_sha256
              << "\",\"numeric_value_ids\":[";
    for (size_t i = 0; i < roles.numeric_value_ids.size(); i++) {
        if (i) std::cout << ",";
        std::cout << roles.numeric_value_ids[i];
    }
    std::cout << "],\"vocab_size\":" << roles.vocab_size << "}\n";
    return 0;
}

int mode_span(const std::string& vocab_path, const std::string& meta_path,
              const std::string& cases_path) {
    std::string vocab_text = read_file(vocab_path);
    std::string meta_text = read_file(meta_path);
    JsonValue vocab_root = parse_json(vocab_text);
    JsonValue meta_root = parse_json(meta_text);
    using namespace option_roles_detail;
    const int root_vocab_size = strict_int(required_member(meta_root, "vocab_size"),
                                           "vocab_size");
    const int root_k_max = strict_int(required_member(meta_root, "k_max"), "k_max");
    const int root_sep = strict_int(required_member(meta_root, "sep_id"), "sep_id");
    const int root_decide = strict_int(required_member(meta_root, "decide_id"),
                                       "decide_id");
    const std::string vocab_sha = sha256_hex(vocab_text);
    // Production load: recomputes derive_roles(vocab, k_max) and
    // require_same-matches every meta option_roles field against it.
    const OptionRoles roles = load_roles(meta_root, vocab_root, root_vocab_size,
                                         root_k_max, root_sep, root_decide,
                                         vocab_sha);
    const OptionRoleImage image(roles, root_vocab_size, root_k_max, root_sep,
                                root_decide);

    const std::string k_ids = "ids";
    const std::string k_k = "k";
    const std::string k_expect_ok = "expect_ok";
    const std::string k_expect_error = "expect_error";
    std::ifstream in(cases_path);
    if (!in) throw std::runtime_error("cannot open " + cases_path);
    std::string line;
    int case_no = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        case_no++;
        JsonValue c = parse_json(line);
        const JsonValue& ids_v = required_member(c, k_ids);
        if (ids_v.type != JsonValue::ARR) throw std::runtime_error("ids not array");
        std::vector<uint16_t> tokens;
        for (const auto& v : ids_v.arr) {
            int id = strict_int(v, "ids[]");
            if (id < 0 || id > 65535) throw std::runtime_error("id out of uint16");
            tokens.push_back((uint16_t)id);
        }
        const int k = strict_int(required_member(c, k_k), "k");
        const JsonValue& ok_v = required_member(c, k_expect_ok);
        if (ok_v.type != JsonValue::BOOL) throw std::runtime_error("expect_ok not bool");
        const bool expect_ok = ok_v.boolean;
        const JsonValue& err_v = required_member(c, k_expect_error);
        if (err_v.type != JsonValue::STR) throw std::runtime_error("expect_error not str");
        const std::string expect_error = err_v.str;
        std::string error;
        const bool ok = validate_sequence_spans(image.view, tokens.data(),
                                                (int)tokens.size(), k, &error);
        check(ok == expect_ok,
              "case " + std::to_string(case_no) + " ok mismatch: got " +
              (ok ? "true" : "false"));
        check(error == expect_error,
              "case " + std::to_string(case_no) + " error mismatch: got '" +
              error + "' want '" + expect_error + "'");
    }
    std::cout << "SPAN PASS cases=" << case_no << " checks=" << g_checks << "\n";
    return 0;
}

int mode_apply(const std::string& vocab_path, const std::string& tokens_path) {
    std::string vocab_text = read_file(vocab_path);
    JsonValue vocab_root = parse_json(vocab_text);
    const auto vocab = option_roles_detail::parse_vocab(vocab_root);
    ApplyTables tables = build_apply_tables(vocab);

    std::ifstream in(tokens_path);
    if (!in) throw std::runtime_error("cannot open " + tokens_path);
    std::string line;
    int n_tokens = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        JsonValue v = parse_json(line);
        if (v.type != JsonValue::STR) throw std::runtime_error("token not a string");
        const std::string& tok = v.str;
        std::vector<int> ids;
        if (tables.force_atomic.count(tok)) {
            auto it = vocab.find(tok);
            if (it == vocab.end()) throw std::runtime_error("FORCE_ATOMIC missing");
            ids.push_back(it->second);
        } else {
            ids = native_apply_token(tables, tok);
        }
        std::cout << "[";
        for (size_t i = 0; i < ids.size(); i++) {
            if (i) std::cout << ",";
            std::cout << ids[i];
        }
        std::cout << "]\n";
        n_tokens++;
    }
    std::cerr << "APPLY OK tokens=" << n_tokens << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::string(argv[1]) == "derive" && argc == 4)
            return mode_derive(argv[2], std::stoi(argv[3]));
        if (argc >= 2 && std::string(argv[1]) == "span" && argc == 5)
            return mode_span(argv[2], argv[3], argv[4]);
        if (argc >= 2 && std::string(argv[1]) == "apply" && argc == 4)
            return mode_apply(argv[2], argv[3]);
        std::cerr << "usage: nl_tokenizer_span_cpu_test "
                     "derive <vocab.json> <k_max> | "
                     "span <vocab.json> <meta.json> <cases.jsonl> | "
                     "apply <vocab.json> <tokens.jsonl>\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
