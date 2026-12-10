#include <oniguruma.h>

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using Bytes = const unsigned char*;

// Hugging Face ByteLevel maps each byte to one Unicode character before BPE.
// Printable Latin-1 bytes retain their code points; other bytes receive U+0100 onward.
std::array<std::string, 256> byte_alphabet() {
    std::array<std::string, 256> alphabet;
    unsigned next = 256;
    for (unsigned byte = 0; byte < alphabet.size(); ++byte) {
        const bool printable = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        const unsigned codepoint = printable ? byte : next++;
        if (codepoint < 128) {
            alphabet[byte].push_back(static_cast<char>(codepoint));
        } else {
            alphabet[byte].push_back(static_cast<char>(0xc0 | (codepoint >> 6)));
            alphabet[byte].push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
        }
    }
    return alphabet;
}

// Each nonnegative slot is a whole-word vocabulary hit. A negative slot indexes a
// word that the original Hugging Face BPE must encode before IDs can be assembled.
struct TextEncoder {
    OnigRegex regex = nullptr;
    OnigRegion* region = nullptr;
    const std::array<std::string, 256> alphabet = byte_alphabet();
    std::unordered_map<std::string, uint32_t> vocabulary;
    std::string spelling;
    std::vector<int64_t> slots;
    std::vector<size_t> document_ends;
    std::string missing_words;
    std::vector<size_t> missing_ends;
    std::vector<uint32_t> ids;
    std::vector<size_t> output_ends;

    ~TextEncoder() {
        if (region) {
            onig_region_free(region, 1);
        }
        if (regex) {
            onig_free(regex);
        }
    }

    bool read_document(Bytes text, size_t size) {
        if (size > static_cast<size_t>(std::numeric_limits<int>::max())) {
            return false;  // Oniguruma represents match offsets as signed ints.
        }
        size_t cursor = 0;
        while (cursor < size) {
            const int result = onig_search(regex, text, text + size, text + cursor, text + size, region, ONIG_OPTION_NONE);
            if (result < 0 || region->num_regs < 1 || region->beg[0] != static_cast<int>(cursor) ||
                region->end[0] <= static_cast<int>(cursor) || region->end[0] > static_cast<int>(size)) {
                return false;  // HF handles unmatched pieces and zero-width split semantics.
            }
            const size_t end = static_cast<size_t>(region->end[0]);
            spelling.clear();
            for (; cursor < end; ++cursor) {
                spelling.append(alphabet[text[cursor]]);
            }
            const auto found = vocabulary.find(spelling);
            if (found != vocabulary.end()) {
                slots.push_back(found->second);
            } else {
                slots.push_back(-1 - static_cast<int64_t>(missing_ends.size()));
                missing_words.append(spelling);
                missing_ends.push_back(missing_words.size());
            }
        }
        document_ends.push_back(slots.size());
        return true;
    }
};

}  // namespace

// No C++ exception may cross the ctypes boundary. A declined call allows the original
// HF encoder to process the entire input, including special tokens and error handling.
extern "C" {

const char* split_version() { return onig_version(); }

TextEncoder* make_plan(Bytes pattern, size_t size, const char** words, const size_t* lengths,
                       const uint32_t* ids, size_t count) {
    try {
        auto encoder = std::make_unique<TextEncoder>();
        OnigEncoding encodings[] = {ONIG_ENCODING_UTF8};
        if (onig_initialize(encodings, 1) != ONIG_NORMAL ||
            onig_new(&encoder->regex, pattern, pattern + size, ONIG_OPTION_NONE, ONIG_ENCODING_UTF8,
                     ONIG_SYNTAX_DEFAULT, nullptr) != ONIG_NORMAL) {
            return nullptr;
        }
        encoder->region = onig_region_new();
        if (!encoder->region) {
            return nullptr;
        }
        encoder->vocabulary.reserve(count);
        for (size_t index = 0; index < count; ++index) {
            if (!encoder->vocabulary.emplace(std::string(words[index], lengths[index]), ids[index]).second) {
                return nullptr;
            }
        }
        return encoder.release();
    } catch (...) {
        return nullptr;
    }
}

void free_plan(TextEncoder* encoder) { delete encoder; }

int scan(TextEncoder* encoder, const unsigned char** docs, const size_t* lengths, size_t count) {
    try {
        encoder->slots.clear();
        encoder->document_ends.clear();
        encoder->missing_words.clear();
        encoder->missing_ends.clear();
        for (size_t index = 0; index < count; ++index) {
            if (!encoder->read_document(docs[index], lengths[index])) {
                return 1;
            }
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

size_t missing_count(const TextEncoder* encoder) { return encoder->missing_ends.size(); }
const char* missing_buffer(const TextEncoder* encoder) { return encoder->missing_words.data(); }
const size_t* missing_offsets(const TextEncoder* encoder) { return encoder->missing_ends.data(); }

int finish(TextEncoder* encoder, const uint32_t* missing_ids, size_t id_count, const size_t* ends, size_t count) {
    try {
        if (count != encoder->missing_ends.size() || (count ? ends[count - 1] != id_count : id_count != 0)) {
            return 1;
        }
        encoder->ids.clear();
        encoder->output_ends.clear();
        size_t slot_index = 0;
        for (const size_t document_end : encoder->document_ends) {
            for (; slot_index < document_end; ++slot_index) {
                const int64_t slot = encoder->slots[slot_index];
                if (slot >= 0) {
                    encoder->ids.push_back(static_cast<uint32_t>(slot));
                    continue;
                }
                const size_t missing_index = static_cast<size_t>(-1 - slot);
                const size_t first = missing_index ? ends[missing_index - 1] : 0;
                const size_t last = ends[missing_index];
                if (last < first || last > id_count || (last > first && !missing_ids)) {
                    return 1;
                }
                if (last > first) {
                    encoder->ids.insert(encoder->ids.end(), missing_ids + first, missing_ids + last);
                }
            }
            encoder->output_ends.push_back(encoder->ids.size());
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

const uint32_t* output_ids(const TextEncoder* encoder) { return encoder->ids.data(); }
const size_t* output_ends(const TextEncoder* encoder) { return encoder->output_ends.data(); }

}  // extern "C"
