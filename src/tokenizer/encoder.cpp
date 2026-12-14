#include "cubulate/tokenizer/encoder.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cubulate::tokenizer {
namespace {

struct PairKey {
  std::string left;
  std::string right;

  bool operator==(const PairKey& other) const { return left == other.left && right == other.right; }
};

struct PairKeyHash {
  std::size_t operator()(const PairKey& key) const {
    const auto left_hash = std::hash<std::string>{}(key.left);
    const auto right_hash = std::hash<std::string>{}(key.right);
    return left_hash ^ (right_hash + 0x9e3779b97f4a7c15ULL + (left_hash << 6) + (left_hash >> 2));
  }
};

bool is_gpt2_direct_byte(unsigned int byte) {
  return (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
         (byte >= 174 && byte <= 255);
}

void append_utf8(std::string& output, unsigned int codepoint) {
  if (codepoint <= 0x7f) {
    output.push_back(static_cast<char>(codepoint));
    return;
  }
  if (codepoint <= 0x7ff) {
    output.push_back(static_cast<char>(0xc0 | (codepoint >> 6)));
    output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    return;
  }
  if (codepoint <= 0xffff) {
    output.push_back(static_cast<char>(0xe0 | (codepoint >> 12)));
    output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
    output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    return;
  }
  if (codepoint <= 0x10ffff) {
    output.push_back(static_cast<char>(0xf0 | (codepoint >> 18)));
    output.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3f)));
    output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
    output.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    return;
  }
  throw std::runtime_error("invalid Unicode codepoint while building byte tokenizer table");
}

std::array<std::string, 256> build_gpt2_byte_encoder() {
  std::array<std::string, 256> table{};
  unsigned int extra = 0;
  for (unsigned int byte = 0; byte < table.size(); ++byte) {
    unsigned int codepoint = byte;
    if (!is_gpt2_direct_byte(byte)) {
      codepoint = 256 + extra;
      ++extra;
    }
    append_utf8(table[byte], codepoint);
  }
  return table;
}

const std::array<std::string, 256>& gpt2_byte_encoder() {
  static const auto table = build_gpt2_byte_encoder();
  return table;
}

std::unordered_map<std::string, unsigned char> build_gpt2_byte_decoder() {
  std::unordered_map<std::string, unsigned char> decoder;
  decoder.reserve(256);
  const auto& encoder = gpt2_byte_encoder();
  for (std::size_t byte = 0; byte < encoder.size(); ++byte) {
    decoder.emplace(encoder[byte], static_cast<unsigned char>(byte));
  }
  return decoder;
}

const std::unordered_map<std::string, unsigned char>& gpt2_byte_decoder() {
  static const auto decoder = build_gpt2_byte_decoder();
  return decoder;
}

std::size_t utf8_symbol_width(unsigned char lead, std::size_t remaining) {
  if (lead < 0x80) {
    return 1;
  }
  if ((lead & 0xe0U) == 0xc0U && remaining >= 2) {
    return 2;
  }
  if ((lead & 0xf0U) == 0xe0U && remaining >= 3) {
    return 3;
  }
  if ((lead & 0xf8U) == 0xf0U && remaining >= 4) {
    return 4;
  }
  return 1;
}

std::string render_generic_piece(std::string piece) {
  const std::string sentencepiece_space("\xE2\x96\x81", 3);
  std::size_t position = 0;
  while ((position = piece.find(sentencepiece_space, position)) != std::string::npos) {
    piece.replace(position, sentencepiece_space.size(), " ");
    ++position;
  }
  return piece;
}

std::string decode_piece_text(const std::string& piece) {
  const auto& decoder = gpt2_byte_decoder();
  std::string decoded_bytes;
  decoded_bytes.reserve(piece.size());

  for (std::size_t position = 0; position < piece.size();) {
    const auto lead = static_cast<unsigned char>(piece[position]);
    const auto width = utf8_symbol_width(lead, piece.size() - position);
    const auto symbol = piece.substr(position, width);
    const auto decoded = decoder.find(symbol);
    if (decoded == decoder.end()) {
      return render_generic_piece(piece);
    }
    decoded_bytes.push_back(static_cast<char>(decoded->second));
    position += width;
  }

  return decoded_bytes;
}

std::unordered_map<std::string, std::int64_t> build_token_to_id(
    const gguf::TokenizerInfo& tokenizer) {
  std::unordered_map<std::string, std::int64_t> token_to_id;
  token_to_id.reserve(tokenizer.tokens.size());
  for (std::size_t i = 0; i < tokenizer.tokens.size(); ++i) {
    if (i > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
      throw std::runtime_error("tokenizer vocabulary is too large for int64 token ids");
    }
    token_to_id.emplace(tokenizer.tokens[i], static_cast<std::int64_t>(i));
  }
  return token_to_id;
}

std::optional<PairKey> parse_merge(const std::string& merge) {
  const auto separator = merge.find(' ');
  if (separator == std::string::npos || separator == 0 || separator + 1 >= merge.size()) {
    return std::nullopt;
  }
  return PairKey{merge.substr(0, separator), merge.substr(separator + 1)};
}

std::unordered_map<PairKey, std::size_t, PairKeyHash> build_merge_ranks(
    const gguf::TokenizerInfo& tokenizer) {
  std::unordered_map<PairKey, std::size_t, PairKeyHash> ranks;
  ranks.reserve(tokenizer.merges.size());
  for (std::size_t rank = 0; rank < tokenizer.merges.size(); ++rank) {
    const auto pair = parse_merge(tokenizer.merges[rank]);
    if (pair.has_value()) {
      ranks.emplace(*pair, rank);
    }
  }
  return ranks;
}

std::vector<std::string> byte_symbols(std::string_view prompt) {
  std::vector<std::string> symbols;
  symbols.reserve(prompt.size());
  const auto& encoder = gpt2_byte_encoder();
  for (const auto byte : prompt) {
    symbols.push_back(encoder[static_cast<unsigned char>(byte)]);
  }
  return symbols;
}

std::vector<std::string> apply_bpe_merges(
    std::vector<std::string> symbols,
    const std::unordered_map<PairKey, std::size_t, PairKeyHash>& merge_ranks) {
  if (symbols.size() < 2 || merge_ranks.empty()) {
    return symbols;
  }

  while (symbols.size() > 1) {
    std::optional<std::size_t> best_position;
    std::size_t best_rank = std::numeric_limits<std::size_t>::max();

    for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
      const auto found = merge_ranks.find(PairKey{symbols[i], symbols[i + 1]});
      if (found != merge_ranks.end() && found->second < best_rank) {
        best_rank = found->second;
        best_position = i;
      }
    }

    if (!best_position.has_value()) {
      break;
    }

    std::vector<std::string> merged;
    merged.reserve(symbols.size() - 1);
    for (std::size_t i = 0; i < symbols.size();) {
      if (i + 1 < symbols.size() && i == *best_position) {
        merged.push_back(symbols[i] + symbols[i + 1]);
        i += 2;
        continue;
      }
      merged.push_back(std::move(symbols[i]));
      ++i;
    }
    symbols = std::move(merged);
  }

  return symbols;
}

void append_bpe_text(std::vector<std::int64_t>& token_ids, std::vector<std::string>& pieces,
                     std::string_view text,
                     const std::unordered_map<std::string, std::int64_t>& token_to_id,
                     const std::unordered_map<PairKey, std::size_t, PairKeyHash>& merge_ranks) {
  if (text.empty()) {
    return;
  }
  const auto exact = token_to_id.find(std::string(text));
  if (exact != token_to_id.end()) {
    token_ids.push_back(exact->second);
    pieces.emplace_back(text);
    return;
  }
  const auto text_pieces = apply_bpe_merges(byte_symbols(text), merge_ranks);
  for (const auto& piece : text_pieces) {
    const auto token = token_to_id.find(piece);
    if (token == token_to_id.end()) {
      throw std::runtime_error("preliminary tokenizer could not map prompt piece to a token id: " +
                               piece);
    }
    token_ids.push_back(token->second);
    pieces.push_back(piece);
  }
}

void append_text_with_embedded_special_tokens(
    std::vector<std::int64_t>& token_ids, std::vector<std::string>& pieces, std::string_view text,
    const gguf::TokenizerInfo& tokenizer,
    const std::unordered_map<std::string, std::int64_t>& token_to_id,
    const std::unordered_map<PairKey, std::size_t, PairKeyHash>& merge_ranks) {
  // Qwen ChatML markers are vocabulary entries, not ordinary byte-BPE text.
  // Preserve them when they occur inside a larger prompt string.
  std::vector<std::pair<std::string_view, std::int64_t>> special_tokens;
  special_tokens.reserve(tokenizer.tokens.size());
  for (std::size_t i = 0; i < tokenizer.tokens.size(); ++i) {
    const auto& candidate = tokenizer.tokens[i];
    if (candidate.size() >= 4 && candidate.rfind("<|", 0) == 0 &&
        candidate.size() >= 2 && candidate.compare(candidate.size() - 2, 2, "|>") == 0) {
      special_tokens.emplace_back(candidate, static_cast<std::int64_t>(i));
    }
  }
  if (special_tokens.empty()) {
    append_bpe_text(token_ids, pieces, text, token_to_id, merge_ranks);
    return;
  }
  std::sort(special_tokens.begin(), special_tokens.end(),
            [](const auto& left, const auto& right) { return left.first.size() > right.first.size(); });

  std::size_t segment_start = 0;
  std::size_t position = 0;
  while (position < text.size()) {
    std::optional<std::pair<std::string_view, std::int64_t>> match;
    for (const auto& candidate : special_tokens) {
      if (candidate.first.size() <= text.size() - position &&
          text.compare(position, candidate.first.size(), candidate.first) == 0) {
        match = candidate;
        break;
      }
    }
    if (!match.has_value()) {
      ++position;
      continue;
    }
    append_bpe_text(token_ids, pieces, text.substr(segment_start, position - segment_start),
                    token_to_id, merge_ranks);
    token_ids.push_back(match->second);
    pieces.emplace_back(match->first);
    position += match->first.size();
    segment_start = position;
  }
  append_bpe_text(token_ids, pieces, text.substr(segment_start), token_to_id, merge_ranks);
}

void add_special_token(std::vector<std::int64_t>& token_ids, std::vector<std::string>& pieces,
                       const std::vector<std::string>& tokens,
                       const std::optional<std::int64_t>& token_id, const std::string& name) {
  if (!token_id.has_value()) {
    throw std::runtime_error("cannot add " + name + ": token id is missing");
  }
  if (*token_id < 0 || static_cast<std::size_t>(*token_id) >= tokens.size()) {
    throw std::runtime_error("cannot add " + name + ": token id is out of vocabulary range");
  }
  token_ids.push_back(*token_id);
  pieces.push_back(tokens[static_cast<std::size_t>(*token_id)]);
}

bool matches_token_id(const std::optional<std::int64_t>& candidate, std::int64_t token_id) {
  return candidate.has_value() && *candidate == token_id;
}

bool is_configured_special_token(const gguf::TokenizerInfo& tokenizer, std::int64_t token_id) {
  return matches_token_id(tokenizer.bos_token_id, token_id) ||
         matches_token_id(tokenizer.eos_token_id, token_id) ||
         matches_token_id(tokenizer.unk_token_id, token_id) ||
         matches_token_id(tokenizer.pad_token_id, token_id);
}

bool is_extra_special_token(const DecodeOptions& options, std::int64_t token_id) {
  return std::find(options.extra_special_token_ids.begin(), options.extra_special_token_ids.end(),
                   token_id) != options.extra_special_token_ids.end();
}

}  // namespace

bool can_preliminary_encode(const gguf::TokenizerInfo& tokenizer) {
  return tokenizer.metadata_present && !tokenizer.tokens.empty();
}

bool can_preliminary_decode(const gguf::TokenizerInfo& tokenizer) {
  return tokenizer.metadata_present && !tokenizer.tokens.empty();
}

EncodedPrompt preliminary_encode(const gguf::TokenizerInfo& tokenizer, std::string_view prompt,
                                 EncodeOptions options) {
  if (prompt.empty()) {
    throw std::runtime_error("cannot encode an empty prompt");
  }
  if (!can_preliminary_encode(tokenizer)) {
    throw std::runtime_error("tokenizer metadata does not contain loaded tokens");
  }

  auto token_to_id = build_token_to_id(tokenizer);
  const auto merge_ranks = build_merge_ranks(tokenizer);

  EncodedPrompt encoded;
  encoded.prompt_bytes = prompt.size();
  encoded.encoding_kind = "preliminary_byte_bpe";

  if (options.add_bos) {
    add_special_token(encoded.token_ids, encoded.pieces, tokenizer.tokens, tokenizer.bos_token_id,
                      "BOS");
  }

  append_text_with_embedded_special_tokens(encoded.token_ids, encoded.pieces, prompt, tokenizer,
                                           token_to_id, merge_ranks);

  if (options.add_eos) {
    add_special_token(encoded.token_ids, encoded.pieces, tokenizer.tokens, tokenizer.eos_token_id,
                      "EOS");
  }

  return encoded;
}

DecodedText preliminary_decode(const gguf::TokenizerInfo& tokenizer,
                               const std::vector<std::int64_t>& token_ids,
                               DecodeOptions options) {
  if (!can_preliminary_decode(tokenizer)) {
    throw std::runtime_error("tokenizer metadata does not contain loaded tokens");
  }

  DecodedText decoded;
  decoded.token_count = token_ids.size();
  decoded.decoding_kind = "preliminary_token_text";
  decoded.token_pieces.reserve(token_ids.size());

  for (const auto token_id : token_ids) {
    if (token_id < 0 || static_cast<std::size_t>(token_id) >= tokenizer.tokens.size()) {
      throw std::runtime_error("preliminary tokenizer could not decode token id out of range: " +
                               std::to_string(token_id));
    }

    const auto& piece = tokenizer.tokens[static_cast<std::size_t>(token_id)];
    decoded.token_pieces.push_back(piece);
    if (options.skip_special_tokens &&
        (is_configured_special_token(tokenizer, token_id) || is_extra_special_token(options, token_id))) {
      ++decoded.skipped_special_token_count;
      continue;
    }
    decoded.text += decode_piece_text(piece);
  }

  return decoded;
}

}  // namespace cubulate::tokenizer
