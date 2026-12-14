#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "cubulate/gguf/types.hpp"

namespace cubulate::tokenizer {

struct EncodeOptions {
  bool add_bos = false;
  bool add_eos = false;
};

struct EncodedPrompt {
  std::vector<std::int64_t> token_ids;
  std::vector<std::string> pieces;
  std::size_t prompt_bytes = 0;
  std::string encoding_kind;
  bool preliminary = true;
};

struct DecodeOptions {
  bool skip_special_tokens = true;
  std::vector<std::int64_t> extra_special_token_ids;
};

struct DecodedText {
  std::string text;
  std::vector<std::string> token_pieces;
  std::size_t token_count = 0;
  std::size_t skipped_special_token_count = 0;
  std::string decoding_kind;
  bool preliminary = true;
};

bool can_preliminary_encode(const gguf::TokenizerInfo& tokenizer);
bool can_preliminary_decode(const gguf::TokenizerInfo& tokenizer);

EncodedPrompt preliminary_encode(const gguf::TokenizerInfo& tokenizer, std::string_view prompt,
                                 EncodeOptions options = {});

DecodedText preliminary_decode(const gguf::TokenizerInfo& tokenizer,
                               const std::vector<std::int64_t>& token_ids,
                               DecodeOptions options = {});

}  // namespace cubulate::tokenizer
