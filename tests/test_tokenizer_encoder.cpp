#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "cubulate/gguf/types.hpp"
#include "cubulate/tokenizer/encoder.hpp"

namespace {

void expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

cubulate::gguf::TokenizerInfo fixture_tokenizer() {
  cubulate::gguf::TokenizerInfo tokenizer;
  tokenizer.metadata_present = true;
  tokenizer.model = "gpt2";
  tokenizer.type = "bpe";
  tokenizer.tokens = {
      "<s>", "</s>", "h", "e", "l", "o", "he", "hel", "hell", "hello", std::string("\xC4\xA0", 2)};
  tokenizer.merges = {"h e", "he l", "hel l", "hell o"};
  tokenizer.tokens_count = tokenizer.tokens.size();
  tokenizer.merges_count = tokenizer.merges.size();
  tokenizer.bos_token_id = 0;
  tokenizer.eos_token_id = 1;
  return tokenizer;
}

}  // namespace

void run_tokenizer_encoder_tests() {
  const auto tokenizer = fixture_tokenizer();
  expect(cubulate::tokenizer::can_preliminary_encode(tokenizer),
         "expected fixture tokenizer to be encodable");

  const auto hello = cubulate::tokenizer::preliminary_encode(tokenizer, "hello");
  expect(hello.encoding_kind == "preliminary_byte_bpe", "unexpected encoding kind");
  expect(hello.prompt_bytes == 5, "unexpected prompt byte count");
  expect(hello.token_ids.size() == 1, "expected hello to merge into one token");
  expect(hello.token_ids.at(0) == 9, "unexpected hello token id");
  expect(hello.pieces.at(0) == "hello", "unexpected hello token piece");

  const auto decoded_hello = cubulate::tokenizer::preliminary_decode(tokenizer, hello.token_ids);
  expect(decoded_hello.decoding_kind == "preliminary_token_text", "unexpected decoding kind");
  expect(decoded_hello.token_count == 1, "unexpected decoded token count");
  expect(decoded_hello.text == "hello", "unexpected decoded hello text");
  expect(decoded_hello.token_pieces.size() == 1, "unexpected decoded hello piece count");
  expect(decoded_hello.token_pieces.at(0) == "hello", "unexpected decoded hello piece");

  const auto special = cubulate::tokenizer::preliminary_encode(tokenizer, "<s>");
  expect(special.token_ids.size() == 1, "expected exact special token match");
  expect(special.token_ids.at(0) == 0, "unexpected special token id");

  auto chatml_tokenizer = tokenizer;
  chatml_tokenizer.tokens.push_back("<|im_start|>");
  chatml_tokenizer.tokens.push_back("<|im_end|>");
  const auto embedded_special = cubulate::tokenizer::preliminary_encode(
      chatml_tokenizer, "<|im_start|>hello<|im_end|>");
  expect(embedded_special.token_ids == std::vector<std::int64_t>({11, 9, 12}),
         "expected embedded ChatML markers to remain special tokens");

  cubulate::tokenizer::EncodeOptions options;
  options.add_bos = true;
  options.add_eos = true;
  const auto with_special = cubulate::tokenizer::preliminary_encode(tokenizer, "hello", options);
  expect(with_special.token_ids.size() == 3, "expected BOS/prompt/EOS token ids");
  expect(with_special.token_ids.at(0) == 0, "unexpected BOS token id");
  expect(with_special.token_ids.at(1) == 9, "unexpected prompt token id with specials");
  expect(with_special.token_ids.at(2) == 1, "unexpected EOS token id");

  const auto decoded_skip_special =
      cubulate::tokenizer::preliminary_decode(tokenizer, with_special.token_ids);
  expect(decoded_skip_special.text == "hello", "expected decode to skip BOS/EOS text");
  expect(decoded_skip_special.skipped_special_token_count == 2,
         "unexpected skipped special token count");
  expect(decoded_skip_special.token_pieces.size() == 3, "expected all decoded token pieces");

  cubulate::tokenizer::DecodeOptions decode_options;
  decode_options.skip_special_tokens = false;
  const auto decoded_with_special =
      cubulate::tokenizer::preliminary_decode(tokenizer, with_special.token_ids, decode_options);
  expect(decoded_with_special.text == "<s>hello</s>",
         "expected decode to keep BOS/EOS text when requested");
  expect(decoded_with_special.skipped_special_token_count == 0,
         "unexpected skipped special count with skip disabled");

  const auto space = cubulate::tokenizer::preliminary_encode(tokenizer, " ");
  expect(space.token_ids.size() == 1, "expected GPT2 byte-level space token");
  expect(space.token_ids.at(0) == 10, "unexpected GPT2 byte-level space token id");

  const auto space_hello = cubulate::tokenizer::preliminary_encode(tokenizer, " hello");
  expect(space_hello.token_ids == std::vector<std::int64_t>({10, 9}),
         "expected GPT2 byte-level multi-token hello encoding");

  const std::vector<std::int64_t> space_hello_ids = {10, 9};
  const auto decoded_space_hello =
      cubulate::tokenizer::preliminary_decode(tokenizer, space_hello_ids);
  expect(decoded_space_hello.text == " hello", "unexpected GPT2 byte-level space decode");

  cubulate::tokenizer::DecodeOptions extra_special_options;
  extra_special_options.extra_special_token_ids = {9};
  const auto decoded_extra_special =
      cubulate::tokenizer::preliminary_decode(tokenizer, space_hello_ids, extra_special_options);
  expect(decoded_extra_special.text == " ", "expected extra special token to be skipped");
  expect(decoded_extra_special.skipped_special_token_count == 1,
         "unexpected extra special skipped count");

  bool rejected_missing_piece = false;
  try {
    (void)cubulate::tokenizer::preliminary_encode(tokenizer, "x");
  } catch (const std::exception&) {
    rejected_missing_piece = true;
  }
  expect(rejected_missing_piece, "expected missing byte token to be rejected");

  bool rejected_out_of_range_decode = false;
  try {
    const std::vector<std::int64_t> bad_ids = {999};
    (void)cubulate::tokenizer::preliminary_decode(tokenizer, bad_ids);
  } catch (const std::exception&) {
    rejected_out_of_range_decode = true;
  }
  expect(rejected_out_of_range_decode, "expected out-of-range token decode to be rejected");
}
