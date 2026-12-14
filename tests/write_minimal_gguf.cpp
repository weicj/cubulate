#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

template <typename T>
void write_pod(std::ostream& output, T value) {
  output.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

void write_string(std::ostream& output, const std::string& value) {
  write_pod<std::uint64_t>(output, value.size());
  output.write(value.data(), static_cast<std::streamsize>(value.size()));
}

void write_alignment_padding(std::ostream& output, std::uint64_t alignment) {
  const auto position = static_cast<std::uint64_t>(output.tellp());
  const auto remainder = position % alignment;
  if (remainder == 0) {
    return;
  }
  const auto padding = alignment - remainder;
  for (std::uint64_t i = 0; i < padding; ++i) {
    output.put('\0');
  }
}

void write_minimal_gguf(const std::filesystem::path& path) {
  std::ofstream output(path, std::ios::binary);
  if (!output) {
    throw std::runtime_error("failed to create fixture GGUF: " + path.string());
  }

  output.write("GGUF", 4);
  write_pod<std::uint32_t>(output, 3);
  write_pod<std::uint64_t>(output, 2);
  write_pod<std::uint64_t>(output, 17);

  write_string(output, "general.architecture");
  write_pod<std::uint32_t>(output, 8);
  write_string(output, "llama");

  write_string(output, "general.alignment");
  write_pod<std::uint32_t>(output, 4);
  write_pod<std::uint32_t>(output, 64);

  write_string(output, "general.context_length");
  write_pod<std::uint32_t>(output, 4);
  write_pod<std::uint32_t>(output, 4096);

  write_string(output, "llama.block_count");
  write_pod<std::uint32_t>(output, 4);
  write_pod<std::uint32_t>(output, 2);

  write_string(output, "llama.context_length");
  write_pod<std::uint32_t>(output, 4);
  write_pod<std::uint32_t>(output, 4096);

  write_string(output, "llama.embedding_length");
  write_pod<std::uint32_t>(output, 4);
  write_pod<std::uint32_t>(output, 1024);

  write_string(output, "llama.attention.head_count");
  write_pod<std::uint32_t>(output, 4);
  write_pod<std::uint32_t>(output, 16);

  write_string(output, "llama.attention.head_count_kv");
  write_pod<std::uint32_t>(output, 9);
  write_pod<std::uint32_t>(output, 5);
  write_pod<std::uint64_t>(output, 2);
  write_pod<std::int32_t>(output, 8);
  write_pod<std::int32_t>(output, 0);

  write_string(output, "tokenizer.ggml.model");
  write_pod<std::uint32_t>(output, 8);
  write_string(output, "gpt2");

  write_string(output, "tokenizer.ggml.type");
  write_pod<std::uint32_t>(output, 8);
  write_string(output, "bpe");

  write_string(output, "tokenizer.ggml.tokens");
  write_pod<std::uint32_t>(output, 9);
  write_pod<std::uint32_t>(output, 8);
  write_pod<std::uint64_t>(output, 26);
  write_string(output, "<s>");
  write_string(output, "</s>");
  write_string(output, "h");
  write_string(output, "e");
  write_string(output, "l");
  write_string(output, "o");
  write_string(output, "he");
  write_string(output, "hel");
  write_string(output, "hell");
  write_string(output, "hello");
  write_string(output, std::string("\xC4\xA0", 2));
  write_string(output, "<");
  write_string(output, ">");
  write_string(output, "|");
  write_string(output, "_");
  write_string(output, "i");
  write_string(output, "m");
  write_string(output, "s");
  write_string(output, "t");
  write_string(output, "a");
  write_string(output, "r");
  write_string(output, "u");
  write_string(output, "n");
  write_string(output, "d");
  write_string(output, "f");
  write_string(output, std::string("\xC4\x8A", 2));

  write_string(output, "tokenizer.ggml.merges");
  write_pod<std::uint32_t>(output, 9);
  write_pod<std::uint32_t>(output, 8);
  write_pod<std::uint64_t>(output, 4);
  write_string(output, "h e");
  write_string(output, "he l");
  write_string(output, "hel l");
  write_string(output, "hell o");

  write_string(output, "tokenizer.ggml.bos_token_id");
  write_pod<std::uint32_t>(output, 4);
  write_pod<std::uint32_t>(output, 0);

  write_string(output, "tokenizer.ggml.eos_token_id");
  write_pod<std::uint32_t>(output, 4);
  write_pod<std::uint32_t>(output, 1);

  write_string(output, "tokenizer.ggml.unk_token_id");
  write_pod<std::uint32_t>(output, 4);
  write_pod<std::uint32_t>(output, 0);

  write_string(output, "tokenizer.ggml.pad_token_id");
  write_pod<std::uint32_t>(output, 4);
  write_pod<std::uint32_t>(output, 3);

  write_string(output, "tokenizer.chat_template");
  write_pod<std::uint32_t>(output, 8);
  write_string(output, "{{ bos_token }}{{ messages }}");

  write_string(output, "blk.0.attn_q.weight");
  write_pod<std::uint32_t>(output, 1);
  write_pod<std::uint64_t>(output, 1024);
  write_pod<std::uint32_t>(output, 0);
  write_pod<std::uint64_t>(output, 0);

  write_string(output, "blk.0.attn_k.weight");
  write_pod<std::uint32_t>(output, 1);
  write_pod<std::uint64_t>(output, 1024);
  write_pod<std::uint32_t>(output, 0);
  write_pod<std::uint64_t>(output, 4096);

  write_alignment_padding(output, 64);

  std::array<char, 4096> q_tensor{};
  std::array<char, 4096> k_tensor{};
  for (std::size_t i = 0; i < q_tensor.size(); ++i) {
    q_tensor[i] = static_cast<char>(i % 251);
    k_tensor[i] = static_cast<char>((i + 17) % 251);
  }
  output.write(q_tensor.data(), static_cast<std::streamsize>(q_tensor.size()));
  output.write(k_tensor.data(), static_cast<std::streamsize>(k_tensor.size()));
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      std::cerr << "usage: nexallm_write_fixture <path>\n";
      return 2;
    }
    write_minimal_gguf(argv[1]);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "fixture writer failed: " << error.what() << "\n";
    return 1;
  }
}
