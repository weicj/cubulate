#pragma once

#include <filesystem>

#include "nexa/gguf/types.hpp"

namespace nexa::gguf {

class Reader {
 public:
  explicit Reader(ReaderOptions options = {});

  ModelInfo read(const std::filesystem::path& path) const;

 private:
  ReaderOptions options_;
};

}  // namespace nexa::gguf
