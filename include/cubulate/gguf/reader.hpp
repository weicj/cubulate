#pragma once

#include <filesystem>

#include "cubulate/gguf/types.hpp"

namespace cubulate::gguf {

class Reader {
 public:
  explicit Reader(ReaderOptions options = {});

  ModelInfo read(const std::filesystem::path& path) const;

 private:
  ReaderOptions options_;
};

}  // namespace cubulate::gguf
