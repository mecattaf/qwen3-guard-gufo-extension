// BF16 tensors of a safetensors file, read on the host.
//
// The header handling is adapted from Engine::Impl::LoadWeights in gufo
// src/models/qwen3_reranker/engine.cpp at 06aea4c2 (MIT, gufo contributors):
// Gufo's public reader checks the header (types, shapes, extents) and the
// tensor bytes are read from the file by offset. Changed: host vectors instead
// of device uploads, and a name lookup the callers query.
#pragma once

#include <cstdint>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace gufo::models::qwen3_guard::backbone {

class TensorFile {
public:
  // Opens `path` and parses its header. Returns null with *err on failure.
  static std::unique_ptr<TensorFile> Open(const std::string& path,
                                          std::string* err);

  [[nodiscard]] bool Has(const std::string& name) const;
  // The stored shape, or an empty vector when the tensor is absent.
  [[nodiscard]] std::vector<std::uint64_t> Shape(const std::string& name) const;
  [[nodiscard]] std::vector<std::string> Names() const;

  // The raw BF16 elements of `name`, which must have exactly `shape`. Throws
  // std::runtime_error when the tensor is absent, not BF16, of another shape
  // or cannot be read.
  [[nodiscard]] std::vector<std::uint16_t> ReadBf16(
      const std::string& name, const std::vector<std::uint64_t>& shape);

private:
  struct Entry {
    std::uint64_t begin{0}, end{0};
    std::vector<std::uint64_t> shape;
    bool bf16{false};
  };
  TensorFile() = default;
  std::string path_;
  std::ifstream file_;
  std::uint64_t payload_offset_{0};
  std::map<std::string, Entry> entries_;
};

}  // namespace gufo::models::qwen3_guard::backbone
