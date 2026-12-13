// The BF16 tensors of one checkpoint directory: a single model.safetensors, or
// the shards that model.safetensors.index.json names (fallback: every
// model-*-of-*.safetensors file of the directory).
//
// Written for this extension on top of TensorFile (tensor_file.hpp): the same
// lookup and read API, tensors read one at a time from the shard that holds
// them, so a sharded 8B checkpoint never sits in host memory whole. Every
// shard header is parsed (and checked) when the set is opened; tensor bytes
// are read only by ReadBf16.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "src/backbone/tensor_file.hpp"

namespace gufo::models::qwen3_guard::backbone {

class WeightSet {
public:
  // Opens the checkpoint in `dir`. Returns null with *err when no weights are
  // found, a shard named by the index is missing or unreadable, a tensor the
  // index lists is absent from its shard, or a tensor name appears in two
  // shards.
  static std::unique_ptr<WeightSet> Open(const std::string& dir,
                                         std::string* err);

  // True when `dir` holds weight files in any of the supported layouts
  // (cheap: no header is read).
  [[nodiscard]] static bool Present(const std::string& dir);

  [[nodiscard]] bool Has(const std::string& name) const;
  // The stored shape, or an empty vector when the tensor is absent.
  [[nodiscard]] std::vector<std::uint64_t> Shape(const std::string& name) const;
  [[nodiscard]] std::vector<std::string> Names() const;
  [[nodiscard]] std::size_t ShardCount() const { return shards_.size(); }

  // The raw BF16 elements of `name`, which must have exactly `shape`. Throws
  // std::runtime_error as TensorFile::ReadBf16 does.
  [[nodiscard]] std::vector<std::uint16_t> ReadBf16(
      const std::string& name, const std::vector<std::uint64_t>& shape);

private:
  WeightSet() = default;
  std::vector<std::unique_ptr<TensorFile>> shards_;
  std::map<std::string, std::size_t> owner_;  // tensor name -> shard
};

}  // namespace gufo::models::qwen3_guard::backbone
