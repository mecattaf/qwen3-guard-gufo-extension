// Adapted from gufo src/models/qwen3_reranker/engine.cpp (LoadWeights) at
// 06aea4c2 (MIT, gufo contributors); see tensor_file.hpp for what changed.
#include "src/backbone/tensor_file.hpp"

#include <array>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <gufo/ext/safetensors.hpp>
#include <stdexcept>
#include <string>

namespace gufo::models::qwen3_guard::backbone {

std::unique_ptr<TensorFile> TensorFile::Open(const std::string& path,
                                             std::string* err) {
  auto fail = [&](const std::string& m) -> std::unique_ptr<TensorFile> {
    if (err != nullptr)
      *err = m;
    return nullptr;
  };
  std::unique_ptr<TensorFile> tf(new TensorFile());
  tf->path_ = path;
  tf->file_.open(path, std::ios::binary);
  if (!tf->file_)
    return fail("cannot open " + path);
  try {
    const std::uint64_t file_size = std::filesystem::file_size(path);
    std::array<std::byte, safetensors::kLengthBytes> prefix{};
    tf->file_.read(reinterpret_cast<char*>(prefix.data()),
                   static_cast<std::streamsize>(prefix.size()));
    if (!tf->file_)
      return fail("cannot read " + path);
    const std::uint64_t hlen = safetensors::HeaderLength(prefix, file_size);
    std::vector<std::byte> header_bytes(static_cast<std::size_t>(hlen));
    tf->file_.read(reinterpret_cast<char*>(header_bytes.data()),
                   static_cast<std::streamsize>(hlen));
    if (!tf->file_)
      return fail("cannot read the header of " + path);
    const safetensors::Header header =
        safetensors::ParseHeader(header_bytes, file_size);
    tf->payload_offset_ = header.payload_offset;
    for (const safetensors::Tensor& t : header.tensors) {
      tf->entries_[t.name] =
          Entry{t.begin, t.end, t.shape, t.dtype == safetensors::Dtype::kBF16};
    }
  } catch (const std::exception& e) {
    return fail(path + ": " + e.what());
  }
  return tf;
}

bool TensorFile::Has(const std::string& name) const {
  return entries_.count(name) != 0;
}

std::vector<std::uint64_t> TensorFile::Shape(const std::string& name) const {
  const auto it = entries_.find(name);
  return it == entries_.end() ? std::vector<std::uint64_t>{}
                              : it->second.shape;
}

std::vector<std::string> TensorFile::Names() const {
  std::vector<std::string> out;
  out.reserve(entries_.size());
  for (const auto& [name, e] : entries_)
    out.push_back(name);
  return out;
}

std::vector<std::uint16_t> TensorFile::ReadBf16(
    const std::string& name, const std::vector<std::uint64_t>& shape) {
  const auto it = entries_.find(name);
  if (it == entries_.end())
    throw std::runtime_error("missing tensor " + name + " in " + path_);
  const Entry& e = it->second;
  if (!e.bf16)
    throw std::runtime_error("tensor " + name + " is not BF16");
  if (e.shape != shape)
    throw std::runtime_error("unexpected shape for " + name);
  const std::uint64_t bytes = e.end - e.begin;
  std::vector<std::uint16_t> out(static_cast<std::size_t>(bytes / 2));
  file_.clear();
  file_.seekg(static_cast<std::streamoff>(payload_offset_ + e.begin));
  file_.read(reinterpret_cast<char*>(out.data()),
             static_cast<std::streamsize>(bytes));
  if (!file_)
    throw std::runtime_error("short read for " + name);
  return out;
}

}  // namespace gufo::models::qwen3_guard::backbone
