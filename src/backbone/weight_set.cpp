// Written for this extension; see weight_set.hpp.
#include "src/backbone/weight_set.hpp"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <set>
#include <sstream>
#include <stdexcept>

namespace gufo::models::qwen3_guard::backbone {
namespace {

namespace fs = std::filesystem;

constexpr char kSingle[] = "model.safetensors";
constexpr char kIndex[] = "model.safetensors.index.json";

// model-00001-of-00003.safetensors
bool IsShardName(const std::string& n) {
  constexpr std::string_view kPre = "model-", kSuf = ".safetensors";
  if (n.size() <= kPre.size() + kSuf.size() ||
      n.compare(0, kPre.size(), kPre) != 0 ||
      n.compare(n.size() - kSuf.size(), kSuf.size(), kSuf) != 0)
    return false;
  const std::string mid = n.substr(kPre.size(), n.size() - kPre.size() - kSuf.size());
  const auto of = mid.find("-of-");
  if (of == std::string::npos || of == 0 || of + 4 >= mid.size())
    return false;
  const auto digits = [](const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) {
      return c >= '0' && c <= '9';
    });
  };
  return digits(mid.substr(0, of)) && digits(mid.substr(of + 4));
}

std::vector<std::string> GlobShards(const fs::path& dir) {
  std::vector<std::string> out;
  std::error_code ec;
  for (fs::directory_iterator it(dir, ec), end; !ec && it != end;
       it.increment(ec)) {
    const std::string n = it->path().filename().string();
    if (IsShardName(n))
      out.push_back(n);
  }
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace

bool WeightSet::Present(const std::string& dir) {
  std::error_code ec;
  const fs::path d(dir);
  return fs::exists(d / kSingle, ec) || fs::exists(d / kIndex, ec) ||
         !GlobShards(d).empty();
}

std::unique_ptr<WeightSet> WeightSet::Open(const std::string& dir,
                                           std::string* err) {
  auto fail = [&](const std::string& m) -> std::unique_ptr<WeightSet> {
    if (err != nullptr)
      *err = m;
    return nullptr;
  };
  const fs::path d(dir);
  std::unique_ptr<WeightSet> ws(new WeightSet());
  std::error_code ec;

  // The shard files, in a fixed order, and the tensors the index promises.
  std::vector<std::string> files;
  std::map<std::string, std::string> promised;  // tensor -> shard file
  if (fs::exists(d / kSingle, ec)) {
    files.push_back(kSingle);
  } else if (fs::exists(d / kIndex, ec)) {
    try {
      std::ifstream f(d / kIndex, std::ios::binary);
      if (!f)
        return fail(std::string("cannot read ") + kIndex + " in " + dir);
      std::ostringstream ss;
      ss << f.rdbuf();
      const json::Value v = json::parse(ss.str());
      const json::Value* wm = v.is_object() ? v.find("weight_map") : nullptr;
      if (wm == nullptr || !wm->is_object())
        return fail(std::string(kIndex) + ": no weight_map object");
      std::set<std::string> names;
      for (const auto& [tensor, file] : wm->members()) {
        if (!file.is_string())
          return fail(std::string(kIndex) + ": the shard of " + tensor +
                      " is not a string");
        const std::string shard = file.str();
        if (shard.empty() || shard.find('/') != std::string::npos ||
            shard.find("..") != std::string::npos)
          return fail(std::string(kIndex) + ": unusable shard name \"" +
                      shard + "\"");
        promised[tensor] = shard;
        names.insert(shard);
      }
      files.assign(names.begin(), names.end());
    } catch (const std::exception& e) {
      return fail(std::string(kIndex) + ": " + e.what());
    }
    if (files.empty())
      return fail(std::string(kIndex) + " lists no tensors");
  } else {
    files = GlobShards(d);
    if (files.empty())
      return fail("no weights in " + dir + " (model.safetensors, " + kIndex +
                  " or model-*-of-*.safetensors)");
  }

  for (const std::string& name : files) {
    if (!fs::exists(d / name, ec))
      return fail("missing weight shard " + name + " in " + dir);
    std::string e;
    auto tf = TensorFile::Open((d / name).string(), &e);
    if (!tf)
      return fail(e);
    const std::size_t idx = ws->shards_.size();
    for (const std::string& t : tf->Names()) {
      if (!ws->owner_.emplace(t, idx).second)
        return fail("tensor " + t + " is stored in two shards of " + dir);
    }
    ws->shards_.push_back(std::move(tf));
  }
  // Each tensor the index lists must be in the shard it names.
  for (const auto& [tensor, shard] : promised) {
    const auto it = ws->owner_.find(tensor);
    if (it == ws->owner_.end())
      return fail("tensor " + tensor + " is listed for " + shard +
                  " but missing from it");
    if (files[it->second] != shard)
      return fail("tensor " + tensor + " is listed for " + shard +
                  " but stored in " + files[it->second]);
  }
  return ws;
}

bool WeightSet::Has(const std::string& name) const {
  return owner_.count(name) != 0;
}

std::vector<std::uint64_t> WeightSet::Shape(const std::string& name) const {
  const auto it = owner_.find(name);
  return it == owner_.end() ? std::vector<std::uint64_t>{}
                            : shards_[it->second]->Shape(name);
}

std::vector<std::string> WeightSet::Names() const {
  std::vector<std::string> out;
  out.reserve(owner_.size());
  for (const auto& [name, idx] : owner_)
    out.push_back(name);
  return out;
}

std::vector<std::uint16_t> WeightSet::ReadBf16(
    const std::string& name, const std::vector<std::uint64_t>& shape) {
  const auto it = owner_.find(name);
  if (it == owner_.end())
    throw std::runtime_error("missing tensor " + name);
  return shards_[it->second]->ReadBf16(name, shape);
}

}  // namespace gufo::models::qwen3_guard::backbone
