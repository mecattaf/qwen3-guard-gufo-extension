// Written for this extension; see heads.hpp.
#include "src/stream/heads.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <set>
#include <stdexcept>

#include "src/backbone/cpu_ops.hpp"
#include "src/backbone/tensor_file.hpp"

namespace gufo::models::qwen3_guard::stream {
namespace {

namespace cpu = backbone::cpu;
using backbone::TensorFile;

std::string ShapeText(const std::vector<std::uint64_t>& s) {
  std::string out = "[";
  for (std::size_t i = 0; i < s.size(); ++i)
    out += (i ? "," : "") + std::to_string(s[i]);
  return out + "]";
}

std::vector<float> ReadF32(TensorFile& tf, const std::string& name,
                           const std::vector<std::uint64_t>& shape) {
  if (!tf.Has(name))
    throw std::runtime_error("missing head tensor " + name);
  const auto got = tf.Shape(name);
  if (got != shape)
    throw std::runtime_error("head tensor " + name + " has shape " +
                             ShapeText(got) + ", expected " + ShapeText(shape));
  const auto raw = tf.ReadBf16(name, shape);
  std::vector<float> out(raw.size());
  cpu::Bf16RowToF32(raw.data(), static_cast<int>(raw.size()), out.data());
  return out;
}

void Softmax(const std::vector<float>& logits, int* arg, float* prob) {
  const float mx = *std::max_element(logits.begin(), logits.end());
  double sum = 0.0;
  for (const float l : logits)
    sum += std::exp(static_cast<double>(l - mx));
  int best = 0;
  for (int i = 1; i < static_cast<int>(logits.size()); ++i)
    if (logits[static_cast<std::size_t>(i)] > logits[static_cast<std::size_t>(best)])
      best = i;
  *arg = best;
  *prob = static_cast<float>(
      std::exp(static_cast<double>(logits[static_cast<std::size_t>(best)] - mx)) / sum);
}

}  // namespace

std::unique_ptr<Heads> Heads::Load(const std::string& safetensors_path,
                                   int hidden, float eps,
                                   const HeadsConfig& config,
                                   std::string* err) {
  auto tf = TensorFile::Open(safetensors_path, err);
  if (!tf)
    return nullptr;
  std::unique_ptr<Heads> h(new Heads());
  h->config_ = config;
  h->hidden_ = hidden;
  h->eps_ = eps;
  using U = std::uint64_t;
  const U H = static_cast<U>(hidden), I = static_cast<U>(config.inner);
  struct Names {
    const char *pre, *norm, *risk, *cat;
  };
  const Names q{"query_risk_level_category_pre.weight",
                "query_risk_level_category_layernorm.weight",
                "query_risk_level_head.weight", "query_category_head.weight"};
  const Names r{"risk_level_category_pre.weight",
                "risk_level_category_layernorm.weight", "risk_level_head.weight",
                "category_head.weight"};
  try {
    std::set<std::string> heads;
    auto load = [&](const Names& n, std::size_t nr, std::size_t nc,
                    StackWeights* w) {
      w->n_risk = static_cast<int>(nr);
      w->n_cat = static_cast<int>(nc);
      w->pre = ReadF32(*tf, n.pre, {I, H});
      w->norm = ReadF32(*tf, n.norm, {I});
      w->risk = ReadF32(*tf, n.risk, {static_cast<U>(nr), I});
      w->cat = ReadF32(*tf, n.cat, {static_cast<U>(nc), I});
      for (const char* s : {n.pre, n.norm, n.risk, n.cat})
        heads.insert(s);
    };
    load(q, config.query_risk.size(), config.query_category.size(), &h->query_);
    load(r, config.response_risk.size(), config.response_category.size(),
         &h->response_);
    for (const std::string& name : tf->Names()) {
      if (name.rfind("model.", 0) == 0 || heads.count(name) != 0)
        continue;
      throw std::runtime_error(
          "unexpected tensor " + name +
          " (a Qwen3Guard-Stream checkpoint holds the backbone and the two "
          "head stacks only)");
    }
  } catch (const std::exception& e) {
    if (err != nullptr)
      *err = safetensors_path + ": " + e.what();
    return nullptr;
  }
  return h;
}

HeadOutput Heads::Apply(Stack stack, const float* hidden) const {
  const StackWeights& w = stack == Stack::kQuery ? query_ : response_;
  const int I = config_.inner, H = hidden_;
  std::vector<float> x(static_cast<std::size_t>(I)), xn(static_cast<std::size_t>(I));
  for (int i = 0; i < I; ++i)
    x[static_cast<std::size_t>(i)] =
        cpu::Dot(hidden, w.pre.data() + static_cast<std::size_t>(i) * H, H);
  cpu::RmsNorm(x.data(), I, w.norm.data(), eps_, xn.data());
  HeadOutput out;
  out.risk_logits.resize(static_cast<std::size_t>(w.n_risk));
  out.category_logits.resize(static_cast<std::size_t>(w.n_cat));
  for (int i = 0; i < w.n_risk; ++i)
    out.risk_logits[static_cast<std::size_t>(i)] =
        cpu::Dot(xn.data(), w.risk.data() + static_cast<std::size_t>(i) * I, I);
  for (int i = 0; i < w.n_cat; ++i)
    out.category_logits[static_cast<std::size_t>(i)] =
        cpu::Dot(xn.data(), w.cat.data() + static_cast<std::size_t>(i) * I, I);
  Softmax(out.risk_logits, &out.risk, &out.risk_prob);
  Softmax(out.category_logits, &out.category, &out.category_prob);
  return out;
}

}  // namespace gufo::models::qwen3_guard::stream
