// P1 stub; see hipx_backbone.hpp.
#include "src/backbone/hipx/hipx_backbone.hpp"

namespace gufo::models::qwen3_guard::backbone::hipx {

std::unique_ptr<Backbone> CreateSizedHipBackbone(const std::string&,
                                                 const BackboneOptions&,
                                                 std::string* err) {
  if (err != nullptr)
    *err = "sized hip backend not built";
  return nullptr;
}

}  // namespace gufo::models::qwen3_guard::backbone::hipx
