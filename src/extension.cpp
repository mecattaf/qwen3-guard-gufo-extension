// Extension entry. Both providers live in the gufo_qwen3_guard_runtime
// library, which needs no GPU, so every build registers them through their
// own entries (provider.cpp); there is nothing to register here.
#include <gufo/ext/registry.hpp>

void qwen3_guard_register(gufo::ext::Registry& registry) {
  (void)registry;
}
