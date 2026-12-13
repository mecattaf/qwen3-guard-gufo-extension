// Written for this extension; see prefix_cache.hpp.
#include "src/backbone/prefix_cache.hpp"

#include <algorithm>

namespace gufo::models::qwen3_guard::backbone {

bool PrefixCache::Add(std::span<const std::int32_t> ids,
                      const std::function<bool()>& cancelled) {
  if (ids.empty())
    return true;
  auto state = backbone_.NewState(static_cast<int>(ids.size()));
  if (!backbone_.Forward(*state, ids, {}, nullptr, cancelled))
    return false;
  for (auto& e : entries_) {
    if (std::equal(e.ids.begin(), e.ids.end(), ids.begin(), ids.end())) {
      e.state = std::move(state);
      return true;
    }
  }
  entries_.push_back({std::vector<std::int32_t>(ids.begin(), ids.end()),
                      std::move(state)});
  return true;
}

PrefixCache::Start PrefixCache::Begin(std::span<const std::int32_t> ids,
                                      int max_reuse, int capacity) {
  const Entry* best = nullptr;
  int best_len = 0;
  for (const auto& e : entries_) {
    const std::size_t lim = std::min(e.ids.size(), ids.size());
    std::size_t m = 0;
    while (m < lim && e.ids[m] == ids[m])
      ++m;
    const int len = std::min(static_cast<int>(m), std::max(0, max_reuse));
    if (len > best_len) {
      best_len = len;
      best = &e;
    }
  }
  Start out;
  if (best != nullptr) {
    out.state = backbone_.Clone(*best->state, best_len, capacity);
    out.reused = best_len;
  } else {
    out.state = backbone_.NewState(capacity);
  }
  return out;
}

}  // namespace gufo::models::qwen3_guard::backbone
