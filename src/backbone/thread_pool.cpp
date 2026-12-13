// See thread_pool.hpp (pattern from lfm3-gufo-extension npu/host_ops.hpp at
// 53d92491, MIT, gufo contributors).
#include "src/backbone/thread_pool.hpp"

#include <algorithm>

namespace gufo::models::qwen3_guard::backbone {

ThreadPool::ThreadPool(int threads) {
  const int extra = std::max(1, threads) - 1;
  workers_.reserve(static_cast<std::size_t>(extra));
  for (int i = 0; i < extra; ++i)
    workers_.emplace_back([this, i] { Work(i + 1); });
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  start_cv_.notify_all();
  for (auto& t : workers_)
    t.join();
}

void ThreadPool::RunRange(int index) {
  const std::size_t parts = static_cast<std::size_t>(size());
  const std::size_t step = (n_ + parts - 1) / parts;
  const std::size_t b = static_cast<std::size_t>(index) * step;
  const std::size_t e = std::min(n_, b + step);
  if (b >= e)
    return;
  try {
    (*fn_)(b, e);
  } catch (...) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!error_)
      error_ = std::current_exception();
  }
}

void ThreadPool::Work(int index) {
  std::size_t seen = 0;
  for (;;) {
    {
      std::unique_lock<std::mutex> lock(mu_);
      start_cv_.wait(lock, [&] { return stop_ || generation_ != seen; });
      if (stop_)
        return;
      seen = generation_;
    }
    RunRange(index);
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (--pending_ == 0)
        done_cv_.notify_one();
    }
  }
}

void ThreadPool::For(std::size_t n,
                     const std::function<void(std::size_t, std::size_t)>& fn) {
  if (n == 0)
    return;
  if (workers_.empty() || n == 1) {
    fn(0, n);
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mu_);
    fn_ = &fn;
    n_ = n;
    error_ = nullptr;
    pending_ = static_cast<int>(workers_.size());
    ++generation_;
  }
  start_cv_.notify_all();
  RunRange(0);
  std::exception_ptr error;
  {
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [&] { return pending_ == 0; });
    fn_ = nullptr;
    error = error_;
    error_ = nullptr;
  }
  if (error)
    std::rethrow_exception(error);
}

}  // namespace gufo::models::qwen3_guard::backbone
