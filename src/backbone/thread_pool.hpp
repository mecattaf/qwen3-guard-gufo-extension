// A fixed set of worker threads that split a range of independent jobs.
//
// The splitting follows Parallel() in lfm3-gufo-extension npu/host_ops.hpp at
// 53d92491 (MIT, gufo contributors): contiguous ranges, one per thread, the
// caller waits for all. Changed: the threads are started once and reused,
// because a decode step calls it a few hundred times.
//
// A job's result never depends on which thread ran it or on the thread count:
// callers split only independent outputs, never a reduction.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace gufo::models::qwen3_guard::backbone {

class ThreadPool {
public:
  // `threads` total, the calling thread included; at least 1.
  explicit ThreadPool(int threads);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  [[nodiscard]] int size() const { return static_cast<int>(workers_.size()) + 1; }

  // Calls fn(begin, end) over contiguous ranges covering [0, n) and returns
  // when all are done. The first exception a range throws is rethrown here.
  // Not reentrant: fn must not call For on the same pool.
  void For(std::size_t n, const std::function<void(std::size_t, std::size_t)>& fn);

private:
  void Work(int index);
  void RunRange(int index);

  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable start_cv_, done_cv_;
  const std::function<void(std::size_t, std::size_t)>* fn_{nullptr};
  std::size_t n_{0};
  std::size_t generation_{0};
  int pending_{0};
  bool stop_{false};
  std::exception_ptr error_;
};

}  // namespace gufo::models::qwen3_guard::backbone
