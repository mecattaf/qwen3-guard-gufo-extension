// See q8_quant.hpp (adapted from lfm3-gufo-extension npu/dense.cpp at
// cd7b8514, MIT, Copyright (c) 2026 gufo contributors).
#include "src/backbone/npu/q8_quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace gufo::models::qwen3_guard::backbone::npu {
namespace {

float Bf16(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof f);
  return f;
}

}  // namespace

float Quantize32(const float* v, std::int8_t* codes) {
  float top = 0;
  for (int i = 0; i < 32; ++i)
    top = std::max(top, std::fabs(v[i]));
  const float d = float(_Float16(top / 127.0f));
  for (int i = 0; i < 32; ++i)
    codes[i] =
        d > 0 ? std::int8_t(std::clamp(std::lround(v[i] / d), -127l, 127l)) : 0;
  return d;
}

Q8Planes QuantizeQ8(const std::uint16_t* bf16, int n, int k, int planes,
                    int threads) {
  if (n <= 0 || k <= 0 || (planes != 1 && planes != 2))
    throw std::invalid_argument("Q8 planes: bad shape");
  Q8Planes q;
  q.n = n;
  q.k = k;
  q.kp = (k + 31) / 32 * 32;
  q.planes = planes;
  const std::size_t width = static_cast<std::size_t>(q.Width());
  q.codes.assign(static_cast<std::size_t>(n) * width, 0);
  q.scales.assign(static_cast<std::size_t>(n) * (width / 32), 0.0f);
  const std::size_t kp = static_cast<std::size_t>(q.kp);
  auto rows = [&](int r0, int r1) {
    std::vector<float> buf(kp), rest(32);
    for (int r = r0; r < r1; ++r) {
      std::fill(buf.begin(), buf.end(), 0.0f);
      const std::uint16_t* src = bf16 + static_cast<std::size_t>(r) * k;
      for (int c = 0; c < k; ++c)
        buf[static_cast<std::size_t>(c)] = Bf16(src[c]);
      std::int8_t* c = q.codes.data() + static_cast<std::size_t>(r) * width;
      float* sc = q.scales.data() + static_cast<std::size_t>(r) * (width / 32);
      for (std::size_t b = 0; b < kp / 32; ++b) {
        const float d = sc[b] = Quantize32(&buf[b * 32], c + b * 32);
        if (planes == 1)
          continue;
        for (int i = 0; i < 32; ++i)
          rest[i] = buf[b * 32 + i] - d * float(c[b * 32 + i]);
        sc[kp / 32 + b] = Quantize32(rest.data(), c + kp + b * 32);
      }
    }
  };
  const int t = std::clamp(threads, 1, 64);
  if (t == 1 || n < 64) {
    rows(0, n);
  } else {
    std::vector<std::thread> pool;
    const int step = (n + t - 1) / t;
    for (int r0 = 0; r0 < n; r0 += step)
      pool.emplace_back(rows, r0, std::min(n, r0 + step));
    for (auto& th : pool)
      th.join();
  }
  return q;
}

const float* ExpandRows(const float* x, int rows, int k, int kp, int planes,
                        std::vector<float>& buf) {
  const std::size_t width = static_cast<std::size_t>(kp) * planes;
  if (width == static_cast<std::size_t>(k))
    return x;
  buf.assign(static_cast<std::size_t>(rows) * width, 0.0f);
  for (int r = 0; r < rows; ++r)
    for (int p = 0; p < planes; ++p)
      std::copy_n(x + static_cast<std::size_t>(r) * k, k,
                  buf.data() + static_cast<std::size_t>(r) * width +
                      static_cast<std::size_t>(p) * kp);
  return buf.data();
}

}  // namespace gufo::models::qwen3_guard::backbone::npu
